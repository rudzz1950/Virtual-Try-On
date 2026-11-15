package com.fitroom.app.tryon

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Matrix
import android.opengl.GLSurfaceView
import android.os.SystemClock
import android.util.Log
import androidx.camera.core.ImageProxy
import com.fitroom.app.domain.catalog.Garment
import com.fitroom.app.domain.rating.FitObservation
import com.fitroom.app.tryon.geometry.Anchor
import com.fitroom.app.tryon.geometry.BodyFrame
import com.fitroom.app.tryon.geometry.BodyPose
import com.fitroom.app.tryon.geometry.FitSolver
import com.fitroom.app.tryon.geometry.LandmarkSmoother
import com.fitroom.app.tryon.geometry.MeshBuilder
import com.fitroom.app.tryon.geometry.Occluders
import com.fitroom.app.tryon.geometry.PartKind
import com.fitroom.app.tryon.geometry.Vec2
import com.fitroom.app.tryon.render.FrameState
import com.fitroom.app.tryon.render.MeshPart
import com.fitroom.app.tryon.render.TryOnRenderer
import java.util.concurrent.ConcurrentHashMap
import kotlin.math.min
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

enum class Tracking { STARTING, NO_PERSON, STEP_BACK, TRACKING }

data class TryOnStatus(val tracking: Tracking = Tracking.STARTING, val fps: Int = 0, val loading: Boolean = false, val error: String? = null)

/**
 * Live try-on pipeline, run on the camera analysis thread:
 * frame → pose + person mask → smoothed body → per-part garment meshes →
 * renderer. Also measures how the outfit sits (for the rating).
 */
class TryOnEngine(private val context: Context, private val scope: CoroutineScope) : AutoCloseable {
    val renderer = TryOnRenderer()
    var surface: GLSurfaceView? = null

    private var tracker: PoseTracker? = null
    private val smoother = LandmarkSmoother(33)
    private val assets = ConcurrentHashMap<String, GarmentAsset>()
    @Volatile private var top: GarmentAsset? = null
    @Volatile private var bottom: GarmentAsset? = null

    private val _status = MutableStateFlow(TryOnStatus())
    val status: StateFlow<TryOnStatus> = _status.asStateFlow()

    /** Latest camera frame without the overlay (for HD try-on) and latest fit measurement. */
    @Volatile var lastFrame: Bitmap? = null; private set
    @Volatile var lastFit: FitObservation? = null; private set

    private var frames = 0
    private var fpsWindowStart = SystemClock.uptimeMillis()

    fun setOutfit(topGarment: Garment?, bottomGarment: Garment?) {
        scope.launch {
            _status.value = _status.value.copy(loading = true)
            try {
                top = topGarment?.let { load(it) }
                bottom = bottomGarment?.let { load(it) }
                val keep = setOfNotNull(topGarment?.id, bottomGarment?.id)
                assets.keys.filter { it !in keep }.forEach { assets.remove(it) }
                _status.value = _status.value.copy(loading = false, error = null)
            } catch (t: Throwable) {
                Log.e(TAG, "garment load failed", t)
                _status.value = _status.value.copy(loading = false, error = "Couldn't load that garment.")
            }
        }
    }

    private suspend fun load(g: Garment): GarmentAsset {
        assets[g.id]?.takeIf { it.garment == g }?.let { return it }
        return withContext(Dispatchers.Default) { GarmentAsset.load(g) }.also { assets[g.id] = it }
    }

    /** CameraX analyzer entry point. */
    fun analyze(image: ImageProxy, mirrored: Boolean) {
        val rotation = image.imageInfo.rotationDegrees
        val frame = try {
            val raw = image.toBitmap()
            if (rotation == 0) raw else Bitmap.createBitmap(raw, 0, 0, raw.width, raw.height, Matrix().apply { postRotate(rotation.toFloat()) }, true)
        } finally {
            image.close()
        }
        lastFrame = frame
        val t = tracker ?: runCatching { PoseTracker(context) }.onFailure {
            _status.value = _status.value.copy(error = "Pose tracking isn't available on this device.")
        }.getOrNull()?.also { tracker = it } ?: return

        val now = SystemClock.uptimeMillis()
        val result = runCatching { t.detect(frame, now) }.getOrNull()
        val pose = result?.pose
        val shouldersVisible = pose != null && pose.visible(BodyPose.SHOULDER_L) && pose.visible(BodyPose.SHOULDER_R)
        if (pose == null || !shouldersVisible) {
            smoother.reset()
            lastFit = null
            publish(FrameState(frame, emptyList(), null, null, 0, 0, mirrored), if (pose == null) Tracking.NO_PERSON else Tracking.STEP_BACK)
            return
        }
        val smoothed = BodyPose(smoother.smooth(pose.points, now / 1000.0), pose.visibility)
        val body = BodyFrame(smoothed)

        val parts = ArrayList<MeshPart>(5)
        val topAsset = top; val bottomAsset = bottom
        // Bottoms first; a top is drawn over the waistband (untucked).
        bottomAsset?.let { addParts(it, body, parts, listOf(PartKind.LEG_L, PartKind.LEG_R, PartKind.SKIRT)) }
        topAsset?.let { addParts(it, body, parts, listOf(PartKind.TORSO, PartKind.SLEEVE_L, PartKind.SLEEVE_R)) }
        val occluders = Occluders.build(body, forearms = topAsset == null || !topAsset.garment.category.longSleeves)

        lastFit = measure(body, smoothed, topAsset, bottomAsset)
        val tracking = if (bottomAsset != null && !body.hipsTracked) Tracking.STEP_BACK else Tracking.TRACKING
        publish(FrameState(frame, parts, occluders, result.mask, result.maskWidth, result.maskHeight, mirrored), tracking)
    }

    private fun addParts(asset: GarmentAsset, body: BodyFrame, out: MutableList<MeshPart>, order: List<PartKind>) {
        val maps = FitSolver.solve(asset.rig, body, asset.garment.lengthFactor)
        for (kind in order) {
            val part = asset.parts[kind] ?: continue
            val mapping = maps[kind] ?: continue
            val (verts, count) = MeshBuilder.build(part.grid, mapping, asset.width, asset.height)
            out += MeshPart(asset.textureKey(kind), part.bitmap, verts, count)
        }
    }

    private fun measure(body: BodyFrame, pose: BodyPose, top: GarmentAsset?, bottom: GarmentAsset?): FitObservation {
        val vis = listOf(BodyPose.SHOULDER_L, BodyPose.SHOULDER_R, BodyPose.HIP_L, BodyPose.HIP_R).map { pose.visibility[it] }
        val quality = if (bottom != null || top != null) vis.min() else min(vis[0], vis[1])
        var sleeveReach: Float? = null
        if (top != null && !top.garment.category.longSleeves) {
            val rig = top.rig
            val maps = FitSolver.solve(rig, body, top.garment.lengthFactor)
            val cuff = maps[PartKind.SLEEVE_L]?.map(Vec2.mid(rig[Anchor.CUFF_OUT_L], rig[Anchor.CUFF_IN_L]))
            if (cuff != null && pose.visible(BodyPose.ELBOW_R)) {
                val upper = body.elbowL - body.shL
                sleeveReach = ((cuff - body.shL) dot upper.normalized()) / upper.length.coerceAtLeast(1f)
            }
        }
        return FitObservation(
            trackingQuality = quality,
            topHemBelowHips = top?.let { FitSolver.topHemBelowHips(it.rig, body, it.garment.lengthFactor) },
            sleeveReach = sleeveReach,
        )
    }

    private fun publish(state: FrameState, tracking: Tracking) {
        renderer.submit(state)
        surface?.requestRender()
        frames++
        val now = SystemClock.uptimeMillis()
        if (now - fpsWindowStart >= 1000) {
            _status.value = _status.value.copy(tracking = tracking, fps = frames)
            frames = 0; fpsWindowStart = now
        } else if (_status.value.tracking != tracking) {
            _status.value = _status.value.copy(tracking = tracking)
        }
    }

    override fun close() {
        tracker?.close(); tracker = null
        assets.clear()
    }

    private companion object { const val TAG = "TryOnEngine" }
}
