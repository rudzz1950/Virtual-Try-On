package com.fitroom.app.tryon

import android.content.Context
import android.graphics.Bitmap
import android.util.Log
import com.fitroom.app.tryon.geometry.BodyPose
import com.fitroom.app.tryon.geometry.Vec2
import com.google.mediapipe.framework.image.BitmapImageBuilder
import com.google.mediapipe.framework.image.ByteBufferExtractor
import com.google.mediapipe.tasks.core.BaseOptions
import com.google.mediapipe.tasks.core.Delegate
import com.google.mediapipe.tasks.vision.core.RunningMode
import com.google.mediapipe.tasks.vision.poselandmarker.PoseLandmarker
import java.nio.ByteBuffer
import java.nio.ByteOrder

/** Pose + person mask for one camera frame. Mask is 0..255 per pixel, frame-sized. */
class PoseResult(val pose: BodyPose, val mask: ByteBuffer?, val maskWidth: Int, val maskHeight: Int)

/**
 * MediaPipe Pose Landmarker in VIDEO mode, run synchronously on the camera
 * analysis thread so landmarks always belong to the frame being drawn.
 * Tries the GPU delegate first and falls back to CPU, both when the GPU delegate can't be
 * created and when it is created but fails at inference (some GPU drivers and emulators).
 */
class PoseTracker(private val context: Context) : AutoCloseable {
    private var delegate = Delegate.GPU
    private var landmarker: PoseLandmarker = create(context, Delegate.GPU)
        ?: create(context, Delegate.CPU)?.also { delegate = Delegate.CPU }
        ?: error("Could not start pose tracking on this device")

    private var lastTs = 0L

    fun detect(frame: Bitmap, timestampMs: Long): PoseResult? {
        val ts = if (timestampMs <= lastTs) lastTs + 1 else timestampMs  // VIDEO mode needs increasing timestamps
        lastTs = ts
        val image = BitmapImageBuilder(frame).build()
        val result = try {
            landmarker.detectForVideo(image, ts)
        } catch (e: RuntimeException) {
            if (delegate != Delegate.GPU) throw e
            Log.w("PoseTracker", "GPU inference failed, switching to CPU", e)
            val cpu = create(context, Delegate.CPU) ?: throw e
            landmarker.close()
            landmarker = cpu; delegate = Delegate.CPU
            cpu.detectForVideo(image, ts)
        }
        val lms = result.landmarks().firstOrNull() ?: return null
        val w = frame.width.toFloat(); val h = frame.height.toFloat()
        val pose = BodyPose(
            lms.map { Vec2(it.x() * w, it.y() * h) },
            lms.map { it.visibility().orElse(0f) },
        )
        val maskImg = result.segmentationMasks().orElse(null)?.firstOrNull()
        if (maskImg == null) return PoseResult(pose, null, 0, 0)
        val floats = ByteBufferExtractor.extract(maskImg).order(ByteOrder.nativeOrder()).asFloatBuffer()
        val mw = maskImg.width; val mh = maskImg.height
        val bytes = ByteBuffer.allocateDirect(mw * mh)
        for (i in 0 until mw * mh) bytes.put((floats.get(i).coerceIn(0f, 1f) * 255f).toInt().toByte())
        bytes.flip()
        return PoseResult(pose, bytes, mw, mh)
    }

    override fun close() = landmarker.close()

    companion object {
        private const val MODEL = "pose_landmarker_lite.task"

        private fun create(context: Context, delegate: Delegate): PoseLandmarker? = try {
            val base = BaseOptions.builder().setModelAssetPath(MODEL).setDelegate(delegate).build()
            val options = PoseLandmarker.PoseLandmarkerOptions.builder()
                .setBaseOptions(base)
                .setRunningMode(RunningMode.VIDEO)
                .setNumPoses(1)
                .setMinPoseDetectionConfidence(0.5f)
                .setMinPosePresenceConfidence(0.5f)
                .setMinTrackingConfidence(0.5f)
                .setOutputSegmentationMasks(true)
                .build()
            PoseLandmarker.createFromOptions(context, options)
        } catch (t: Throwable) {
            Log.w("PoseTracker", "delegate $delegate unavailable", t)
            null
        }
    }
}
