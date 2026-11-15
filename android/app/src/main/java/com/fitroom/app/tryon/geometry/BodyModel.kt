package com.fitroom.app.tryon.geometry

import com.fitroom.app.domain.style.GarmentCategory
import kotlin.math.max

/**
 * Tracked body in image pixels, using MediaPipe Pose's 33-landmark indices.
 * Camera frames are unmirrored, so the wearer's right side (index 12, 14, …)
 * appears on the image left; that matches garment "L" anchors.
 */
class BodyPose(val points: List<Vec2>, val visibility: List<Float>) {
    fun visible(i: Int, min: Float = 0.5f) = visibility.getOrElse(i) { 0f } >= min
    operator fun get(i: Int) = points[i]

    companion object {
        const val SHOULDER_R = 12; const val SHOULDER_L = 11   // image-left, image-right
        const val ELBOW_R = 14; const val ELBOW_L = 13
        const val WRIST_R = 16; const val WRIST_L = 15
        const val HIP_R = 24; const val HIP_L = 23
        const val KNEE_R = 26; const val KNEE_L = 25
        const val ANKLE_R = 28; const val ANKLE_L = 27
        const val PINKY_R = 18; const val PINKY_L = 17
        const val INDEX_R = 20; const val INDEX_L = 19
        const val THUMB_R = 22; const val THUMB_L = 21
    }
}

/**
 * A body frame: shoulders and hips (estimated when out of view), plus helpers
 * that place garment targets relative to them.
 */
class BodyFrame(val pose: BodyPose) {
    /** Image-left / image-right shoulders. */
    val shL: Vec2 = pose[BodyPose.SHOULDER_R]
    val shR: Vec2 = pose[BodyPose.SHOULDER_L]
    val shoulderWidth: Float = max(shL.dist(shR), 1f)
    val right: Vec2 = (shR - shL).normalized()
    val down: Vec2 = right.perp()
    val shMid: Vec2 = Vec2.mid(shL, shR)

    val hipsTracked = pose.visible(BodyPose.HIP_R) && pose.visible(BodyPose.HIP_L)
    val hipL: Vec2 = if (hipsTracked) pose[BodyPose.HIP_R] else shL + down * (shoulderWidth * 1.35f) + right * (shoulderWidth * 0.12f)
    val hipR: Vec2 = if (hipsTracked) pose[BodyPose.HIP_L] else shR + down * (shoulderWidth * 1.35f) - right * (shoulderWidth * 0.12f)
    val hipMid: Vec2 = Vec2.mid(hipL, hipR)
    val hipWidth: Float = max(hipL.dist(hipR), shoulderWidth * 0.5f)
    val torsoLength: Float = max(shMid.dist(hipMid), shoulderWidth * 0.8f)

    /** Joint or a plausible fallback hanging below [from]. */
    fun joint(index: Int, from: Vec2, fallbackLen: Float, minVis: Float = 0.4f): Vec2 =
        if (pose.visible(index, minVis)) pose[index] else from + down * fallbackLen

    val elbowL get() = joint(BodyPose.ELBOW_R, shL, torsoLength * 0.55f)
    val elbowR get() = joint(BodyPose.ELBOW_L, shR, torsoLength * 0.55f)
    val wristL get() = joint(BodyPose.WRIST_R, elbowL, torsoLength * 0.5f)
    val wristR get() = joint(BodyPose.WRIST_L, elbowR, torsoLength * 0.5f)
    val kneeL get() = joint(BodyPose.KNEE_R, hipL, torsoLength * 0.85f)
    val kneeR get() = joint(BodyPose.KNEE_L, hipR, torsoLength * 0.85f)
    val ankleL get() = joint(BodyPose.ANKLE_R, kneeL, torsoLength * 0.85f)
    val ankleR get() = joint(BodyPose.ANKLE_L, kneeR, torsoLength * 0.85f)

    /** Natural waistline, a little above the hip joints, on the body outline. */
    fun waistL() = hipL - down * (torsoLength * 0.2f) - right * (hipWidth * 0.32f)
    fun waistR() = hipR - down * (torsoLength * 0.2f) + right * (hipWidth * 0.32f)
}

/** Maps garment-image points of one part onto the image. */
fun interface PartMapping { fun map(p: Vec2): Vec2 }

/**
 * A strip (sleeve or trouser leg) bent along a body polyline. Points are
 * expressed relative to a straight garment axis (distance along it, offset
 * across it) and re-placed along the body polyline at the matching position.
 */
class StripMapping(
    private val axisStart: Vec2,
    axisEnd: Vec2,
    private val breakpoints: FloatArray,   // garment axis params (0..1) matching body points
    private val body: List<Vec2>,
    private val widthScale: Float,
) : PartMapping {
    private val axisLen = max(axisStart.dist(axisEnd), 1f)
    private val dir = (axisEnd - axisStart) / axisLen
    private val normal = dir.perp()
    private val segDirs = body.zipWithNext { a, b -> (b - a).normalized() }

    init { require(breakpoints.size == body.size && body.size >= 2) }

    override fun map(p: Vec2): Vec2 {
        val rel = p - axisStart
        val t = (rel dot dir) / axisLen
        val s = rel dot normal
        // Find the body segment for t (extrapolating before the first / past the last).
        var i = 0
        while (i < breakpoints.size - 2 && t > breakpoints[i + 1]) i++
        val t0 = breakpoints[i]; val t1 = breakpoints[i + 1]
        val local = if (t1 - t0 > 1e-6f) (t - t0) / (t1 - t0) else 0f
        val pos = body[i].lerp(body[i + 1], local)
        // Blend segment normals near a joint so the strip bends without folding.
        var n = segDirs[i].perp()
        val blend = 0.25f
        if (i + 1 < segDirs.size && local > 1f - blend) {
            val w = ((local - (1f - blend)) / (2 * blend)).coerceIn(0f, 0.5f)
            n = (n * (1 - w) + segDirs[i + 1].perp() * w).normalized()
        } else if (i > 0 && local < blend) {
            val w = ((blend - local) / (2 * blend)).coerceIn(0f, 0.5f)
            n = (n * (1 - w) + segDirs[i - 1].perp() * w).normalized()
        }
        return pos + n * (s * widthScale)
    }
}

class TpsMapping(private val tps: ThinPlateSpline) : PartMapping {
    override fun map(p: Vec2) = tps.map(p)
}

/** Builds per-part mappings for a garment on the current body. */
object FitSolver {

    /**
     * @param lengthAdjust optional user tweak to a top's length, in torso lengths
     *   (+ longer). 0 uses the garment's own proportions.
     */
    fun solve(rig: GarmentRig, body: BodyFrame, lengthAdjust: Float = 0f): Map<PartKind, PartMapping> = when {
        rig.category.isTop -> top(rig, body, lengthAdjust)
        rig.category.hasLegs -> legs(rig, body)
        else -> skirt(rig, body)
    }

    /**
     * Where a top's hem falls on this person, in torso lengths below the hip
     * line: the garment's cut (length relative to its shoulder width) applied
     * to the wearer's shoulder width. A long cut on a short torso runs long.
     */
    fun topHemBelowHips(rig: GarmentRig, b: BodyFrame, lengthAdjust: Float = 0f): Float {
        val gSeamW = rig[Anchor.SEAM_L].dist(rig[Anchor.SEAM_R])
        val gLen = Vec2.mid(rig[Anchor.HEM_L], rig[Anchor.HEM_R]).y - Vec2.mid(rig[Anchor.SEAM_L], rig[Anchor.SEAM_R]).y
        val bodySeamW = b.shoulderWidth * 1.2f
        val seamLine = b.shMid - b.down * (0.02f * b.torsoLength)
        val hem = seamLine + b.down * (gLen / max(gSeamW, 1f) * bodySeamW)
        return ((hem - b.hipMid) dot b.down) / b.torsoLength + lengthAdjust
    }

    private fun top(rig: GarmentRig, b: BodyFrame, lengthAdjust: Float): Map<PartKind, PartMapping> {
        val sw = b.shoulderWidth; val tl = b.torsoLength
        val seamL = b.shL - b.right * (0.10f * sw) - b.down * (0.02f * tl)
        val seamR = b.shR + b.right * (0.10f * sw) - b.down * (0.02f * tl)
        val armL = b.shL + b.down * (0.30f * tl) + b.right * (0.04f * sw)
        val armR = b.shR + b.down * (0.30f * tl) - b.right * (0.04f * sw)
        val neck = b.shMid - b.down * (0.04f * tl)
        // Hem width keeps the garment's own silhouette (boxy vs fitted) half way.
        val gSeamW = rig[Anchor.SEAM_L].dist(rig[Anchor.SEAM_R])
        val gHemW = rig[Anchor.HEM_L].dist(rig[Anchor.HEM_R])
        val bodySeamW = seamL.dist(seamR)
        val hemW = 0.5f * (gHemW / gSeamW * bodySeamW) + 0.5f * (b.hipWidth * 1.6f)
        // Hem height from the garment's cut; clamped so an odd photo can't produce absurd visuals.
        val below = topHemBelowHips(rig, b, lengthAdjust).coerceIn(-0.15f, 0.6f)
        val hemC = b.hipMid + b.down * (below * tl)
        val hemL = hemC - b.right * (hemW / 2); val hemR = hemC + b.right * (hemW / 2)

        val torso = ThinPlateSpline(
            listOf(rig[Anchor.NECK], rig[Anchor.SEAM_L], rig[Anchor.SEAM_R], rig[Anchor.ARMPIT_L], rig[Anchor.ARMPIT_R], rig[Anchor.HEM_L], rig[Anchor.HEM_R]),
            listOf(neck, seamL, seamR, armL, armR, hemL, hemR),
            regularization = 1e-3,
        )
        val k = bodySeamW / gSeamW
        return mapOf(
            PartKind.TORSO to TpsMapping(torso),
            PartKind.SLEEVE_L to sleeve(rig, "L", Vec2.mid(seamL, armL), b.elbowL, b.wristL, k),
            PartKind.SLEEVE_R to sleeve(rig, "R", Vec2.mid(seamR, armR), b.elbowR, b.wristR, k),
        )
    }

    private fun sleeve(rig: GarmentRig, side: String, start: Vec2, elbow: Vec2, wrist: Vec2, k: Float): PartMapping {
        val gStart = Vec2.mid(rig["seam$side"], rig["armpit$side"])
        val gEnd = Vec2.mid(rig["cuffOut$side"], rig["cuffIn$side"])
        return if (rig.category.longSleeves) {
            // Long sleeves end at the wrist whatever their flat length.
            val cuff = wrist + (wrist - elbow) * 0.04f
            StripMapping(gStart, gEnd, floatArrayOf(0f, 0.5f, 1f), listOf(start, elbow, cuff), k)
        } else {
            // Short sleeves keep their real length (scaled to the body) along the upper arm.
            val len = gStart.dist(gEnd) * k
            val upper = start.dist(elbow)
            val end = if (len <= upper) start.lerp(elbow, len / max(upper, 1f)) else elbow + (wrist - elbow).normalized() * (len - upper)
            StripMapping(gStart, gEnd, floatArrayOf(0f, 1f), listOf(start, end), k)
        }
    }

    private fun legs(rig: GarmentRig, b: BodyFrame): Map<PartKind, PartMapping> {
        val gWaistW = rig[Anchor.WAIST_L].dist(rig[Anchor.WAIST_R])
        val wl = b.waistL(); val wr = b.waistR()
        val k = wl.dist(wr) / max(gWaistW, 1f)
        val waistC = Vec2.mid(rig[Anchor.WAIST_L], rig[Anchor.WAIST_R])
        fun leg(side: String, waistBody: Vec2, hip: Vec2, knee: Vec2, ankle: Vec2): PartMapping {
            val gStart = Vec2.mid(rig["waist$side"], waistC)
            val gEnd = Vec2.mid(rig["legOut$side"], rig["legIn$side"])
            val bodyStart = Vec2.mid(waistBody, Vec2.mid(wl, wr))
            val tc = ((rig[Anchor.CROTCH].y - gStart.y) / max(gEnd.y - gStart.y, 1f)).coerceIn(0.1f, 0.6f)
            return if (rig.category == GarmentCategory.PANTS) {
                val tk = tc + (1f - tc) * 0.5f
                StripMapping(gStart, gEnd, floatArrayOf(0f, tc, tk, 1f), listOf(bodyStart, hip, knee, ankle), k)
            } else {
                // Shorts: real length along hip → knee → ankle.
                val path = listOf(bodyStart, hip, knee, ankle)
                val len = gStart.dist(gEnd) * k
                StripMapping(gStart, gEnd, floatArrayOf(0f, 1f), listOf(bodyStart, pointAlong(path, len)), k)
            }
        }
        return mapOf(
            PartKind.LEG_L to leg("L", wl, b.hipL, b.kneeL, b.ankleL),
            PartKind.LEG_R to leg("R", wr, b.hipR, b.kneeR, b.ankleR),
        )
    }

    private fun skirt(rig: GarmentRig, b: BodyFrame): Map<PartKind, PartMapping> {
        val wl = b.waistL(); val wr = b.waistR()
        val gWaistW = rig[Anchor.WAIST_L].dist(rig[Anchor.WAIST_R])
        val k = wl.dist(wr) / max(gWaistW, 1f)
        val gWaistC = Vec2.mid(rig[Anchor.WAIST_L], rig[Anchor.WAIST_R])
        val gHemC = Vec2.mid(rig[Anchor.HEM_L], rig[Anchor.HEM_R])
        val len = gWaistC.dist(gHemC) * k
        val waistC = Vec2.mid(wl, wr)
        val hemC = waistC + b.down * len
        val hemHalf = rig[Anchor.HEM_L].dist(rig[Anchor.HEM_R]) * k / 2
        val tps = ThinPlateSpline(
            listOf(rig[Anchor.WAIST_L], rig[Anchor.WAIST_R], gWaistC, rig[Anchor.HEM_L], rig[Anchor.HEM_R], gHemC),
            listOf(wl, wr, waistC, hemC - b.right * hemHalf, hemC + b.right * hemHalf, hemC),
            regularization = 1e-3,
        )
        return mapOf(PartKind.SKIRT to TpsMapping(tps))
    }

    private fun pointAlong(path: List<Vec2>, length: Float): Vec2 {
        var left = length
        for ((a, c) in path.zipWithNext()) {
            val d = a.dist(c)
            if (left <= d) return a.lerp(c, left / max(d, 1f))
            left -= d
        }
        val (a, c) = path[path.size - 2] to path.last()
        return c + (c - a).normalized() * left
    }
}
