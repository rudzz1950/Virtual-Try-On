package com.fitroom.app.tryon.geometry

import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.max
import kotlin.math.sin

/**
 * Regions of the camera image that must stay on top of the garment: hands
 * always, and forearms when the top has short sleeves (or no top is worn).
 * Output is a triangle list (x, y pairs) in image pixels; the renderer fills
 * it with camera pixels gated by the person-segmentation mask.
 */
object Occluders {

    fun build(body: BodyFrame, forearms: Boolean): FloatArray {
        val out = ArrayList<Float>(512)
        val sw = body.shoulderWidth
        val p = body.pose
        fun hand(wrist: Int, pinky: Int, index: Int, thumb: Int) {
            if (!p.visible(wrist, 0.5f)) return
            val pts = listOf(wrist, pinky, index, thumb).filter { p.visible(it, 0.3f) }.map { p[it] }
            val c = pts.reduce { a, b -> a + b } / pts.size.toFloat()
            val r = max(pts.maxOf { it.dist(c) } * 1.35f, sw * 0.08f)
            disc(out, c, r)
        }
        hand(BodyPose.WRIST_R, BodyPose.PINKY_R, BodyPose.INDEX_R, BodyPose.THUMB_R)
        hand(BodyPose.WRIST_L, BodyPose.PINKY_L, BodyPose.INDEX_L, BodyPose.THUMB_L)
        if (forearms) {
            if (p.visible(BodyPose.ELBOW_R) && p.visible(BodyPose.WRIST_R)) capsule(out, p[BodyPose.ELBOW_R], p[BodyPose.WRIST_R], sw * 0.085f)
            if (p.visible(BodyPose.ELBOW_L) && p.visible(BodyPose.WRIST_L)) capsule(out, p[BodyPose.ELBOW_L], p[BodyPose.WRIST_L], sw * 0.085f)
        }
        return out.toFloatArray()
    }

    private fun disc(out: MutableList<Float>, c: Vec2, r: Float, segments: Int = 18) {
        for (i in 0 until segments) {
            val a0 = 2 * PI * i / segments; val a1 = 2 * PI * (i + 1) / segments
            out += c.x; out += c.y
            out += c.x + r * cos(a0).toFloat(); out += c.y + r * sin(a0).toFloat()
            out += c.x + r * cos(a1).toFloat(); out += c.y + r * sin(a1).toFloat()
        }
    }

    private fun capsule(out: MutableList<Float>, a: Vec2, b: Vec2, r: Float) {
        val n = (b - a).normalized().perp() * r
        val q = listOf(a + n, b + n, b - n, a - n)
        out += listOf(q[0].x, q[0].y, q[1].x, q[1].y, q[2].x, q[2].y, q[0].x, q[0].y, q[2].x, q[2].y, q[3].x, q[3].y)
        disc(out, a, r, 12); disc(out, b, r, 12)
    }
}
