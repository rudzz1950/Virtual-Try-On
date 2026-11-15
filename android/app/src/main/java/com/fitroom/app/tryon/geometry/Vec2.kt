package com.fitroom.app.tryon.geometry

import kotlin.math.hypot
import kotlinx.serialization.Serializable

@Serializable
data class Vec2(val x: Float, val y: Float) {
    operator fun plus(o: Vec2) = Vec2(x + o.x, y + o.y)
    operator fun minus(o: Vec2) = Vec2(x - o.x, y - o.y)
    operator fun times(s: Float) = Vec2(x * s, y * s)
    operator fun div(s: Float) = Vec2(x / s, y / s)
    operator fun unaryMinus() = Vec2(-x, -y)
    infix fun dot(o: Vec2) = x * o.x + y * o.y
    val length: Float get() = hypot(x, y)
    fun normalized(): Vec2 = length.let { if (it < 1e-6f) Vec2(0f, 0f) else this / it }
    /** Rotate +90° in y-down image coordinates (right → down). */
    fun perp(): Vec2 = Vec2(-y, x)
    fun lerp(o: Vec2, t: Float) = Vec2(x + (o.x - x) * t, y + (o.y - y) * t)
    fun dist(o: Vec2) = (this - o).length

    companion object {
        val ZERO = Vec2(0f, 0f)
        fun mid(a: Vec2, b: Vec2) = Vec2((a.x + b.x) / 2f, (a.y + b.y) / 2f)
    }
}
