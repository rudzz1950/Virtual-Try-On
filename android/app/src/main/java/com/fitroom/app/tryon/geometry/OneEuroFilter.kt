package com.fitroom.app.tryon.geometry

import kotlin.math.PI
import kotlin.math.abs

/**
 * One Euro filter (Casiez et al.): smooths jitter when still, stays responsive
 * when moving. One instance per scalar signal.
 */
class OneEuroFilter(
    private val minCutoff: Double = 1.2,
    private val beta: Double = 0.02,
    private val dCutoff: Double = 1.0,
) {
    private var xPrev = 0.0
    private var dxPrev = 0.0
    private var tPrev = -1.0

    fun filter(x: Double, tSeconds: Double): Double {
        if (tPrev < 0) {
            tPrev = tSeconds; xPrev = x; dxPrev = 0.0
            return x
        }
        val dt = (tSeconds - tPrev).coerceAtLeast(1e-3)
        tPrev = tSeconds
        val dx = (x - xPrev) / dt
        val edx = lowpass(dx, dxPrev, alpha(dCutoff, dt))
        dxPrev = edx
        val cutoff = minCutoff + beta * abs(edx)
        val ex = lowpass(x, xPrev, alpha(cutoff, dt))
        xPrev = ex
        return ex
    }

    fun reset() { tPrev = -1.0 }

    private fun alpha(cutoff: Double, dt: Double): Double {
        val tau = 1.0 / (2 * PI * cutoff)
        return 1.0 / (1.0 + tau / dt)
    }

    private fun lowpass(x: Double, prev: Double, a: Double) = a * x + (1 - a) * prev
}

/** Smooths a set of 2D landmarks. */
class LandmarkSmoother(size: Int, minCutoff: Double = 1.2, beta: Double = 0.02) {
    private val fx = Array(size) { OneEuroFilter(minCutoff, beta) }
    private val fy = Array(size) { OneEuroFilter(minCutoff, beta) }

    fun smooth(points: List<Vec2>, tSeconds: Double): List<Vec2> =
        points.mapIndexed { i, p ->
            if (i >= fx.size) p else Vec2(fx[i].filter(p.x.toDouble(), tSeconds).toFloat(), fy[i].filter(p.y.toDouble(), tSeconds).toFloat())
        }

    fun reset() { fx.forEach { it.reset() }; fy.forEach { it.reset() } }
}
