package com.fitroom.app.tryon.geometry

import kotlin.math.abs
import kotlin.math.ln

/**
 * 2D thin-plate spline mapping source control points exactly onto target points
 * with the smoothest possible bending in between. Used to fit the garment torso
 * (and skirts) to the tracked body. Solving is O(n^3) for n control points;
 * with ~7 points it costs microseconds per frame.
 */
class ThinPlateSpline(private val src: List<Vec2>, dst: List<Vec2>, regularization: Double = 0.0) {
    private val n = src.size
    private val wx: DoubleArray
    private val wy: DoubleArray

    init {
        require(n >= 3 && dst.size == n) { "need >= 3 matching control points" }
        val m = n + 3
        val a = Array(m) { DoubleArray(m) }
        for (i in 0 until n) {
            for (j in 0 until n) a[i][j] = if (i == j) regularization else kernel(src[i], src[j])
            a[i][n] = 1.0; a[i][n + 1] = src[i].x.toDouble(); a[i][n + 2] = src[i].y.toDouble()
            a[n][i] = 1.0; a[n + 1][i] = src[i].x.toDouble(); a[n + 2][i] = src[i].y.toDouble()
        }
        val bx = DoubleArray(m) { if (it < n) dst[it].x.toDouble() else 0.0 }
        val by = DoubleArray(m) { if (it < n) dst[it].y.toDouble() else 0.0 }
        wx = solve(a.map { it.copyOf() }.toTypedArray(), bx)
        wy = solve(a.map { it.copyOf() }.toTypedArray(), by)
    }

    fun map(p: Vec2): Vec2 {
        var x = wx[n] + wx[n + 1] * p.x + wx[n + 2] * p.y
        var y = wy[n] + wy[n + 1] * p.x + wy[n + 2] * p.y
        for (i in 0 until n) {
            val u = kernel(p, src[i])
            x += wx[i] * u
            y += wy[i] * u
        }
        return Vec2(x.toFloat(), y.toFloat())
    }

    private fun kernel(a: Vec2, b: Vec2): Double {
        val dx = (a.x - b.x).toDouble()
        val dy = (a.y - b.y).toDouble()
        val r2 = dx * dx + dy * dy
        return if (r2 < 1e-12) 0.0 else r2 * ln(r2) * 0.5  // r^2 log r
    }

    /** Gaussian elimination with partial pivoting. */
    private fun solve(a: Array<DoubleArray>, b: DoubleArray): DoubleArray {
        val m = b.size
        for (c in 0 until m) {
            var p = c
            for (r in c + 1 until m) if (abs(a[r][c]) > abs(a[p][c])) p = r
            if (abs(a[p][c]) < 1e-12) continue  // degenerate (e.g. collinear points); leave column
            val tr = a[c]; a[c] = a[p]; a[p] = tr
            val tb = b[c]; b[c] = b[p]; b[p] = tb
            for (r in c + 1 until m) {
                val f = a[r][c] / a[c][c]
                if (f == 0.0) continue
                for (k in c until m) a[r][k] -= f * a[c][k]
                b[r] -= f * b[c]
            }
        }
        val x = DoubleArray(m)
        for (r in m - 1 downTo 0) {
            var s = b[r]
            for (k in r + 1 until m) s -= a[r][k] * x[k]
            x[r] = if (abs(a[r][r]) < 1e-12) 0.0 else s / a[r][r]
        }
        return x
    }
}
