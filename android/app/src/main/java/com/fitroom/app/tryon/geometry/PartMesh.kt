package com.fitroom.app.tryon.geometry

/**
 * A grid laid over one garment part (in garment-image pixels). Only cells that
 * contain garment pixels are kept, so empty corners cost nothing to draw.
 */
class PartGrid(
    val kind: PartKind,
    val x0: Float, val y0: Float, val x1: Float, val y1: Float,
    val cols: Int, val rows: Int,
    private val used: BooleanArray,   // rows * cols
) {
    fun cellUsed(c: Int, r: Int) = used[r * cols + c]
    val usedCells: Int get() = used.count { it }

    companion object {
        /**
         * Builds a grid from an alpha/ownership test. [covered] says whether the
         * garment pixel (x, y) belongs to this part.
         */
        fun build(kind: PartKind, width: Int, height: Int, cellPx: Int, covered: (Int, Int) -> Boolean): PartGrid? {
            var minX = width; var minY = height; var maxX = -1; var maxY = -1
            val step = (cellPx / 4).coerceAtLeast(1)
            for (y in 0 until height step step) for (x in 0 until width step step) {
                if (covered(x, y)) {
                    if (x < minX) minX = x; if (y < minY) minY = y
                    if (x > maxX) maxX = x; if (y > maxY) maxY = y
                }
            }
            if (maxX < 0) return null
            minX = (minX - step).coerceAtLeast(0); minY = (minY - step).coerceAtLeast(0)
            maxX = (maxX + step).coerceAtMost(width - 1); maxY = (maxY + step).coerceAtMost(height - 1)
            val cols = ((maxX - minX) / cellPx + 1).coerceAtLeast(1)
            val rows = ((maxY - minY) / cellPx + 1).coerceAtLeast(1)
            val cw = (maxX - minX + 1).toFloat() / cols
            val ch = (maxY - minY + 1).toFloat() / rows
            val used = BooleanArray(cols * rows)
            for (r in 0 until rows) for (c in 0 until cols) {
                val cx0 = minX + c * cw; val cy0 = minY + r * ch
                val sub = 4
                loop@ for (sy in 0..sub) for (sx in 0..sub) {
                    val x = (cx0 + cw * sx / sub).toInt().coerceAtMost(width - 1)
                    val y = (cy0 + ch * sy / sub).toInt().coerceAtMost(height - 1)
                    if (covered(x, y)) { used[r * cols + c] = true; break@loop }
                }
            }
            return PartGrid(kind, minX.toFloat(), minY.toFloat(), (maxX + 1).toFloat(), (maxY + 1).toFloat(), cols, rows, used)
        }
    }
}

object MeshBuilder {
    /** Floats per vertex: screen x, y and texture u, v. */
    const val STRIDE = 4

    /**
     * Writes two triangles per used cell into [out] (resized if needed) and
     * returns the number of vertices. Texture coords are normalised to the
     * garment image size.
     */
    fun build(grid: PartGrid, mapping: PartMapping, texW: Int, texH: Int, out: FloatArray? = null): Pair<FloatArray, Int> {
        val cols = grid.cols; val rows = grid.rows
        val cw = (grid.x1 - grid.x0) / cols
        val ch = (grid.y1 - grid.y0) / rows
        // Map each grid vertex once.
        val mapped = arrayOfNulls<Vec2>((cols + 1) * (rows + 1))
        fun vertex(c: Int, r: Int): Vec2 {
            val idx = r * (cols + 1) + c
            return mapped[idx] ?: mapping.map(Vec2(grid.x0 + c * cw, grid.y0 + r * ch)).also { mapped[idx] = it }
        }
        val needed = grid.usedCells * 6 * STRIDE
        val buf = if (out != null && out.size >= needed) out else FloatArray(needed)
        var o = 0
        fun put(c: Int, r: Int) {
            val p = vertex(c, r)
            buf[o++] = p.x; buf[o++] = p.y
            buf[o++] = (grid.x0 + c * cw) / texW; buf[o++] = (grid.y0 + r * ch) / texH
        }
        for (r in 0 until rows) for (c in 0 until cols) {
            if (!grid.cellUsed(c, r)) continue
            put(c, r); put(c + 1, r); put(c, r + 1)
            put(c + 1, r); put(c + 1, r + 1); put(c, r + 1)
        }
        return buf to o / STRIDE
    }
}
