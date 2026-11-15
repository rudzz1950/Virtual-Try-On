package com.fitroom.app.tryon

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import com.fitroom.app.domain.catalog.Garment
import com.fitroom.app.tryon.geometry.GarmentRig
import com.fitroom.app.tryon.geometry.PartGrid
import com.fitroom.app.tryon.geometry.PartKind
import com.fitroom.app.tryon.geometry.Vec2
import kotlin.math.max

/**
 * A garment prepared for live rendering: one masked bitmap and one mesh grid
 * per part (torso / sleeves / legs), so each part can bend independently
 * without dragging neighbouring pixels along.
 */
class GarmentAsset private constructor(
    val garment: Garment,
    val rig: GarmentRig,
    val parts: Map<PartKind, Part>,
    val width: Int,
    val height: Int,
) {
    class Part(val kind: PartKind, val bitmap: Bitmap, val grid: PartGrid)

    /** Unique key for GPU texture caching. */
    fun textureKey(kind: PartKind) = "${garment.id}:${kind.name}"

    fun recycle() = parts.values.forEach { it.bitmap.recycle() }

    companion object {
        private const val MAX_SIDE = 1024
        private const val CELL_PX = 24

        /** Decodes and splits the garment. Call off the main thread. */
        fun load(garment: Garment): GarmentAsset {
            val opts = BitmapFactory.Options().apply { inJustDecodeBounds = true }
            BitmapFactory.decodeFile(garment.imagePath, opts)
            var sample = 1
            while (max(opts.outWidth, opts.outHeight) / (sample * 2) >= MAX_SIDE) sample *= 2
            val src = BitmapFactory.decodeFile(garment.imagePath, BitmapFactory.Options().apply {
                inSampleSize = sample
                inPreferredConfig = Bitmap.Config.ARGB_8888
            }) ?: error("missing garment image ${garment.imagePath}")
            val w = src.width; val h = src.height
            // Anchors were marked on the full-size cut-out; scale them to the decoded size.
            val sx = w.toFloat() / garment.imageWidth; val sy = h.toFloat() / garment.imageHeight
            val rig = GarmentRig(garment.category, garment.anchors.mapValues { (_, v) -> Vec2(v.x * sx, v.y * sy) }, w, h)

            val px = IntArray(w * h).also { src.getPixels(it, 0, w, 0, 0, w, h) }
            src.recycle()
            // Part ownership per pixel (transparent pixels skipped: -1).
            val owner = IntArray(w * h) { i ->
                if ((px[i] ushr 24) == 0) -1 else rig.partAt((i % w).toFloat(), (i / w).toFloat()).ordinal
            }
            val parts = rig.parts.mapNotNull { kind ->
                val partPx = IntArray(w * h) { i -> if (owner[i] == kind.ordinal) px[i] else 0 }
                val grid = PartGrid.build(kind, w, h, CELL_PX) { x, y ->
                    (partPx[y * w + x] ushr 24) > 8
                } ?: return@mapNotNull null
                kind to Part(kind, Bitmap.createBitmap(partPx, w, h, Bitmap.Config.ARGB_8888), grid)
            }.toMap()
            return GarmentAsset(garment, rig, parts, w, h)
        }
    }
}
