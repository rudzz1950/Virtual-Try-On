package com.fitroom.app.garments

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Color
import android.graphics.ImageDecoder
import android.net.Uri
import android.os.Build
import com.fitroom.app.domain.style.GarmentCategory
import com.fitroom.app.tryon.geometry.Vec2
import com.google.mlkit.vision.common.InputImage
import com.google.mlkit.vision.segmentation.subject.SubjectSegmentation
import com.google.mlkit.vision.segmentation.subject.SubjectSegmenterOptions
import java.io.File
import java.io.FileOutputStream
import java.util.ArrayDeque
import java.util.UUID
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.sqrt
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.tasks.await
import kotlinx.coroutines.withContext

/** Result of importing a photo, before the user confirms details. */
data class GarmentDraft(
    val id: String,
    val imagePath: String,
    val width: Int,
    val height: Int,
    val colors: List<Int>,
    val usedFallbackCutout: Boolean,
)

/**
 * Turns a garment photo into a clean cut-out:
 *  1. decode + downscale (max 1024 px, the size live try-on renders at)
 *  2. remove the background (ML Kit subject segmentation; plain-background
 *     flood fill if the ML Kit module isn't available on the device)
 *  3. crop to the garment, save as PNG in app storage
 *  4. extract dominant colours for rating and search
 */
class GarmentImporter(private val context: Context) {

    private val dir = File(context.filesDir, "garments").apply { mkdirs() }

    suspend fun import(uri: Uri): GarmentDraft = withContext(Dispatchers.Default) {
        val src = decode(uri, 1024)
        val (cut, fallback) = runCatching { segmentWithMlKit(src) to false }
            .getOrElse { removePlainBackground(src) to true }
        val cropped = cropToContent(cut, pad = 8)
        val id = UUID.randomUUID().toString()
        val file = File(dir, "$id.png")
        withContext(Dispatchers.IO) { FileOutputStream(file).use { cropped.compress(Bitmap.CompressFormat.PNG, 100, it) } }
        GarmentDraft(id, file.absolutePath, cropped.width, cropped.height, dominantColors(cropped), fallback)
    }

    fun estimateAnchors(draft: GarmentDraft, category: GarmentCategory): Map<String, Vec2> {
        val bmp = BitmapFactory.decodeFile(draft.imagePath) ?: return emptyMap()
        val w = bmp.width; val h = bmp.height
        val px = IntArray(w * h).also { bmp.getPixels(it, 0, w, 0, 0, w, h) }
        return AnchorEstimator(w, h) { x, y -> (px[y * w + x] ushr 24) > 100 }.estimate(category)
    }

    /** Removes a draft that the user cancelled. */
    fun discard(draft: GarmentDraft) { File(draft.imagePath).delete() }

    private fun decode(uri: Uri, maxSide: Int): Bitmap {
        val bmp = if (Build.VERSION.SDK_INT >= 28) {
            ImageDecoder.decodeBitmap(ImageDecoder.createSource(context.contentResolver, uri)) { decoder, info, _ ->
                val s = info.size
                val scale = maxSide.toFloat() / max(s.width, s.height)
                if (scale < 1f) decoder.setTargetSize((s.width * scale).toInt(), (s.height * scale).toInt())
                decoder.allocator = ImageDecoder.ALLOCATOR_SOFTWARE
            }
        } else {
            val opts = BitmapFactory.Options().apply { inJustDecodeBounds = true }
            context.contentResolver.openInputStream(uri).use { BitmapFactory.decodeStream(it, null, opts) }
            var sample = 1
            while (max(opts.outWidth, opts.outHeight) / (sample * 2) >= maxSide) sample *= 2
            context.contentResolver.openInputStream(uri).use {
                BitmapFactory.decodeStream(it, null, BitmapFactory.Options().apply { inSampleSize = sample })
            } ?: error("Could not read that image")
        }
        return bmp.copy(Bitmap.Config.ARGB_8888, true)
    }

    private suspend fun segmentWithMlKit(src: Bitmap): Bitmap {
        val options = SubjectSegmenterOptions.Builder().enableForegroundBitmap().build()
        val segmenter = SubjectSegmentation.getClient(options)
        try {
            val result = segmenter.process(InputImage.fromBitmap(src, 0)).await()
            return result.foregroundBitmap ?: error("no subject found")
        } finally {
            segmenter.close()
        }
    }

    /**
     * Product photos are usually shot on a plain background: flood-fill from the
     * borders, removing pixels close to the border colour.
     */
    private fun removePlainBackground(src: Bitmap): Bitmap {
        val w = src.width; val h = src.height
        val px = IntArray(w * h).also { src.getPixels(it, 0, w, 0, 0, w, h) }
        val corners = listOf(px[0], px[w - 1], px[(h - 1) * w], px[h * w - 1])
        val bg = corners.groupingBy { it and 0xF0F0F0 }.eachCount().maxBy { it.value }.key.let { key -> corners.first { (it and 0xF0F0F0) == key } }
        val tol = 38
        fun similar(c: Int) = abs(Color.red(c) - Color.red(bg)) + abs(Color.green(c) - Color.green(bg)) + abs(Color.blue(c) - Color.blue(bg)) < tol * 2
        val removed = BooleanArray(w * h)
        val queue = ArrayDeque<Int>()
        for (x in 0 until w) { queue += x; queue += (h - 1) * w + x }
        for (y in 0 until h) { queue += y * w; queue += y * w + w - 1 }
        while (queue.isNotEmpty()) {
            val i = queue.removeFirst()
            if (removed[i] || !similar(px[i])) continue
            removed[i] = true
            val x = i % w; val y = i / w
            if (x > 0) queue += i - 1; if (x < w - 1) queue += i + 1
            if (y > 0) queue += i - w; if (y < h - 1) queue += i + w
        }
        for (i in px.indices) if (removed[i]) px[i] = 0
        return Bitmap.createBitmap(px, w, h, Bitmap.Config.ARGB_8888)
    }

    private fun cropToContent(src: Bitmap, pad: Int): Bitmap {
        val w = src.width; val h = src.height
        val px = IntArray(w * h).also { src.getPixels(it, 0, w, 0, 0, w, h) }
        var x0 = w; var y0 = h; var x1 = -1; var y1 = -1
        for (y in 0 until h) for (x in 0 until w) if ((px[y * w + x] ushr 24) > 40) {
            if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y
        }
        if (x1 < 0) error("No garment found in that photo. Try a photo on a plain background.")
        x0 = (x0 - pad).coerceAtLeast(0); y0 = (y0 - pad).coerceAtLeast(0)
        x1 = (x1 + pad).coerceAtMost(w - 1); y1 = (y1 + pad).coerceAtMost(h - 1)
        return Bitmap.createBitmap(src, x0, y0, x1 - x0 + 1, y1 - y0 + 1)
    }

    companion object {
        /** k-means (k=4) over opaque pixels; returns cluster colours by size. */
        fun dominantColors(bmp: Bitmap, k: Int = 4): List<Int> {
            val w = bmp.width; val h = bmp.height
            val px = IntArray(w * h).also { bmp.getPixels(it, 0, w, 0, 0, w, h) }
            val step = max(1, sqrt((w * h) / 6000.0).toInt())
            val samples = ArrayList<FloatArray>()
            for (y in 0 until h step step) for (x in 0 until w step step) {
                val c = px[y * w + x]
                if ((c ushr 24) > 200) samples += floatArrayOf(Color.red(c).toFloat(), Color.green(c).toFloat(), Color.blue(c).toFloat())
            }
            if (samples.isEmpty()) return emptyList()
            val centers = Array(k) { samples[(it * samples.size) / k].copyOf() }
            val assign = IntArray(samples.size)
            repeat(10) {
                for ((i, s) in samples.withIndex()) {
                    assign[i] = centers.indices.minBy { c -> (0..2).sumOf { d -> ((s[d] - centers[c][d]) * (s[d] - centers[c][d])).toDouble() } }
                }
                for (c in centers.indices) {
                    val members = samples.indices.filter { assign[it] == c }
                    if (members.isNotEmpty()) for (d in 0..2) centers[c][d] = members.map { samples[it][d] }.average().toFloat()
                }
            }
            val counts = IntArray(k).also { cnt -> assign.forEach { cnt[it]++ } }
            // Drop clusters that are just lighter/darker shading of a bigger colour (folds, shadows).
            val kept = ArrayList<Int>()
            for (c in centers.indices.filter { counts[it] > samples.size / 20 }.sortedByDescending { counts[it] }) {
                val dup = kept.any { o -> sqrt((0..2).sumOf { d -> ((centers[c][d] - centers[o][d]) * (centers[c][d] - centers[o][d])).toDouble() }) < 48.0 }
                if (!dup) kept += c
            }
            return kept.map { Color.rgb(centers[it][0].toInt(), centers[it][1].toInt(), centers[it][2].toInt()) }
        }
    }
}
