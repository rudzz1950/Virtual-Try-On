package com.fitroom.app.garments

import android.content.Context
import android.graphics.BitmapFactory
import com.fitroom.app.data.GarmentRepository
import com.fitroom.app.domain.catalog.Garment
import com.fitroom.app.domain.style.Aesthetic
import com.fitroom.app.domain.style.FitPreference
import com.fitroom.app.domain.style.GarmentCategory
import com.fitroom.app.tryon.geometry.Vec2
import java.io.File
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import kotlinx.serialization.Serializable
import kotlinx.serialization.json.Json

/** Optional sample wardrobe bundled in assets/starter, for trying the app before adding your own clothes. */
class StarterCatalog(private val context: Context, private val repo: GarmentRepository) {

    @Serializable
    private data class Item(
        val id: String, val name: String, val category: String, val file: String,
        val width: Int, val height: Int, val aesthetics: List<String>, val formality: Int, val fit: String,
        val anchors: Map<String, Vec2>,
    )

    suspend fun install(): Int = withContext(Dispatchers.IO) {
        val items = Json { ignoreUnknownKeys = true }
            .decodeFromString<List<Item>>(context.assets.open("starter/starter.json").bufferedReader().readText())
        val dir = File(context.filesDir, "garments").apply { mkdirs() }
        var added = 0
        for (it in items) {
            val id = "starter-${it.id}"
            if (repo.get(id) != null) continue
            val dest = File(dir, "$id.png")
            context.assets.open("starter/${it.file}").use { input -> dest.outputStream().use { input.copyTo(it) } }
            val colors = BitmapFactory.decodeFile(dest.absolutePath)?.let { bmp -> GarmentImporter.dominantColors(bmp).also { bmp.recycle() } }.orEmpty()
            repo.save(Garment(
                id = id, name = it.name, category = GarmentCategory.valueOf(it.category),
                imagePath = dest.absolutePath, imageWidth = it.width, imageHeight = it.height,
                anchors = it.anchors, aesthetics = it.aesthetics.map(Aesthetic::valueOf).toSet(),
                formality = it.formality, colors = colors, fit = FitPreference.valueOf(it.fit),
            ))
            added++
        }
        added
    }
}
