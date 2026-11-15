package com.fitroom.app.domain.catalog

import com.fitroom.app.domain.style.Aesthetic
import com.fitroom.app.domain.style.FitPreference
import com.fitroom.app.domain.style.GarmentCategory
import com.fitroom.app.tryon.geometry.Vec2

/** A garment in the user's catalog. The cut-out image lives in app storage. */
data class Garment(
    val id: String,
    val name: String,
    val category: GarmentCategory,
    val imagePath: String,
    val imageWidth: Int,
    val imageHeight: Int,
    val anchors: Map<String, Vec2>,
    val aesthetics: Set<Aesthetic>,
    val formality: Int,
    val colors: List<Int>,          // dominant ARGB colours, most common first
    val fit: FitPreference,
    val lengthFactor: Float = 0f,    // user length tweak for tops, in torso lengths (+ longer)
    val favorite: Boolean = false,
    val createdAt: Long = System.currentTimeMillis(),
) {
    val isTop: Boolean get() = category.isTop
}
