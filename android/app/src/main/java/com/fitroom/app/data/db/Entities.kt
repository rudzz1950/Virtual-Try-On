package com.fitroom.app.data.db

import androidx.room.Entity
import androidx.room.PrimaryKey

@Entity(tableName = "garments")
data class GarmentEntity(
    @PrimaryKey val id: String,
    val name: String,
    val category: String,
    val imagePath: String,
    val imageWidth: Int,
    val imageHeight: Int,
    val anchorsJson: String,
    val aesthetics: String,   // comma-separated enum names
    val formality: Int,
    val colors: String,       // comma-separated ARGB ints
    val fit: String,
    val lengthFactor: Float,
    val favorite: Boolean,
    val createdAt: Long,
)

@Entity(tableName = "looks")
data class LookEntity(
    @PrimaryKey(autoGenerate = true) val id: Long = 0,
    val topId: String?,
    val bottomId: String?,
    val occasion: String,
    val ratingJson: String?,
    val snapshotPath: String?,
    val hdImagePath: String? = null,
    val favorite: Boolean = false,
    val createdAt: Long = System.currentTimeMillis(),
)
