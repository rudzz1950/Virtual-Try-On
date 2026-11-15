package com.fitroom.app.data

import android.content.Context
import androidx.datastore.core.DataStore
import androidx.datastore.preferences.core.Preferences
import androidx.datastore.preferences.core.booleanPreferencesKey
import androidx.datastore.preferences.core.edit
import androidx.datastore.preferences.core.stringPreferencesKey
import androidx.datastore.preferences.preferencesDataStore
import com.fitroom.app.data.db.GarmentDao
import com.fitroom.app.data.db.GarmentEntity
import com.fitroom.app.data.db.LookDao
import com.fitroom.app.data.db.LookEntity
import com.fitroom.app.domain.catalog.Garment
import com.fitroom.app.domain.rating.OutfitRating
import com.fitroom.app.domain.style.Aesthetic
import com.fitroom.app.domain.style.FitPreference
import com.fitroom.app.domain.style.GarmentCategory
import com.fitroom.app.domain.style.Occasion
import com.fitroom.app.domain.style.StyleProfile
import com.fitroom.app.tryon.geometry.Vec2
import java.io.File
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.map
import kotlinx.coroutines.withContext
import kotlinx.serialization.encodeToString
import kotlinx.serialization.json.Json

internal val json = Json { ignoreUnknownKeys = true }

class GarmentRepository(private val dao: GarmentDao, private val looks: LookDao) {
    val garments: Flow<List<Garment>> = dao.observeAll().map { list -> list.mapNotNull { it.toDomainOrNull() } }

    suspend fun get(id: String): Garment? = dao.get(id)?.toDomainOrNull()

    suspend fun save(g: Garment) = dao.upsert(g.toEntity())

    suspend fun setFavorite(id: String, favorite: Boolean) = dao.setFavorite(id, favorite)

    /** Deletes the garment and its image; looks that used it keep their snapshot. */
    suspend fun delete(g: Garment) = withContext(Dispatchers.IO) {
        dao.delete(g.id)
        File(g.imagePath).delete()
    }

    suspend fun isEmpty() = dao.count() == 0
}

class LookRepository(private val dao: LookDao) {
    data class Look(
        val id: Long, val topId: String?, val bottomId: String?, val occasion: Occasion,
        val rating: OutfitRating?, val snapshotPath: String?, val hdImagePath: String?,
        val favorite: Boolean, val createdAt: Long,
    )

    val looks: Flow<List<Look>> = dao.observeAll().map { list ->
        list.map { e ->
            Look(e.id, e.topId, e.bottomId, runCatching { Occasion.valueOf(e.occasion) }.getOrDefault(Occasion.EVERYDAY),
                e.ratingJson?.let { runCatching { json.decodeFromString<OutfitRating>(it) }.getOrNull() },
                e.snapshotPath, e.hdImagePath, e.favorite, e.createdAt)
        }
    }

    suspend fun save(topId: String?, bottomId: String?, occasion: Occasion, rating: OutfitRating?, snapshotPath: String?, hdPath: String? = null): Long =
        dao.insert(LookEntity(topId = topId, bottomId = bottomId, occasion = occasion.name,
            ratingJson = rating?.let { json.encodeToString(it) }, snapshotPath = snapshotPath, hdImagePath = hdPath))

    suspend fun setFavorite(id: Long, favorite: Boolean) = dao.setFavorite(id, favorite)

    suspend fun delete(look: Look) = withContext(Dispatchers.IO) {
        dao.delete(LookEntity(look.id, look.topId, look.bottomId, look.occasion.name, null, look.snapshotPath, look.hdImagePath, look.favorite, look.createdAt))
        look.snapshotPath?.let { File(it).delete() }
        look.hdImagePath?.let { File(it).delete() }
    }
}

private val Context.settingsStore: DataStore<Preferences> by preferencesDataStore(name = "settings")

/** Style profile and app settings. The HD backend key is stored only on this device. */
class SettingsRepository(private val context: Context) {
    private val profileKey = stringPreferencesKey("style_profile")
    private val onboardedKey = booleanPreferencesKey("onboarded")
    private val backendUrlKey = stringPreferencesKey("hd_backend_url")
    private val backendTokenKey = stringPreferencesKey("hd_backend_token")

    val profile: Flow<StyleProfile> = context.settingsStore.data.map { prefs ->
        prefs[profileKey]?.let { runCatching { json.decodeFromString<StyleProfile>(it) }.getOrNull() } ?: StyleProfile.DEFAULT
    }
    val onboarded: Flow<Boolean> = context.settingsStore.data.map { it[onboardedKey] ?: false }
    val hdBackend: Flow<HdBackendConfig> = context.settingsStore.data.map {
        HdBackendConfig(it[backendUrlKey].orEmpty(), it[backendTokenKey].orEmpty())
    }

    suspend fun saveProfile(profile: StyleProfile) = context.settingsStore.edit {
        it[profileKey] = json.encodeToString(profile)
        it[onboardedKey] = true
    }

    suspend fun saveHdBackend(config: HdBackendConfig) = context.settingsStore.edit {
        it[backendUrlKey] = config.url.trim().trimEnd('/')
        it[backendTokenKey] = config.token.trim()
    }
}

data class HdBackendConfig(val url: String, val token: String) {
    val isConfigured: Boolean get() = url.startsWith("https://") || url.startsWith("http://10.0.2.2")
}

// ---- mapping ----------------------------------------------------------------

private fun Garment.toEntity() = GarmentEntity(
    id, name, category.name, imagePath, imageWidth, imageHeight,
    json.encodeToString(anchors), aesthetics.joinToString(",") { it.name }, formality,
    colors.joinToString(","), fit.name, lengthFactor, favorite, createdAt,
)

private fun GarmentEntity.toDomainOrNull(): Garment? = runCatching {
    Garment(
        id = id, name = name, category = GarmentCategory.valueOf(category), imagePath = imagePath,
        imageWidth = imageWidth, imageHeight = imageHeight,
        anchors = json.decodeFromString<Map<String, Vec2>>(anchorsJson),
        aesthetics = aesthetics.split(',').filter { it.isNotBlank() }.mapNotNull { runCatching { Aesthetic.valueOf(it) }.getOrNull() }.toSet(),
        formality = formality,
        colors = colors.split(',').filter { it.isNotBlank() }.map { it.toInt() },
        fit = runCatching { FitPreference.valueOf(fit) }.getOrDefault(FitPreference.REGULAR),
        lengthFactor = lengthFactor, favorite = favorite, createdAt = createdAt,
    )
}.getOrNull()
