package com.fitroom.app.ui.tryon

import android.graphics.Bitmap
import androidx.lifecycle.ViewModel
import androidx.lifecycle.viewModelScope
import com.fitroom.app.AppContainer
import com.fitroom.app.domain.catalog.Garment
import com.fitroom.app.domain.rating.OutfitRater
import com.fitroom.app.domain.rating.OutfitRating
import com.fitroom.app.domain.style.Occasion
import com.fitroom.app.domain.style.StyleProfile
import com.fitroom.app.tryon.TryOnEngine
import java.io.File
import java.io.FileOutputStream
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import kotlinx.coroutines.suspendCancellableCoroutine
import kotlinx.coroutines.withContext
import kotlin.coroutines.resume

class TryOnViewModel(private val c: AppContainer, initialTop: String?, initialBottom: String?) : ViewModel() {

    data class Suggestion(val garment: Garment, val score: Int)

    data class State(
        val closet: List<Garment> = emptyList(),
        val top: Garment? = null,
        val bottom: Garment? = null,
        val occasion: Occasion = Occasion.EVERYDAY,
        val profile: StyleProfile = StyleProfile.DEFAULT,
        val rating: OutfitRating? = null,
        val suggestions: List<Suggestion> = emptyList(),
        val message: String? = null,
        val hdBusy: Boolean = false,
        val hdResult: Bitmap? = null,
        val hdConfigured: Boolean = false,
        val useFrontCamera: Boolean = true,
    )

    val engine = TryOnEngine(c.context, viewModelScope)
    private val _state = MutableStateFlow(State())
    val state = _state.asStateFlow()

    init {
        viewModelScope.launch {
            val profile = c.settings.profile.first()
            _state.update { it.copy(profile = profile, occasion = profile.occasions.firstOrNull() ?: Occasion.EVERYDAY) }
        }
        viewModelScope.launch {
            c.garments.garments.collect { closet ->
                _state.update { s ->
                    s.copy(
                        closet = closet,
                        top = s.top?.let { t -> closet.find { it.id == t.id } } ?: if (s.closet.isEmpty()) closet.find { it.id == initialTop } else null,
                        bottom = s.bottom?.let { b -> closet.find { it.id == b.id } } ?: if (s.closet.isEmpty()) closet.find { it.id == initialBottom } else null,
                    )
                }
                applyOutfit()
            }
        }
        viewModelScope.launch { c.settings.hdBackend.collect { cfg -> _state.update { it.copy(hdConfigured = cfg.isConfigured) } } }
    }

    fun select(g: Garment) {
        _state.update { s ->
            if (g.isTop) s.copy(top = if (s.top?.id == g.id) null else g, rating = null)
            else s.copy(bottom = if (s.bottom?.id == g.id) null else g, rating = null)
        }
        applyOutfit()
    }

    fun setOccasion(o: Occasion) = _state.update { it.copy(occasion = o, rating = null) }
    fun flipCamera() = _state.update { it.copy(useFrontCamera = !it.useFrontCamera) }
    fun dismissRating() = _state.update { it.copy(rating = null) }
    fun dismissMessage() = _state.update { it.copy(message = null) }
    fun dismissHd() = _state.update { it.copy(hdResult = null) }

    private fun applyOutfit() = engine.setOutfit(_state.value.top, _state.value.bottom)

    fun rate() {
        val s = _state.value
        if (s.top == null && s.bottom == null) { _state.update { it.copy(message = "Pick a top or bottom first.") }; return }
        val rating = OutfitRater.rate(s.top, s.bottom, s.occasion, s.profile, engine.lastFit)
        val anchor = s.top ?: s.bottom!!
        val suggestions = OutfitRater.bestPartners(anchor, s.closet, s.occasion, s.profile)
            .filter { (g, score) -> score > rating.overall && g.id != s.bottom?.id && g.id != s.top?.id }
            .map { Suggestion(it.first, it.second) }
        _state.update { it.copy(rating = rating, suggestions = suggestions) }
    }

    fun saveLook() = viewModelScope.launch {
        val s = _state.value
        if (s.top == null && s.bottom == null) return@launch
        val snapshot = suspendCancellableCoroutine { cont -> engine.renderer.requestSnapshot { cont.resume(it) }; engine.surface?.requestRender() }
        val path = withContext(Dispatchers.IO) { writeJpeg(snapshot, "looks") }
        val rating = s.rating ?: OutfitRater.rate(s.top, s.bottom, s.occasion, s.profile, engine.lastFit)
        c.looks.save(s.top?.id, s.bottom?.id, s.occasion, rating, path, null)
        _state.update { it.copy(message = "Look saved") }
    }

    fun hdTryOn() = viewModelScope.launch {
        val s = _state.value
        val frame = engine.lastFrame
        if (frame == null || (s.top == null && s.bottom == null)) { _state.update { it.copy(message = "Stand in view and pick a garment first.") }; return@launch }
        _state.update { it.copy(hdBusy = true) }
        try {
            val cfg = c.settings.hdBackend.first()
            val result = c.hdClient.generate(cfg, frame, s.top?.let { File(it.imagePath) }, s.bottom?.let { File(it.imagePath) })
            _state.update { it.copy(hdBusy = false, hdResult = result) }
        } catch (t: Throwable) {
            _state.update { it.copy(hdBusy = false, message = t.message ?: "HD try-on failed.") }
        }
    }

    fun saveHd() = viewModelScope.launch {
        val s = _state.value
        val img = s.hdResult ?: return@launch
        val path = withContext(Dispatchers.IO) { writeJpeg(img, "looks") }
        val rating = OutfitRater.rate(s.top, s.bottom, s.occasion, s.profile, engine.lastFit)
        c.looks.save(s.top?.id, s.bottom?.id, s.occasion, rating, path, path)
        _state.update { it.copy(hdResult = null, message = "HD look saved") }
    }

    private fun writeJpeg(bmp: Bitmap, folder: String): String {
        val dir = File(c.context.filesDir, folder).apply { mkdirs() }
        val f = File(dir, "${System.currentTimeMillis()}.jpg")
        FileOutputStream(f).use { bmp.compress(Bitmap.CompressFormat.JPEG, 90, it) }
        return f.absolutePath
    }

    override fun onCleared() = engine.close()
}
