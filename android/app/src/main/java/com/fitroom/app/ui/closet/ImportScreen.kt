package com.fitroom.app.ui.closet

import android.net.Uri
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.PickVisualMediaRequest
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.gestures.detectDragGestures
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.safeDrawingPadding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.FilterChip
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.SegmentedButton
import androidx.compose.material3.SegmentedButtonDefaults
import androidx.compose.material3.SingleChoiceSegmentedButtonRow
import androidx.compose.material3.Slider
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.unit.dp
import androidx.lifecycle.ViewModel
import androidx.lifecycle.viewModelScope
import coil.compose.AsyncImage
import com.fitroom.app.AppContainer
import com.fitroom.app.domain.catalog.Garment
import com.fitroom.app.domain.style.Aesthetic
import com.fitroom.app.domain.style.FitPreference
import com.fitroom.app.domain.style.Formality
import com.fitroom.app.domain.style.GarmentCategory
import com.fitroom.app.garments.GarmentDraft
import com.fitroom.app.tryon.geometry.Anchor
import com.fitroom.app.tryon.geometry.Vec2
import java.io.File
import kotlin.math.min
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

class ImportViewModel(private val c: AppContainer) : ViewModel() {
    data class State(
        val processing: Boolean = false,
        val error: String? = null,
        val draft: GarmentDraft? = null,
        val name: String = "",
        val category: GarmentCategory = GarmentCategory.TEE,
        val anchors: Map<String, Vec2> = emptyMap(),
        val aesthetics: Set<Aesthetic> = emptySet(),
        val formality: Int = 2,
        val fit: FitPreference = FitPreference.REGULAR,
        val saved: Boolean = false,
    )

    private val _state = MutableStateFlow(State())
    val state = _state.asStateFlow()

    fun import(uri: Uri) = viewModelScope.launch {
        _state.update { it.copy(processing = true, error = null) }
        try {
            val draft = c.importer.import(uri)
            val anchors = withContext(Dispatchers.Default) { c.importer.estimateAnchors(draft, _state.value.category) }
            _state.update { it.copy(processing = false, draft = draft, anchors = anchors) }
        } catch (t: Throwable) {
            _state.update { it.copy(processing = false, error = t.message ?: "Couldn't process that photo.") }
        }
    }

    fun setCategory(cat: GarmentCategory) {
        val draft = _state.value.draft ?: return
        _state.update { it.copy(category = cat) }
        viewModelScope.launch {
            val anchors = withContext(Dispatchers.Default) { c.importer.estimateAnchors(draft, cat) }
            _state.update { it.copy(anchors = anchors) }
        }
    }

    fun moveAnchor(key: String, p: Vec2) = _state.update { it.copy(anchors = it.anchors + (key to p)) }
    fun setName(n: String) = _state.update { it.copy(name = n.take(40)) }
    fun toggleAesthetic(a: Aesthetic) = _state.update { s -> s.copy(aesthetics = if (a in s.aesthetics) s.aesthetics - a else s.aesthetics + a) }
    fun setFormality(f: Int) = _state.update { it.copy(formality = f) }
    fun setFit(f: FitPreference) = _state.update { it.copy(fit = f) }

    fun save() {
        val s = _state.value
        val d = s.draft ?: return
        val anchors = Anchor.required(s.category).associateWith { s.anchors[it] ?: return }
        viewModelScope.launch {
            c.garments.save(Garment(
                id = d.id, name = s.name.ifBlank { s.category.label }, category = s.category,
                imagePath = d.imagePath, imageWidth = d.width, imageHeight = d.height,
                anchors = anchors, aesthetics = s.aesthetics, formality = s.formality, colors = d.colors, fit = s.fit,
            ))
            _state.update { it.copy(saved = true) }
        }
    }

    fun cancel() { _state.value.draft?.takeIf { !_state.value.saved }?.let(c.importer::discard) }

    override fun onCleared() = cancel()
}

@OptIn(ExperimentalLayoutApi::class)
@Composable
fun ImportScreen(vm: ImportViewModel, onDone: () -> Unit) {
    val s by vm.state.collectAsState()
    val picker = rememberLauncherForActivityResult(ActivityResultContracts.PickVisualMedia()) { uri -> uri?.let(vm::import) }
    LaunchedEffect(s.saved) { if (s.saved) onDone() }
    LaunchedEffect(Unit) { if (s.draft == null) picker.launch(PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly)) }

    Column(Modifier.fillMaxSize().safeDrawingPadding().verticalScroll(rememberScrollState()).padding(20.dp)) {
        Text("Add garment", style = MaterialTheme.typography.headlineMedium)
        Spacer(Modifier.height(12.dp))
        when {
            s.processing -> Box(Modifier.fillMaxWidth().height(320.dp), contentAlignment = Alignment.Center) {
                Column(horizontalAlignment = Alignment.CenterHorizontally) {
                    CircularProgressIndicator()
                    Spacer(Modifier.height(12.dp))
                    Text("Cutting out the garment…")
                }
            }
            s.draft == null -> {
                Text(
                    "Lay the piece flat or hang it, front facing the camera, on a plain background. One garment per photo.",
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
                s.error?.let { Spacer(Modifier.height(12.dp)); Text(it, color = MaterialTheme.colorScheme.error) }
                Spacer(Modifier.height(16.dp))
                Button(onClick = { picker.launch(PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly)) }) { Text("Choose photo") }
                TextButton(onClick = onDone) { Text("Cancel") }
            }
            else -> {
                val d = s.draft!!
                if (d.usedFallbackCutout) Text("Used basic background removal; check the edges look right.", style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
                Text("Type", style = MaterialTheme.typography.titleSmall)
                FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    GarmentCategory.entries.forEach { cat -> FilterChip(selected = s.category == cat, onClick = { vm.setCategory(cat) }, label = { Text(cat.label) }) }
                }
                Spacer(Modifier.height(12.dp))
                Text("Drag the dots onto the matching points", style = MaterialTheme.typography.titleSmall)
                Text("They tell live try-on where shoulders, sleeves, hems and legs are.", style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
                Spacer(Modifier.height(8.dp))
                AnchorEditor(d, Anchor.required(s.category), s.anchors, vm::moveAnchor)
                Spacer(Modifier.height(16.dp))
                OutlinedTextField(value = s.name, onValueChange = vm::setName, label = { Text("Name") }, singleLine = true, modifier = Modifier.fillMaxWidth())
                Spacer(Modifier.height(16.dp))
                Text("Styles", style = MaterialTheme.typography.titleSmall)
                FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    Aesthetic.entries.forEach { a -> FilterChip(selected = a in s.aesthetics, onClick = { vm.toggleAesthetic(a) }, label = { Text(a.label) }) }
                }
                Spacer(Modifier.height(16.dp))
                Text("How dressy: ${Formality.label(s.formality)}", style = MaterialTheme.typography.titleSmall)
                Slider(value = s.formality.toFloat(), onValueChange = { vm.setFormality(it.toInt()) }, valueRange = 1f..5f, steps = 3)
                Text("Fit", style = MaterialTheme.typography.titleSmall)
                SingleChoiceSegmentedButtonRow(Modifier.fillMaxWidth()) {
                    FitPreference.entries.forEachIndexed { i, f ->
                        SegmentedButton(selected = s.fit == f, onClick = { vm.setFit(f) }, shape = SegmentedButtonDefaults.itemShape(i, FitPreference.entries.size)) { Text(f.label) }
                    }
                }
                Spacer(Modifier.height(24.dp))
                Row(horizontalArrangement = Arrangement.spacedBy(12.dp)) {
                    OutlinedButton(onClick = { vm.cancel(); onDone() }, modifier = Modifier.weight(1f)) { Text("Cancel") }
                    Button(onClick = vm::save, modifier = Modifier.weight(1f)) { Text("Save to closet") }
                }
            }
        }
    }
}

/** Garment image with draggable anchor dots (image-left = wearer's right). */
@Composable
private fun AnchorEditor(draft: GarmentDraft, keys: List<String>, anchors: Map<String, Vec2>, onMove: (String, Vec2) -> Unit) {
    val density = LocalDensity.current
    var dragging by remember { mutableStateOf<String?>(null) }
    BoxWithConstraints(
        Modifier.fillMaxWidth().aspectRatio(draft.width.toFloat() / draft.height).clip(RoundedCornerShape(12.dp))
            .background(MaterialTheme.colorScheme.surfaceVariant),
    ) {
        val viewW = with(density) { maxWidth.toPx() }
        val scale = min(viewW / draft.width, viewW / draft.width)
        AsyncImage(File(draft.imagePath), contentDescription = "Garment", contentScale = ContentScale.Fit, modifier = Modifier.fillMaxSize())
        val accent = MaterialTheme.colorScheme.primary
        Canvas(
            Modifier.fillMaxSize().pointerInput(keys, anchors) {
                detectDragGestures(
                    onDragStart = { pos ->
                        dragging = keys.minByOrNull { k -> anchors[k]?.let { (Offset(it.x * scale, it.y * scale) - pos).getDistance() } ?: Float.MAX_VALUE }
                            ?.takeIf { k -> anchors[k]?.let { (Offset(it.x * scale, it.y * scale) - pos).getDistance() < 56.dp.toPx() } == true }
                    },
                    onDragEnd = { dragging = null },
                    onDragCancel = { dragging = null },
                ) { change, drag ->
                    val k = dragging ?: return@detectDragGestures
                    change.consume()
                    val cur = anchors[k] ?: return@detectDragGestures
                    onMove(k, Vec2((cur.x + drag.x / scale).coerceIn(0f, draft.width.toFloat()), (cur.y + drag.y / scale).coerceIn(0f, draft.height.toFloat())))
                }
            },
        ) {
            keys.forEach { k ->
                val p = anchors[k] ?: return@forEach
                val c = Offset(p.x * scale, p.y * scale)
                val active = k == dragging
                drawCircle(Color.Black.copy(alpha = 0.5f), radius = (if (active) 14 else 10).dp.toPx(), center = c)
                drawCircle(accent, radius = (if (active) 11 else 7).dp.toPx(), center = c)
                drawCircle(Color.White, radius = (if (active) 11 else 7).dp.toPx(), center = c, style = Stroke(2.dp.toPx()))
            }
        }
        dragging?.let { Text(Anchor.label(it), Modifier.align(Alignment.TopCenter).padding(8.dp).background(Color.Black.copy(alpha = 0.6f), RoundedCornerShape(8.dp)).padding(horizontal = 10.dp, vertical = 4.dp), color = Color.White) }
    }
}
