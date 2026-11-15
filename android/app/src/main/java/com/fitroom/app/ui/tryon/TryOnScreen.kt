package com.fitroom.app.ui.tryon

import android.Manifest
import android.content.pm.PackageManager
import android.opengl.GLSurfaceView
import android.util.Size
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.resolutionselector.ResolutionSelector
import androidx.camera.core.resolutionselector.ResolutionStrategy
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyRow
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.filled.ArrowBack
import androidx.compose.material.icons.filled.AutoAwesome
import androidx.compose.material.icons.filled.BookmarkAdd
import androidx.compose.material.icons.filled.Cameraswitch
import androidx.compose.material.icons.filled.Star
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.DropdownMenu
import androidx.compose.material3.DropdownMenuItem
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.FilledTonalButton
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.ModalBottomSheet
import androidx.compose.material3.SnackbarHost
import androidx.compose.material3.SnackbarHostState
import androidx.compose.material3.Tab
import androidx.compose.material3.TabRow
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.unit.dp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.core.content.ContextCompat
import androidx.lifecycle.compose.LocalLifecycleOwner
import com.fitroom.app.domain.style.Occasion
import com.fitroom.app.tryon.Tracking
import com.fitroom.app.ui.components.FacetRow
import com.fitroom.app.ui.components.GarmentThumb
import com.fitroom.app.ui.components.ScoreRing
import java.util.concurrent.Executors

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun TryOnScreen(vm: TryOnViewModel, onBack: () -> Unit, onOpenSettings: () -> Unit) {
    val context = LocalContext.current
    val s by vm.state.collectAsState()
    val status by vm.engine.status.collectAsState()
    var granted by remember { mutableStateOf(ContextCompat.checkSelfPermission(context, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED) }
    val permission = rememberLauncherForActivityResult(ActivityResultContracts.RequestPermission()) { granted = it }
    LaunchedEffect(Unit) { if (!granted) permission.launch(Manifest.permission.CAMERA) }
    val snackbar = remember { SnackbarHostState() }
    LaunchedEffect(s.message) { s.message?.let { snackbar.showSnackbar(it); vm.dismissMessage() } }

    Box(Modifier.fillMaxSize().background(Color.Black)) {
        if (granted) CameraWithOverlay(vm, s.useFrontCamera)
        else Column(Modifier.align(Alignment.Center).padding(32.dp), horizontalAlignment = Alignment.CenterHorizontally) {
            Text("Live try-on needs the camera", color = Color.White, style = MaterialTheme.typography.titleLarge)
            Spacer(Modifier.height(8.dp))
            Text("Frames are processed on your phone and never uploaded.", color = Color.White.copy(alpha = 0.7f))
            Spacer(Modifier.height(16.dp))
            Button(onClick = { permission.launch(Manifest.permission.CAMERA) }) { Text("Allow camera") }
        }

        // Top bar
        Row(Modifier.fillMaxWidth().statusBarsPadding().padding(8.dp), verticalAlignment = Alignment.CenterVertically) {
            IconButton(onClick = onBack) { Icon(Icons.AutoMirrored.Filled.ArrowBack, "Back", tint = Color.White) }
            OccasionPicker(s.occasion, vm::setOccasion)
            Spacer(Modifier.weight(1f))
            IconButton(onClick = vm::flipCamera) { Icon(Icons.Filled.Cameraswitch, "Switch camera", tint = Color.White) }
        }

        // Tracking hint
        val hint = when {
            !granted -> null
            status.error != null -> status.error
            status.loading -> "Preparing garment…"
            status.tracking == Tracking.STARTING -> "Starting camera…"
            status.tracking == Tracking.NO_PERSON -> "Step into view, facing the camera"
            status.tracking == Tracking.STEP_BACK -> if (s.bottom != null) "Step back so your hips and legs are in view" else "Step back so your shoulders are in view"
            s.top == null && s.bottom == null -> "Pick something to try on below"
            else -> null
        }
        hint?.let {
            Text(it, color = Color.White, modifier = Modifier.align(Alignment.TopCenter).statusBarsPadding().padding(top = 64.dp)
                .background(Color.Black.copy(alpha = 0.55f), RoundedCornerShape(20.dp)).padding(horizontal = 16.dp, vertical = 8.dp))
        }

        // Bottom panel
        Column(Modifier.align(Alignment.BottomCenter).fillMaxWidth().background(Color.Black.copy(alpha = 0.55f)).navigationBarsPadding()) {
            var tab by remember { mutableStateOf(0) }
            TabRow(selectedTabIndex = tab, containerColor = Color.Transparent, contentColor = Color.White) {
                Tab(selected = tab == 0, onClick = { tab = 0 }, text = { Text("Tops") })
                Tab(selected = tab == 1, onClick = { tab = 1 }, text = { Text("Bottoms") })
            }
            val list = s.closet.filter { it.isTop == (tab == 0) }
            if (list.isEmpty()) {
                Text("No ${if (tab == 0) "tops" else "bottoms"} in your closet yet.", color = Color.White.copy(alpha = 0.8f), modifier = Modifier.padding(16.dp))
            } else {
                LazyRow(contentPadding = PaddingValues(12.dp), horizontalArrangement = Arrangement.spacedBy(10.dp)) {
                    items(list, key = { it.id }) { g ->
                        val selected = g.id == s.top?.id || g.id == s.bottom?.id
                        GarmentThumb(g, Modifier.size(76.dp).clickable { vm.select(g) }, selected = selected)
                    }
                }
            }
            Row(Modifier.fillMaxWidth().padding(horizontal = 12.dp, vertical = 8.dp), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                Button(onClick = vm::rate, modifier = Modifier.weight(1f)) {
                    Icon(Icons.Filled.Star, null, Modifier.size(18.dp)); Spacer(Modifier.width(6.dp)); Text("Rate my look")
                }
                FilledTonalButton(onClick = vm::saveLook) { Icon(Icons.Filled.BookmarkAdd, "Save look") }
                FilledTonalButton(onClick = { if (s.hdConfigured) vm.hdTryOn() else onOpenSettings() }, enabled = !s.hdBusy) {
                    if (s.hdBusy) CircularProgressIndicator(Modifier.size(18.dp), strokeWidth = 2.dp) else Icon(Icons.Filled.AutoAwesome, "HD photo")
                }
            }
        }
        SnackbarHost(snackbar, Modifier.align(Alignment.Center))
    }

    s.rating?.let { rating ->
        ModalBottomSheet(onDismissRequest = vm::dismissRating) {
            Column(Modifier.fillMaxWidth().verticalScroll(rememberScrollState()).padding(horizontal = 24.dp).padding(bottom = 32.dp)) {
                Row(verticalAlignment = Alignment.CenterVertically) {
                    ScoreRing(rating.overall)
                    Spacer(Modifier.width(20.dp))
                    Column {
                        Text(rating.verdict, style = MaterialTheme.typography.headlineSmall)
                        Text("for ${s.occasion.label.lowercase()}", color = MaterialTheme.colorScheme.onSurfaceVariant)
                    }
                }
                Spacer(Modifier.height(16.dp))
                rating.facets.forEach { FacetRow(it) }
                if (rating.tips.isNotEmpty()) {
                    Spacer(Modifier.height(12.dp))
                    Text("Try this", style = MaterialTheme.typography.titleMedium)
                    rating.tips.forEach { Text("• $it", style = MaterialTheme.typography.bodyMedium, modifier = Modifier.padding(vertical = 3.dp)) }
                }
                if (s.suggestions.isNotEmpty()) {
                    Spacer(Modifier.height(16.dp))
                    Text("Scores higher with", style = MaterialTheme.typography.titleMedium)
                    LazyRow(horizontalArrangement = Arrangement.spacedBy(10.dp), contentPadding = PaddingValues(vertical = 8.dp)) {
                        items(s.suggestions, key = { it.garment.id }) { sug ->
                            Column(Modifier.width(96.dp).clickable { vm.dismissRating(); vm.select(sug.garment) }) {
                                GarmentThumb(sug.garment, Modifier.size(96.dp))
                                Text(sug.garment.name, style = MaterialTheme.typography.bodySmall, maxLines = 1)
                                Text("${sug.score}", style = MaterialTheme.typography.labelLarge, color = MaterialTheme.colorScheme.primary)
                            }
                        }
                    }
                }
                Spacer(Modifier.height(8.dp))
                Text("Scores judge styling and proportions from the camera, not garment size.", style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
                Spacer(Modifier.height(12.dp))
                Button(onClick = { vm.saveLook(); vm.dismissRating() }, modifier = Modifier.fillMaxWidth()) { Text("Save this look") }
            }
        }
    }

    s.hdResult?.let { img ->
        AlertDialog(
            onDismissRequest = vm::dismissHd,
            title = { Text("HD try-on") },
            text = { Image(img.asImageBitmap(), "HD try-on result", contentScale = ContentScale.Fit, modifier = Modifier.fillMaxWidth().clip(RoundedCornerShape(12.dp))) },
            confirmButton = { TextButton(onClick = vm::saveHd) { Text("Save") } },
            dismissButton = { TextButton(onClick = vm::dismissHd) { Text("Close") } },
        )
    }
}

@Composable
private fun OccasionPicker(current: Occasion, onPick: (Occasion) -> Unit) {
    var open by remember { mutableStateOf(false) }
    Box {
        TextButton(onClick = { open = true }) { Text("${current.emoji} ${current.label} ▾", color = Color.White) }
        DropdownMenu(expanded = open, onDismissRequest = { open = false }) {
            Occasion.entries.forEach { o -> DropdownMenuItem(text = { Text("${o.emoji} ${o.label}") }, onClick = { onPick(o); open = false }) }
        }
    }
}

/** Binds CameraX analysis frames into the engine and shows its GL output. */
@Composable
private fun CameraWithOverlay(vm: TryOnViewModel, front: Boolean) {
    val context = LocalContext.current
    val lifecycleOwner = LocalLifecycleOwner.current
    val executor = remember { Executors.newSingleThreadExecutor() }

    AndroidView(
        factory = { ctx ->
            GLSurfaceView(ctx).apply {
                setEGLContextClientVersion(3)
                setEGLConfigChooser(8, 8, 8, 8, 0, 0)
                preserveEGLContextOnPause = true
                setRenderer(vm.engine.renderer)
                renderMode = GLSurfaceView.RENDERMODE_WHEN_DIRTY
                vm.engine.surface = this
            }
        },
        modifier = Modifier.fillMaxSize(),
    )

    DisposableEffect(front, lifecycleOwner) {
        val providerFuture = ProcessCameraProvider.getInstance(context)
        var provider: ProcessCameraProvider? = null
        providerFuture.addListener({
            provider = providerFuture.get()
            val analysis = ImageAnalysis.Builder()
                .setResolutionSelector(ResolutionSelector.Builder().setResolutionStrategy(
                    ResolutionStrategy(Size(640, 480), ResolutionStrategy.FALLBACK_RULE_CLOSEST_HIGHER_THEN_LOWER)).build())
                .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
                .build()
                .also { it.setAnalyzer(executor) { image -> vm.engine.analyze(image, mirrored = front) } }
            val selector = if (front) CameraSelector.DEFAULT_FRONT_CAMERA else CameraSelector.DEFAULT_BACK_CAMERA
            runCatching {
                provider?.unbindAll()
                provider?.bindToLifecycle(lifecycleOwner, selector, analysis)
            }
        }, ContextCompat.getMainExecutor(context))
        onDispose { provider?.unbindAll() }
    }
    DisposableEffect(Unit) { onDispose { executor.shutdown(); vm.engine.surface = null } }
}
