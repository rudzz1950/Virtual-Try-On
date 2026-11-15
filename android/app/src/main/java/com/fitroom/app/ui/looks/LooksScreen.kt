package com.fitroom.app.ui.looks

import androidx.compose.foundation.ExperimentalFoundationApi
import androidx.compose.foundation.background
import androidx.compose.foundation.combinedClickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.lazy.grid.GridCells
import androidx.compose.foundation.lazy.grid.LazyVerticalGrid
import androidx.compose.foundation.lazy.grid.items
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Favorite
import androidx.compose.material.icons.filled.FavoriteBorder
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.FilterChip
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.unit.dp
import androidx.lifecycle.ViewModel
import androidx.lifecycle.viewModelScope
import coil.compose.AsyncImage
import com.fitroom.app.AppContainer
import com.fitroom.app.data.LookRepository.Look
import com.fitroom.app.ui.components.EmptyState
import com.fitroom.app.ui.components.FacetRow
import com.fitroom.app.ui.components.ScoreRing
import com.fitroom.app.ui.theme.scoreColor
import java.io.File
import java.text.DateFormat
import java.util.Date
import kotlinx.coroutines.flow.SharingStarted
import kotlinx.coroutines.flow.stateIn
import kotlinx.coroutines.launch

class LooksViewModel(private val c: AppContainer) : ViewModel() {
    val looks = c.looks.looks.stateIn(viewModelScope, SharingStarted.WhileSubscribed(5000), null)
    fun toggleFavorite(l: Look) = viewModelScope.launch { c.looks.setFavorite(l.id, !l.favorite) }
    fun delete(l: Look) = viewModelScope.launch { c.looks.delete(l) }
}

@OptIn(ExperimentalFoundationApi::class)
@Composable
fun LooksScreen(vm: LooksViewModel, onTryAgain: (String?, String?) -> Unit, contentPadding: PaddingValues) {
    val looks by vm.looks.collectAsState()
    var favoritesOnly by remember { mutableStateOf(false) }
    var open by remember { mutableStateOf<Look?>(null) }
    var confirmDelete by remember { mutableStateOf<Look?>(null) }

    Column(Modifier.fillMaxSize().padding(contentPadding)) {
        Row(Modifier.fillMaxWidth().padding(start = 20.dp, end = 12.dp, top = 16.dp), verticalAlignment = Alignment.CenterVertically) {
            Text("Saved looks", style = MaterialTheme.typography.headlineMedium, modifier = Modifier.weight(1f))
            FilterChip(selected = favoritesOnly, onClick = { favoritesOnly = !favoritesOnly }, label = { Text("Favourites") })
        }
        val list = looks.orEmpty().filter { !favoritesOnly || it.favorite }
        if (looks != null && list.isEmpty()) {
            EmptyState(if (favoritesOnly) "No favourites yet" else "No saved looks yet", "Save an outfit from live try-on to see it here.")
        }
        LazyVerticalGrid(
            columns = GridCells.Adaptive(160.dp),
            contentPadding = PaddingValues(16.dp),
            horizontalArrangement = Arrangement.spacedBy(12.dp),
            verticalArrangement = Arrangement.spacedBy(12.dp),
        ) {
            items(list, key = { it.id }) { look ->
                Box(Modifier.clip(RoundedCornerShape(14.dp)).combinedClickable(onClick = { open = look }, onLongClick = { confirmDelete = look })) {
                    AsyncImage(look.snapshotPath?.let(::File), contentDescription = "Saved look", contentScale = ContentScale.Crop,
                        modifier = Modifier.fillMaxWidth().aspectRatio(0.62f).background(MaterialTheme.colorScheme.surfaceVariant))
                    look.rating?.let { r ->
                        Text("${r.overall}", color = Color.White, style = MaterialTheme.typography.titleMedium,
                            modifier = Modifier.align(Alignment.BottomStart).padding(8.dp).background(scoreColor(r.overall), RoundedCornerShape(10.dp)).padding(horizontal = 10.dp, vertical = 2.dp))
                    }
                    if (look.hdImagePath != null) {
                        Text("HD", color = Color.Black, style = MaterialTheme.typography.labelMedium,
                            modifier = Modifier.align(Alignment.TopStart).padding(8.dp).background(MaterialTheme.colorScheme.primary, RoundedCornerShape(6.dp)).padding(horizontal = 6.dp))
                    }
                    IconButton(onClick = { vm.toggleFavorite(look) }, modifier = Modifier.align(Alignment.TopEnd)) {
                        Icon(if (look.favorite) Icons.Filled.Favorite else Icons.Filled.FavoriteBorder, "Favourite", tint = Color.White)
                    }
                }
            }
        }
    }

    open?.let { look ->
        AlertDialog(
            onDismissRequest = { open = null },
            title = { Text("${look.occasion.emoji} ${look.occasion.label} · ${DateFormat.getDateInstance().format(Date(look.createdAt))}") },
            text = {
                Column(Modifier.verticalScroll(rememberScrollState())) {
                    AsyncImage(look.snapshotPath?.let(::File), "Saved look", contentScale = ContentScale.Fit, modifier = Modifier.fillMaxWidth().clip(RoundedCornerShape(12.dp)))
                    look.rating?.let { r ->
                        Spacer(Modifier.height(12.dp))
                        Row(verticalAlignment = Alignment.CenterVertically) { ScoreRing(r.overall, size = 64.dp, stroke = 6.dp); Spacer(Modifier.padding(8.dp)); Text(r.verdict, style = MaterialTheme.typography.titleLarge) }
                        r.facets.forEach { FacetRow(it) }
                    }
                }
            },
            confirmButton = { TextButton(onClick = { open = null; onTryAgain(look.topId, look.bottomId) }) { Text("Try on again") } },
            dismissButton = { TextButton(onClick = { open = null }) { Text("Close") } },
        )
    }
    confirmDelete?.let { look ->
        AlertDialog(
            onDismissRequest = { confirmDelete = null },
            title = { Text("Delete this look?") },
            confirmButton = { TextButton(onClick = { vm.delete(look); confirmDelete = null }) { Text("Delete") } },
            dismissButton = { TextButton(onClick = { confirmDelete = null }) { Text("Cancel") } },
        )
    }
}

