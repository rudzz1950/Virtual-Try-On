package com.fitroom.app.ui.closet

import androidx.compose.foundation.ExperimentalFoundationApi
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
import androidx.compose.foundation.lazy.LazyRow
import androidx.compose.foundation.lazy.grid.GridCells
import androidx.compose.foundation.lazy.grid.GridItemSpan
import androidx.compose.foundation.lazy.grid.LazyVerticalGrid
import androidx.compose.foundation.lazy.grid.items
import androidx.compose.foundation.lazy.items
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Add
import androidx.compose.material.icons.filled.Favorite
import androidx.compose.material.icons.filled.FavoriteBorder
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.ExtendedFloatingActionButton
import androidx.compose.material3.FilterChip
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Tab
import androidx.compose.material3.TabRow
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
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.lifecycle.ViewModel
import androidx.lifecycle.viewModelScope
import com.fitroom.app.AppContainer
import com.fitroom.app.domain.catalog.Garment
import com.fitroom.app.domain.style.Aesthetic
import com.fitroom.app.domain.style.Formality
import com.fitroom.app.ui.components.ColorDots
import com.fitroom.app.ui.components.EmptyState
import com.fitroom.app.ui.components.GarmentThumb
import kotlinx.coroutines.flow.SharingStarted
import kotlinx.coroutines.flow.stateIn
import kotlinx.coroutines.launch

class ClosetViewModel(private val c: AppContainer) : ViewModel() {
    val garments = c.garments.garments.stateIn(viewModelScope, SharingStarted.WhileSubscribed(5000), null)
    fun toggleFavorite(g: Garment) = viewModelScope.launch { c.garments.setFavorite(g.id, !g.favorite) }
    fun delete(g: Garment) = viewModelScope.launch { c.garments.delete(g) }
    fun installStarter() = viewModelScope.launch { runCatching { c.starterCatalog.install() } }
}

@OptIn(ExperimentalFoundationApi::class)
@Composable
fun ClosetScreen(vm: ClosetViewModel, onAdd: () -> Unit, onTry: (Garment) -> Unit, contentPadding: PaddingValues) {
    val all by vm.garments.collectAsState()
    var tab by remember { mutableStateOf(0) }
    var filter by remember { mutableStateOf<Aesthetic?>(null) }
    var confirmDelete by remember { mutableStateOf<Garment?>(null) }

    Box(Modifier.fillMaxSize().padding(contentPadding)) {
        Column {
            Text("Closet", style = MaterialTheme.typography.headlineMedium, modifier = Modifier.padding(start = 20.dp, top = 16.dp))
            TabRow(selectedTabIndex = tab) {
                listOf("Tops", "Bottoms").forEachIndexed { i, t -> Tab(selected = tab == i, onClick = { tab = i }, text = { Text(t) }) }
            }
            val list = all.orEmpty().filter { it.isTop == (tab == 0) && (filter == null || filter in it.aesthetics) }
            LazyRow(contentPadding = PaddingValues(horizontal = 16.dp, vertical = 8.dp), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                item { FilterChip(selected = filter == null, onClick = { filter = null }, label = { Text("All") }) }
                items(Aesthetic.entries) { a -> FilterChip(selected = filter == a, onClick = { filter = if (filter == a) null else a }, label = { Text(a.label) }) }
            }
            if (all != null && all!!.isEmpty()) {
                EmptyState("Nothing here yet", "Add clothes by taking a photo of each piece laid flat or on a hanger, on a plain background.") {
                    TextButton(onClick = vm::installStarter) { Text("Or load the sample wardrobe") }
                }
            } else {
                LazyVerticalGrid(
                    columns = GridCells.Adaptive(150.dp),
                    contentPadding = PaddingValues(start = 16.dp, end = 16.dp, bottom = 96.dp),
                    horizontalArrangement = Arrangement.spacedBy(12.dp),
                    verticalArrangement = Arrangement.spacedBy(12.dp),
                ) {
                    if (list.isEmpty()) item(span = { GridItemSpan(maxLineSpan) }) {
                        Text("No ${if (tab == 0) "tops" else "bottoms"} match this filter.", Modifier.padding(16.dp), color = MaterialTheme.colorScheme.onSurfaceVariant)
                    }
                    items(list, key = { it.id }) { g ->
                        Column(Modifier.combinedClickable(onClick = { onTry(g) }, onLongClick = { confirmDelete = g })) {
                            Box {
                                GarmentThumb(g, Modifier.fillMaxWidth().aspectRatio(0.85f))
                                IconButton(onClick = { vm.toggleFavorite(g) }, modifier = Modifier.align(Alignment.TopEnd)) {
                                    Icon(if (g.favorite) Icons.Filled.Favorite else Icons.Filled.FavoriteBorder,
                                        contentDescription = if (g.favorite) "Remove favourite" else "Favourite",
                                        tint = if (g.favorite) MaterialTheme.colorScheme.primary else MaterialTheme.colorScheme.onSurfaceVariant)
                                }
                            }
                            Spacer(Modifier.height(6.dp))
                            Text(g.name, style = MaterialTheme.typography.titleSmall, maxLines = 1, overflow = TextOverflow.Ellipsis)
                            Row(verticalAlignment = Alignment.CenterVertically) {
                                Text(Formality.label(g.formality), style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant, modifier = Modifier.weight(1f))
                                ColorDots(g.colors)
                            }
                        }
                    }
                }
            }
        }
        ExtendedFloatingActionButton(
            onClick = onAdd,
            icon = { Icon(Icons.Filled.Add, contentDescription = null) },
            text = { Text("Add garment") },
            modifier = Modifier.align(Alignment.BottomEnd).padding(20.dp),
        )
    }

    confirmDelete?.let { g ->
        AlertDialog(
            onDismissRequest = { confirmDelete = null },
            title = { Text("Delete ${g.name}?") },
            text = { Text("It will be removed from your closet. Saved looks keep their photos.") },
            confirmButton = { TextButton(onClick = { vm.delete(g); confirmDelete = null }) { Text("Delete") } },
            dismissButton = { TextButton(onClick = { confirmDelete = null }) { Text("Cancel") } },
        )
    }
}
