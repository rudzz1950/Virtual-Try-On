package com.fitroom.app.ui.home

import androidx.compose.foundation.clickable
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
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.LazyRow
import androidx.compose.foundation.lazy.items
import androidx.compose.material3.Button
import androidx.compose.material3.Card
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.FilterChip
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.lifecycle.ViewModel
import androidx.lifecycle.viewModelScope
import com.fitroom.app.AppContainer
import com.fitroom.app.domain.rating.OutfitIdea
import com.fitroom.app.domain.rating.OutfitIdeas
import com.fitroom.app.domain.style.Occasion
import com.fitroom.app.domain.style.StyleProfile
import com.fitroom.app.ui.components.EmptyState
import com.fitroom.app.ui.components.GarmentThumb
import com.fitroom.app.ui.components.Pill
import com.fitroom.app.ui.theme.scoreColor
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.ExperimentalCoroutinesApi
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.SharingStarted
import kotlinx.coroutines.flow.combine
import kotlinx.coroutines.flow.flowOn
import kotlinx.coroutines.flow.stateIn
import kotlinx.coroutines.launch

class HomeViewModel(private val c: AppContainer) : ViewModel() {
    data class State(
        val loading: Boolean = true,
        val profile: StyleProfile = StyleProfile.DEFAULT,
        val occasion: Occasion = Occasion.EVERYDAY,
        val ideas: List<OutfitIdea> = emptyList(),
        val closetSize: Int = 0,
        val installing: Boolean = false,
    )

    private val occasion = MutableStateFlow<Occasion?>(null)
    private val installing = MutableStateFlow(false)

    @OptIn(ExperimentalCoroutinesApi::class)
    val state = combine(c.garments.garments, c.settings.profile, occasion, installing) { closet, profile, occ, inst ->
        val chosen = occ ?: profile.occasions.firstOrNull() ?: Occasion.EVERYDAY
        State(false, profile, chosen, OutfitIdeas.generate(closet, chosen, profile), closet.size, inst)
    }.flowOn(Dispatchers.Default).stateIn(viewModelScope, SharingStarted.WhileSubscribed(5000), State())

    fun selectOccasion(o: Occasion) { occasion.value = o }

    fun installStarter() = viewModelScope.launch {
        installing.value = true
        runCatching { c.starterCatalog.install() }
        installing.value = false
    }
}

@Composable
fun HomeScreen(vm: HomeViewModel, onTryOutfit: (String?, String?) -> Unit, onAddGarment: () -> Unit, contentPadding: PaddingValues) {
    val s by vm.state.collectAsState()
    LazyColumn(Modifier.fillMaxSize(), contentPadding = contentPadding) {
        item {
            Column(Modifier.padding(horizontal = 20.dp, vertical = 16.dp)) {
                Text("Today's looks", style = MaterialTheme.typography.headlineMedium)
                val blend = s.profile.topAesthetics(2).joinToString(" · ") { it.first.label }
                Text("Picked for your $blend style", style = MaterialTheme.typography.bodyMedium, color = MaterialTheme.colorScheme.onSurfaceVariant)
            }
        }
        item {
            LazyRow(contentPadding = PaddingValues(horizontal = 20.dp), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                items(Occasion.entries) { o ->
                    FilterChip(selected = o == s.occasion, onClick = { vm.selectOccasion(o) }, label = { Text("${o.emoji} ${o.label}") })
                }
            }
            Spacer(Modifier.height(12.dp))
        }
        when {
            s.loading -> item { Box(Modifier.fillMaxWidth().padding(48.dp), contentAlignment = Alignment.Center) { CircularProgressIndicator() } }
            s.closetSize == 0 -> item {
                EmptyState("Your closet is empty", "Photograph your clothes to get outfit ideas, or load the sample wardrobe to explore first.") {
                    Column(horizontalAlignment = Alignment.CenterHorizontally) {
                        Button(onClick = onAddGarment) { Text("Add a garment") }
                        Spacer(Modifier.height(8.dp))
                        OutlinedButton(onClick = vm::installStarter, enabled = !s.installing) {
                            Text(if (s.installing) "Loading…" else "Load sample wardrobe")
                        }
                    }
                }
            }
            s.ideas.isEmpty() -> item { EmptyState("Add a few more pieces", "Outfit ideas need at least one top or bottom.") }
            else -> items(s.ideas, key = { "${it.top?.id}-${it.bottom?.id}" }) { idea ->
                IdeaCard(idea, onClick = { onTryOutfit(idea.top?.id, idea.bottom?.id) })
            }
        }
    }
}

@Composable
private fun IdeaCard(idea: OutfitIdea, onClick: () -> Unit) {
    Card(Modifier.fillMaxWidth().padding(horizontal = 20.dp, vertical = 8.dp).clickable(onClick = onClick)) {
        Row(Modifier.padding(12.dp), verticalAlignment = Alignment.CenterVertically) {
            Column(Modifier.width(96.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) {
                idea.top?.let { GarmentThumb(it, Modifier.fillMaxWidth().aspectRatio(1f)) }
                idea.bottom?.let { GarmentThumb(it, Modifier.fillMaxWidth().aspectRatio(1f)) }
            }
            Spacer(Modifier.width(14.dp))
            Column(Modifier.weight(1f)) {
                Text(listOfNotNull(idea.top?.name, idea.bottom?.name).joinToString(" + "), style = MaterialTheme.typography.titleMedium, maxLines = 2, overflow = TextOverflow.Ellipsis)
                Spacer(Modifier.height(6.dp))
                Row(verticalAlignment = Alignment.CenterVertically) {
                    Text("${idea.rating.overall}", style = MaterialTheme.typography.headlineSmall, color = scoreColor(idea.rating.overall))
                    Spacer(Modifier.width(8.dp))
                    Pill(idea.rating.verdict)
                }
                Spacer(Modifier.height(6.dp))
                val why = idea.rating.strengths.firstOrNull()?.note ?: idea.rating.facets.first().note
                Text(why, style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant, maxLines = 3, overflow = TextOverflow.Ellipsis)
                Spacer(Modifier.height(8.dp))
                Text("Try it on →", style = MaterialTheme.typography.labelLarge, color = MaterialTheme.colorScheme.primary)
            }
        }
    }
}
