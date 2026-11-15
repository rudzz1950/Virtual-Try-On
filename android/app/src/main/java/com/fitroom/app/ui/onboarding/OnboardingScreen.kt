package com.fitroom.app.ui.onboarding

import androidx.compose.animation.AnimatedContent
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.safeDrawingPadding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.material3.FilterChip
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.unit.dp
import androidx.lifecycle.ViewModel
import androidx.lifecycle.viewModelScope
import com.fitroom.app.data.SettingsRepository
import com.fitroom.app.domain.style.StyleProfile
import com.fitroom.app.domain.style.StyleQuiz
import com.fitroom.app.ui.components.Pill
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch

class QuizViewModel(private val settings: SettingsRepository) : ViewModel() {
    data class State(val step: Int = -1, val answers: Map<String, Set<String>> = emptyMap(), val result: StyleProfile? = null)

    private val _state = MutableStateFlow(State())
    val state = _state.asStateFlow()

    fun start() = _state.update { it.copy(step = 0) }

    fun toggle(questionId: String, optionId: String) = _state.update { s ->
        val q = StyleQuiz.questions.first { it.id == questionId }
        val current = s.answers[questionId].orEmpty()
        val next = when {
            !q.multiSelect -> setOf(optionId)
            optionId in current -> current - optionId
            current.size >= q.maxSelections -> current
            else -> current + optionId
        }
        s.copy(answers = s.answers + (questionId to next))
    }

    fun next() = _state.update { s ->
        if (s.step + 1 >= StyleQuiz.questions.size) s.copy(step = StyleQuiz.questions.size, result = StyleQuiz.score(s.answers))
        else s.copy(step = s.step + 1)
    }

    fun back() = _state.update { it.copy(step = (it.step - 1).coerceAtLeast(-1)) }

    fun finish(onDone: () -> Unit) {
        val profile = _state.value.result ?: return
        viewModelScope.launch { settings.saveProfile(profile); onDone() }
    }
}

@OptIn(ExperimentalLayoutApi::class)
@Composable
fun OnboardingScreen(vm: QuizViewModel, onDone: () -> Unit) {
    val s by vm.state.collectAsState()
    val questions = StyleQuiz.questions
    Box(Modifier.fillMaxSize().safeDrawingPadding().padding(24.dp)) {
        AnimatedContent(targetState = s.step, label = "quiz") { step ->
            when {
                step < 0 -> Welcome(onStart = vm::start)
                step < questions.size -> {
                    val q = questions[step]
                    val chosen = s.answers[q.id].orEmpty()
                    Column(Modifier.fillMaxSize()) {
                        LinearProgressIndicator(
                            progress = { (step + 1f) / questions.size },
                            modifier = Modifier.fillMaxWidth().clip(CircleShape),
                            drawStopIndicator = {},
                        )
                        Spacer(Modifier.height(32.dp))
                        Text("${step + 1} of ${questions.size}", style = MaterialTheme.typography.labelLarge, color = MaterialTheme.colorScheme.primary)
                        Spacer(Modifier.height(8.dp))
                        Text(q.prompt, style = MaterialTheme.typography.headlineMedium)
                        if (q.hint.isNotEmpty()) Text(q.hint, style = MaterialTheme.typography.bodyMedium, color = MaterialTheme.colorScheme.onSurfaceVariant)
                        Spacer(Modifier.height(24.dp))
                        FlowRow(
                            Modifier.weight(1f).verticalScroll(rememberScrollState()),
                            horizontalArrangement = Arrangement.spacedBy(10.dp),
                            verticalArrangement = Arrangement.spacedBy(10.dp),
                        ) {
                            q.options.forEach { opt ->
                                FilterChip(
                                    selected = opt.id in chosen,
                                    onClick = { vm.toggle(q.id, opt.id) },
                                    label = { Text(opt.label, modifier = Modifier.padding(vertical = 10.dp)) },
                                )
                            }
                        }
                        Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween, verticalAlignment = Alignment.CenterVertically) {
                            TextButton(onClick = vm::back) { Text("Back") }
                            Button(onClick = vm::next, enabled = chosen.isNotEmpty()) {
                                Text(if (step == questions.lastIndex) "See my style" else "Next")
                            }
                        }
                    }
                }
                else -> Result(s.result ?: StyleProfile.DEFAULT, onRetake = { vm.start() }, onDone = { vm.finish(onDone) })
            }
        }
    }
}

@Composable
private fun Welcome(onStart: () -> Unit) {
    Column(Modifier.fillMaxSize(), verticalArrangement = Arrangement.Center) {
        Text("Fitroom", style = MaterialTheme.typography.displaySmall, color = MaterialTheme.colorScheme.primary)
        Spacer(Modifier.height(12.dp))
        Text("Find your style. Try clothes on live. Get an honest score.", style = MaterialTheme.typography.headlineSmall)
        Spacer(Modifier.height(16.dp))
        Text(
            "Answer 7 quick questions so outfit ideas and ratings match your taste. Everything stays on your phone.",
            style = MaterialTheme.typography.bodyLarge, color = MaterialTheme.colorScheme.onSurfaceVariant,
        )
        Spacer(Modifier.height(32.dp))
        Button(onClick = onStart, modifier = Modifier.fillMaxWidth().height(52.dp)) { Text("Discover my style") }
    }
}

@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun Result(profile: StyleProfile, onRetake: () -> Unit, onDone: () -> Unit) {
    Column(Modifier.fillMaxSize().verticalScroll(rememberScrollState())) {
        Spacer(Modifier.height(24.dp))
        Text("Your style", style = MaterialTheme.typography.labelLarge, color = MaterialTheme.colorScheme.primary)
        val top = profile.topAesthetics(3)
        Text(top.firstOrNull()?.first?.label ?: "Relaxed casual", style = MaterialTheme.typography.displaySmall)
        Spacer(Modifier.height(8.dp))
        Text(top.firstOrNull()?.first?.blurb.orEmpty(), style = MaterialTheme.typography.bodyLarge, color = MaterialTheme.colorScheme.onSurfaceVariant)
        Spacer(Modifier.height(24.dp))
        top.forEach { (a, pct) ->
            Row(Modifier.fillMaxWidth().padding(vertical = 6.dp), verticalAlignment = Alignment.CenterVertically) {
                Text(a.label, Modifier.weight(1f), style = MaterialTheme.typography.titleMedium)
                Text("$pct%", style = MaterialTheme.typography.titleMedium, color = MaterialTheme.colorScheme.primary)
            }
            LinearProgressIndicator(progress = { pct / 100f }, modifier = Modifier.fillMaxWidth().clip(CircleShape), drawStopIndicator = {})
        }
        Spacer(Modifier.height(24.dp))
        Text("You dress for", style = MaterialTheme.typography.titleMedium)
        Spacer(Modifier.height(8.dp))
        FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
            profile.occasions.forEach { Pill("${it.emoji} ${it.label}") }
            Pill("${profile.fit.label} fit")
            profile.palettes.forEach { Pill(it.label) }
        }
        Spacer(Modifier.height(32.dp))
        Button(onClick = onDone, modifier = Modifier.fillMaxWidth().height(52.dp)) { Text("Start styling") }
        TextButton(onClick = onRetake, modifier = Modifier.fillMaxWidth()) { Text("Retake quiz") }
    }
}
