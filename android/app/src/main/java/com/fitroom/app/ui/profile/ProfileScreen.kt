package com.fitroom.app.ui.profile

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.material3.Card
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Text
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
import androidx.compose.ui.text.input.KeyboardType
import androidx.compose.ui.text.input.PasswordVisualTransformation
import androidx.compose.ui.unit.dp
import androidx.lifecycle.ViewModel
import androidx.lifecycle.viewModelScope
import com.fitroom.app.AppContainer
import com.fitroom.app.data.HdBackendConfig
import com.fitroom.app.domain.style.StyleProfile
import com.fitroom.app.ui.components.Pill
import kotlinx.coroutines.flow.SharingStarted
import kotlinx.coroutines.flow.stateIn
import kotlinx.coroutines.launch

class ProfileViewModel(private val c: AppContainer) : ViewModel() {
    val profile = c.settings.profile.stateIn(viewModelScope, SharingStarted.WhileSubscribed(5000), StyleProfile.DEFAULT)
    val hd = c.settings.hdBackend.stateIn(viewModelScope, SharingStarted.WhileSubscribed(5000), HdBackendConfig("", ""))
    fun saveHd(url: String, token: String) = viewModelScope.launch { c.settings.saveHdBackend(HdBackendConfig(url, token)) }
}

@OptIn(ExperimentalLayoutApi::class)
@Composable
fun ProfileScreen(vm: ProfileViewModel, onRetakeQuiz: () -> Unit, contentPadding: PaddingValues) {
    val profile by vm.profile.collectAsState()
    val hd by vm.hd.collectAsState()
    var url by remember { mutableStateOf("") }
    var token by remember { mutableStateOf("") }
    var savedNote by remember { mutableStateOf(false) }
    LaunchedEffect(hd) { url = hd.url; token = hd.token }

    Column(Modifier.fillMaxSize().padding(contentPadding).verticalScroll(rememberScrollState()).padding(20.dp)) {
        Text("Your style", style = MaterialTheme.typography.headlineMedium)
        Spacer(Modifier.height(12.dp))
        Card(Modifier.fillMaxWidth()) {
            Column(Modifier.padding(16.dp)) {
                profile.topAesthetics(3).forEach { (a, pct) ->
                    Row(Modifier.fillMaxWidth().padding(vertical = 4.dp), verticalAlignment = Alignment.CenterVertically) {
                        Text(a.label, Modifier.weight(1f), style = MaterialTheme.typography.titleMedium)
                        Text("$pct%", color = MaterialTheme.colorScheme.primary)
                    }
                    LinearProgressIndicator(progress = { pct / 100f }, Modifier.fillMaxWidth().clip(CircleShape), drawStopIndicator = {})
                }
                Spacer(Modifier.height(12.dp))
                FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                    profile.occasions.forEach { Pill("${it.emoji} ${it.label}") }
                    Pill("${profile.fit.label} fit")
                    profile.palettes.forEach { Pill(it.label) }
                }
                Spacer(Modifier.height(12.dp))
                OutlinedButton(onClick = onRetakeQuiz) { Text("Retake style quiz") }
            }
        }

        Spacer(Modifier.height(28.dp))
        Text("HD try-on", style = MaterialTheme.typography.titleLarge)
        Text(
            "Optional. Generates a photoreal still with Google Vertex AI through your own backend (see backend/ in the project). " +
                "Your camera frame and the garment images are sent to that server only when you tap the HD button.",
            style = MaterialTheme.typography.bodyMedium, color = MaterialTheme.colorScheme.onSurfaceVariant,
        )
        Spacer(Modifier.height(12.dp))
        OutlinedTextField(url, { url = it; savedNote = false }, label = { Text("Backend URL (https://…)") }, singleLine = true,
            keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Uri), modifier = Modifier.fillMaxWidth())
        Spacer(Modifier.height(8.dp))
        OutlinedTextField(token, { token = it; savedNote = false }, label = { Text("App token") }, singleLine = true,
            visualTransformation = PasswordVisualTransformation(), modifier = Modifier.fillMaxWidth())
        Spacer(Modifier.height(8.dp))
        Row(verticalAlignment = Alignment.CenterVertically) {
            Button(onClick = { vm.saveHd(url, token); savedNote = true }) { Text("Save") }
            if (savedNote) Text(if (HdBackendConfig(url, token).isConfigured) "  Saved" else "  Saved, but the URL must start with https://",
                color = MaterialTheme.colorScheme.onSurfaceVariant)
        }

        Spacer(Modifier.height(28.dp))
        HorizontalDivider()
        Spacer(Modifier.height(16.dp))
        Text("Privacy", style = MaterialTheme.typography.titleMedium)
        Text(
            "Live try-on, your style profile, closet and ratings all run and stay on this phone. Nothing is uploaded unless you use HD try-on.",
            style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant,
        )
    }
}
