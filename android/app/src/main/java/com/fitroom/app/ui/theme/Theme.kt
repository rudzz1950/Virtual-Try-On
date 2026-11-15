package com.fitroom.app.ui.theme

import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Typography
import androidx.compose.material3.darkColorScheme
import androidx.compose.material3.lightColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.sp

val Gold = Color(0xFFF2C14E)
val ScoreGreen = Color(0xFF3FB97A)
val ScoreAmber = Color(0xFFE8A33D)
val ScoreRed = Color(0xFFE0584F)

private val Dark = darkColorScheme(
    primary = Gold, onPrimary = Color(0xFF231A00),
    secondary = Color(0xFFB9B4CC), onSecondary = Color(0xFF1E1B2E),
    background = Color(0xFF121212), onBackground = Color(0xFFEDEBF2),
    surface = Color(0xFF1A1A1D), onSurface = Color(0xFFEDEBF2),
    surfaceVariant = Color(0xFF26252B), onSurfaceVariant = Color(0xFFB8B5C2),
    outline = Color(0xFF3B3A42),
    primaryContainer = Color(0xFF4A3A0E), onPrimaryContainer = Color(0xFFF6E3A8),
    secondaryContainer = Color(0xFF3A3220), onSecondaryContainer = Color(0xFFF1E4C0),
    surfaceContainerLowest = Color(0xFF0F0F10), surfaceContainerLow = Color(0xFF1A1A1B),
    surfaceContainer = Color(0xFF1E1E1F), surfaceContainerHigh = Color(0xFF262625),
    surfaceContainerHighest = Color(0xFF2E2D2B), outlineVariant = Color(0xFF34332F),
)

private val Light = lightColorScheme(
    primary = Color(0xFF7A5A00), onPrimary = Color.White,
    secondary = Color(0xFF5C5770), onSecondary = Color.White,
    background = Color(0xFFFAF8F5), onBackground = Color(0xFF1C1B1F),
    surface = Color.White, onSurface = Color(0xFF1C1B1F),
    surfaceVariant = Color(0xFFEDE8DF), onSurfaceVariant = Color(0xFF4F4A42),
    outline = Color(0xFFD5D1DB),
    // Warm neutrals + gold tints so chips, cards, nav bar and tracks match the palette
    // instead of Material's default lavender.
    primaryContainer = Color(0xFFF6E3A8), onPrimaryContainer = Color(0xFF261A00),
    secondaryContainer = Color(0xFFF1E4C0), onSecondaryContainer = Color(0xFF2A2000),
    surfaceContainerLowest = Color.White, surfaceContainerLow = Color(0xFFF7F4EE),
    surfaceContainer = Color(0xFFF3EFE7), surfaceContainerHigh = Color(0xFFEFEAE1),
    surfaceContainerHighest = Color(0xFFEAE4D9), outlineVariant = Color(0xFFE2DCD0),
)

private val Display = FontFamily.Serif

private val AppTypography = Typography().let { t ->
    t.copy(
        displaySmall = TextStyle(fontFamily = Display, fontWeight = FontWeight.Normal, fontSize = 34.sp, lineHeight = 40.sp),
        headlineMedium = TextStyle(fontFamily = Display, fontWeight = FontWeight.Normal, fontSize = 28.sp, lineHeight = 34.sp),
        headlineSmall = TextStyle(fontFamily = Display, fontWeight = FontWeight.Normal, fontSize = 23.sp, lineHeight = 30.sp),
        titleLarge = t.titleLarge.copy(fontWeight = FontWeight.SemiBold),
    )
}

@Composable
fun FitroomTheme(dark: Boolean = isSystemInDarkTheme(), content: @Composable () -> Unit) {
    MaterialTheme(colorScheme = if (dark) Dark else Light, typography = AppTypography, content = content)
}

fun scoreColor(score: Int): Color = when {
    score >= 80 -> ScoreGreen
    score >= 60 -> ScoreAmber
    else -> ScoreRed
}
