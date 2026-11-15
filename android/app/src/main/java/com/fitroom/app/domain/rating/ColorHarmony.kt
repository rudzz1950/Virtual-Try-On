package com.fitroom.app.domain.rating

import com.fitroom.app.domain.style.Palette
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min

data class Hsl(val h: Float, val s: Float, val l: Float) {
    /** Greys, near-blacks, near-whites, beige/navy-like muted tones pair with anything. */
    val isNeutral: Boolean get() = s < 0.18f || l < 0.13f || l > 0.92f ||
        (s < 0.32f && (l < 0.3f || l > 0.75f)) ||
        (s < 0.5f && l < 0.22f)   // navy, charcoal-brown, deep olive

    companion object {
        fun of(argb: Int): Hsl {
            val r = ((argb shr 16) and 0xFF) / 255f
            val g = ((argb shr 8) and 0xFF) / 255f
            val b = (argb and 0xFF) / 255f
            val mx = max(r, max(g, b)); val mn = min(r, min(g, b))
            val l = (mx + mn) / 2
            if (mx == mn) return Hsl(0f, 0f, l)
            val d = mx - mn
            val s = if (l > 0.5f) d / (2 - mx - mn) else d / (mx + mn)
            val h = when (mx) {
                r -> ((g - b) / d + (if (g < b) 6 else 0))
                g -> (b - r) / d + 2
                else -> (r - g) / d + 4
            } * 60f
            return Hsl(h, s, l)
        }
    }
}

data class ColorVerdict(val score: Int, val note: String)

object ColorHarmony {

    fun hueDistance(a: Float, b: Float): Float = abs(a - b).let { if (it > 180) 360 - it else it }

    /** Scores a pair of garment colours (each garment's dominant colour). */
    fun pair(a: Int, b: Int): ColorVerdict {
        val x = Hsl.of(a); val y = Hsl.of(b)
        val contrast = abs(x.l - y.l)
        if (x.isNeutral && y.isNeutral) {
            return if (contrast < 0.08f) ColorVerdict(78, "All-neutral and tonal; add contrast or texture so it doesn't fall flat.")
            else ColorVerdict(92, "Neutral pairing; classic and easy to wear.")
        }
        if (x.isNeutral || y.isNeutral) return ColorVerdict(90, "A neutral grounds the colour; balanced pairing.")
        val d = hueDistance(x.h, y.h)
        val bothSaturated = x.s > 0.5f && y.s > 0.5f
        val base = when {
            d < 30 -> if (contrast < 0.1f) ColorVerdict(76, "Same colour family with little contrast; vary the shades more.")
                      else ColorVerdict(88, "Tonal outfit; same colour family in different shades.")
            d in 150f..180f -> ColorVerdict(if (bothSaturated) 74 else 84, "Complementary colours; bold contrast.")
            d in 110f..130f -> ColorVerdict(72, "Triadic colours; playful but busy.")
            bothSaturated && d in 45f..145f -> ColorVerdict(46, "These two strong colours clash; swap one for a neutral.")
            else -> ColorVerdict(66, "The colours work, but neither leads; make one of them the hero.")
        }
        return if (!x.isNeutral && !y.isNeutral && contrast < 0.06f && d >= 30)
            base.copy(score = base.score - 8, note = base.note + " Similar lightness makes it look muddy.") else base
    }

    fun matchesPalette(argb: Int, palette: Palette): Boolean {
        val c = Hsl.of(argb)
        return when (palette) {
            Palette.NEUTRALS -> c.isNeutral
            Palette.EARTHY -> !c.isNeutral && (c.h in 15f..70f || c.h in 70f..150f && c.s < 0.45f) && c.l in 0.2f..0.7f
            Palette.BRIGHTS -> c.s > 0.6f && c.l in 0.3f..0.65f
            Palette.PASTELS -> c.l > 0.72f && c.s in 0.2f..0.8f
            Palette.DARKS -> c.l < 0.25f
        }
    }
}
