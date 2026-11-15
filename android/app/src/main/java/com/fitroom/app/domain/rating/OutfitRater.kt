package com.fitroom.app.domain.rating

import com.fitroom.app.domain.catalog.Garment
import com.fitroom.app.domain.style.Aesthetic
import com.fitroom.app.domain.style.FitPreference
import com.fitroom.app.domain.style.Formality
import com.fitroom.app.domain.style.Occasion
import com.fitroom.app.domain.style.StyleProfile
import kotlin.math.abs
import kotlin.math.roundToInt
import kotlin.math.sqrt
import kotlinx.serialization.Serializable

/**
 * What the live try-on measured about how the outfit sits on this person.
 * Values are in torso lengths / ratios so they don't depend on camera distance.
 */
@Serializable
data class FitObservation(
    val trackingQuality: Float,          // 0..1, shoulders + hips confidently visible
    val topHemBelowHips: Float? = null,  // + means below the hip line
    val sleeveReach: Float? = null,      // short sleeves: fraction of the upper arm covered
    val legHemToAnkle: Float? = null,    // trousers: + means past the ankle
)

enum class Facet(val label: String, val weight: Double) {
    OCCASION("Occasion", 0.25), COLOR("Colour", 0.25), STYLE("Your style", 0.20),
    COHESION("Pieces together", 0.15), PROPORTION("Proportions", 0.15)
}

@Serializable
data class FacetScore(val facet: Facet, val score: Int, val note: String)

@Serializable
data class OutfitRating(val overall: Int, val verdict: String, val facets: List<FacetScore>, val tips: List<String>) {
    val strengths: List<FacetScore> get() = facets.filter { it.score >= 80 }.sortedByDescending { it.score }
}

/**
 * Explainable, on-device outfit rating. Each facet gives a score and the reason
 * behind it; the overall score is the weighted mean of the facets that apply.
 * It judges styling and proportions, not garment size.
 */
object OutfitRater {

    fun rate(top: Garment?, bottom: Garment?, occasion: Occasion, profile: StyleProfile, fit: FitObservation? = null): OutfitRating {
        val pieces = listOfNotNull(top, bottom)
        require(pieces.isNotEmpty()) { "choose at least one garment" }
        val facets = mutableListOf(
            occasionFacet(pieces, top, bottom, occasion),
            colorFacet(top, bottom, profile),
            styleFacet(pieces, profile),
        )
        if (top != null && bottom != null) facets += cohesionFacet(top, bottom)
        proportionFacet(top, bottom, fit)?.let { facets += it }

        val totalWeight = facets.sumOf { it.facet.weight }
        val overall = (facets.sumOf { it.score * it.facet.weight } / totalWeight).roundToInt().coerceIn(0, 100)
        val tips = facets.filter { it.score < 75 }.sortedBy { it.score }.map { it.note }.take(3).toMutableList()
        if (fit == null || fit.trackingQuality < 0.5f) tips += "Step back so your shoulders and hips are in frame for a proportion check."
        return OutfitRating(overall, verdict(overall), facets, tips)
    }

    fun verdict(score: Int) = when {
        score >= 85 -> "Great look"
        score >= 70 -> "Looks good"
        score >= 55 -> "Could be better"
        else -> "Rethink this one"
    }

    /** Ranks candidates for the missing/other half of an outfit, best first. */
    fun bestPartners(anchor: Garment, candidates: List<Garment>, occasion: Occasion, profile: StyleProfile, limit: Int = 3): List<Pair<Garment, Int>> =
        candidates.filter { it.isTop != anchor.isTop }
            .map { c ->
                val (t, b) = if (anchor.isTop) anchor to c else c to anchor
                c to rate(t, b, occasion, profile).overall
            }
            .sortedByDescending { it.second }
            .take(limit)

    // ---- facets -------------------------------------------------------------

    private fun outfitFormality(pieces: List<Garment>, top: Garment?, bottom: Garment?): Double =
        if (top != null && bottom != null) top.formality * 0.55 + bottom.formality * 0.45 else pieces.first().formality.toDouble()

    private fun occasionFacet(pieces: List<Garment>, top: Garment?, bottom: Garment?, occasion: Occasion): FacetScore {
        val f = outfitFormality(pieces, top, bottom)
        val gap = when {
            f < occasion.minFormality -> occasion.minFormality - f
            f > occasion.maxFormality -> f - occasion.maxFormality
            else -> 0.0
        }
        val score = (100 - gap * 38).roundToInt().coerceIn(15, 100)
        val note = when {
            gap == 0.0 -> "Right level of dressy for ${occasion.label.lowercase()} (${Formality.label(f.roundToInt())})."
            f < occasion.minFormality -> {
                val casual = pieces.minBy { it.formality }
                "Too casual for ${occasion.label.lowercase()}; swap the ${casual.name} for something closer to ${Formality.label(occasion.minFormality).lowercase()}."
            }
            else -> {
                val dressy = pieces.maxBy { it.formality }
                "Dressier than ${occasion.label.lowercase()} needs; a more relaxed piece than the ${dressy.name} would fit better."
            }
        }
        return FacetScore(Facet.OCCASION, score, note)
    }

    private fun colorFacet(top: Garment?, bottom: Garment?, profile: StyleProfile): FacetScore {
        val colors = listOfNotNull(top?.colors?.firstOrNull(), bottom?.colors?.firstOrNull())
        val paletteHits = colors.count { c -> profile.palettes.any { ColorHarmony.matchesPalette(c, it) } }
        val paletteBonus = if (colors.isEmpty()) 0 else (8.0 * paletteHits / colors.size).roundToInt()
        if (colors.size < 2) {
            val note = if (paletteBonus > 0) "In your colour palette." else "Outside your usual colours; a nice change if you're feeling it."
            return FacetScore(Facet.COLOR, (78 + paletteBonus).coerceAtMost(100), note)
        }
        val v = ColorHarmony.pair(colors[0], colors[1])
        return FacetScore(Facet.COLOR, (v.score + paletteBonus).coerceAtMost(100), v.note)
    }

    private fun styleFacet(pieces: List<Garment>, profile: StyleProfile): FacetScore {
        val vec = DoubleArray(Aesthetic.entries.size)
        pieces.forEach { g -> g.aesthetics.forEach { vec[it.ordinal] += 1.0 } }
        val prof = DoubleArray(Aesthetic.entries.size) { profile.normalized[Aesthetic.entries[it]] ?: 0.0 }
        val dot = vec.indices.sumOf { vec[it] * prof[it] }
        val norm = sqrt(vec.sumOf { it * it }) * sqrt(prof.sumOf { it * it })
        val cos = if (norm == 0.0) 0.0 else dot / norm
        val score = (40 + 60 * cos).roundToInt().coerceIn(0, 100)
        val mine = profile.topAesthetics(1).firstOrNull()?.first
        val outfitTags = pieces.flatMap { it.aesthetics }.groupingBy { it }.eachCount().maxByOrNull { it.value }?.key
        val note = when {
            pieces.all { it.aesthetics.isEmpty() } -> "Tag these pieces with styles to get a style-match score."
            score >= 80 -> "Very you: matches your ${mine?.label ?: "usual"} side."
            score >= 60 -> "Close to your style, with a twist${outfitTags?.let { " of ${it.label.lowercase()}" } ?: ""}."
            else -> "A step away from your usual ${mine?.label?.lowercase() ?: "style"}; great for experimenting."
        }
        return FacetScore(Facet.STYLE, score, note)
    }

    private fun cohesionFacet(top: Garment, bottom: Garment): FacetScore {
        val gap = abs(top.formality - bottom.formality)
        val formalityScore = when (gap) { 0 -> 100; 1 -> 82; 2 -> 52; else -> 25 }
        val inter = top.aesthetics.intersect(bottom.aesthetics).size
        val union = top.aesthetics.union(bottom.aesthetics).size
        val jaccard = if (union == 0) 0.5 else inter.toDouble() / union
        var score = (0.6 * formalityScore + 0.4 * (50 + 50 * jaccard)).roundToInt()
        val volume = top.fit == FitPreference.RELAXED && bottom.fit == FitPreference.RELAXED
        if (volume) score -= 8
        val note = when {
            gap >= 2 -> "The top and bottom sit at different dress levels (${Formality.label(top.formality)} vs ${Formality.label(bottom.formality)}); bring them closer."
            volume -> "Loose top with loose bottoms swallows your shape; make one piece more fitted."
            jaccard == 0.0 && union > 0 -> "Pieces come from different style worlds; it can work, but it reads as mixed."
            else -> "The pieces belong together."
        }
        return FacetScore(Facet.COHESION, score.coerceIn(0, 100), note)
    }

    private fun proportionFacet(top: Garment?, bottom: Garment?, fit: FitObservation?): FacetScore? {
        if (fit == null || fit.trackingQuality < 0.5f) return null
        var score = 92
        val notes = mutableListOf<String>()
        fit.topHemBelowHips?.let { hem ->
            when {
                top == null -> Unit
                // A regular tee lands ~0.15–0.4 torso lengths below the hip joints.
                hem > 0.55f -> { score -= 22; notes += "The ${top.name} runs long on you; tuck it in or try a shorter cut." }
                hem < -0.05f -> { score -= 14; notes += "The ${top.name} sits cropped on you; pair it with high-rise bottoms." }
            }
        }
        fit.sleeveReach?.let { reach ->
            if (top != null && !top.category.longSleeves && reach > 1.0f) { score -= 12; notes += "Sleeves fall past your elbows; a shorter sleeve looks sharper." }
        }
        fit.legHemToAnkle?.let { d ->
            if (bottom != null && d > 0.08f) { score -= 10; notes += "Trouser hems pool at the ankle; consider hemming or a cropped length." }
        }
        if (top?.fit == FitPreference.SLIM && bottom?.fit == FitPreference.SLIM) notes += "Streamlined fitted silhouette."
        val note = notes.firstOrNull() ?: "Lengths sit well on your frame."
        return FacetScore(Facet.PROPORTION, score.coerceIn(0, 100), note)
    }
}
