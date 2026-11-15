package com.fitroom.app.domain.style

import kotlinx.serialization.Serializable

/**
 * The onboarding quiz. Each option nudges the aesthetic weights and may set
 * colour, fit or occasion preferences. The result is a blend (top 3 archetypes
 * with percentages), the way Stitch Fix and similar services present style,
 * rather than a single label.
 */
data class QuizOption(
    val id: String,
    val label: String,
    val detail: String = "",
    val weights: Map<Aesthetic, Double> = emptyMap(),
    val occasion: Occasion? = null,
    val fit: FitPreference? = null,
    val palette: Palette? = null,
)

data class QuizQuestion(
    val id: String,
    val prompt: String,
    val hint: String,
    val options: List<QuizOption>,
    val multiSelect: Boolean = false,
    val maxSelections: Int = 3,
)

enum class Palette(val label: String) { NEUTRALS("Neutrals"), EARTHY("Earth tones"), BRIGHTS("Brights"), PASTELS("Pastels"), DARKS("Dark & moody") }

@Serializable
data class StyleProfile(
    val weights: Map<Aesthetic, Double>,
    val occasions: Set<Occasion>,
    val fit: FitPreference,
    val palettes: Set<Palette>,
) {
    /** Normalised so weights sum to 1. */
    val normalized: Map<Aesthetic, Double> by lazy {
        val total = weights.values.sum().takeIf { it > 0 } ?: 1.0
        Aesthetic.entries.associateWith { (weights[it] ?: 0.0) / total }
    }

    /** Top archetypes with their share, for "You're 45% Minimalist, 30% Classic…". */
    fun topAesthetics(n: Int = 3): List<Pair<Aesthetic, Int>> =
        normalized.entries.sortedByDescending { it.value }.take(n)
            .filter { it.value > 0.0 }
            .map { it.key to (it.value * 100).toInt() }

    companion object {
        val DEFAULT = StyleProfile(mapOf(Aesthetic.CASUAL to 1.0), setOf(Occasion.EVERYDAY), FitPreference.REGULAR, setOf(Palette.NEUTRALS))
    }
}

object StyleQuiz {
    private fun w(vararg pairs: Pair<Aesthetic, Double>) = pairs.toMap()

    val questions: List<QuizQuestion> = listOf(
        QuizQuestion(
            "words", "Which words sound like you?", "Pick up to three.", multiSelect = true,
            options = listOf(
                QuizOption("polished", "Polished", weights = w(Aesthetic.CLASSIC to 2.0, Aesthetic.PREPPY to 1.0)),
                QuizOption("effortless", "Effortless", weights = w(Aesthetic.CASUAL to 2.0, Aesthetic.MINIMALIST to 1.0)),
                QuizOption("bold", "Bold", weights = w(Aesthetic.GLAM to 1.5, Aesthetic.EDGY to 1.5)),
                QuizOption("cool", "Cool", weights = w(Aesthetic.STREETWEAR to 2.0, Aesthetic.EDGY to 1.0)),
                QuizOption("free", "Free-spirited", weights = w(Aesthetic.BOHEMIAN to 2.0)),
                QuizOption("soft", "Soft", weights = w(Aesthetic.ROMANTIC to 2.0)),
                QuizOption("clean", "Clean", weights = w(Aesthetic.MINIMALIST to 2.0)),
                QuizOption("active", "Active", weights = w(Aesthetic.SPORTY to 2.0)),
            ),
        ),
        QuizQuestion(
            "weekend", "Your ideal weekend outfit?", "Go with your gut.",
            options = listOf(
                QuizOption("hoodie", "Hoodie, joggers, sneakers", weights = w(Aesthetic.SPORTY to 1.5, Aesthetic.STREETWEAR to 1.5)),
                QuizOption("tee-jeans", "Plain tee and good jeans", weights = w(Aesthetic.CASUAL to 2.0, Aesthetic.MINIMALIST to 1.0)),
                QuizOption("oxford", "Oxford shirt and chinos", weights = w(Aesthetic.PREPPY to 2.0, Aesthetic.CLASSIC to 1.0)),
                QuizOption("maxi", "Flowy linen and sandals", weights = w(Aesthetic.BOHEMIAN to 2.0, Aesthetic.ROMANTIC to 0.5)),
                QuizOption("leather", "Black jeans and a leather jacket", weights = w(Aesthetic.EDGY to 2.5)),
            ),
        ),
        QuizQuestion(
            "palette", "Which colours do you reach for?", "Pick up to two.", multiSelect = true, maxSelections = 2,
            options = listOf(
                QuizOption("neutrals", "Black, white, grey, navy", palette = Palette.NEUTRALS, weights = w(Aesthetic.MINIMALIST to 1.0, Aesthetic.CLASSIC to 1.0)),
                QuizOption("earthy", "Olive, rust, camel, cream", palette = Palette.EARTHY, weights = w(Aesthetic.BOHEMIAN to 1.0, Aesthetic.CASUAL to 0.5)),
                QuizOption("brights", "Red, cobalt, emerald", palette = Palette.BRIGHTS, weights = w(Aesthetic.GLAM to 1.0, Aesthetic.STREETWEAR to 0.5)),
                QuizOption("pastels", "Blush, lilac, mint", palette = Palette.PASTELS, weights = w(Aesthetic.ROMANTIC to 1.5)),
                QuizOption("darks", "All black, deep tones", palette = Palette.DARKS, weights = w(Aesthetic.EDGY to 1.5)),
            ),
        ),
        QuizQuestion(
            "fit", "How do you like clothes to fit?", "",
            options = listOf(
                QuizOption("slim", "Close to the body", fit = FitPreference.SLIM, weights = w(Aesthetic.CLASSIC to 0.5, Aesthetic.GLAM to 0.5)),
                QuizOption("regular", "Somewhere in between", fit = FitPreference.REGULAR),
                QuizOption("relaxed", "Loose and roomy", fit = FitPreference.RELAXED, weights = w(Aesthetic.STREETWEAR to 0.5, Aesthetic.CASUAL to 0.5)),
            ),
        ),
        QuizQuestion(
            "statement", "Blend in or stand out?", "",
            options = listOf(
                QuizOption("blend", "Blend in, quietly well-dressed", weights = w(Aesthetic.MINIMALIST to 1.5, Aesthetic.CLASSIC to 1.0)),
                QuizOption("balance", "A little personality", weights = w(Aesthetic.CASUAL to 1.0, Aesthetic.PREPPY to 0.5)),
                QuizOption("stand", "Turn heads", weights = w(Aesthetic.GLAM to 1.5, Aesthetic.EDGY to 1.0, Aesthetic.STREETWEAR to 0.5)),
            ),
        ),
        QuizQuestion(
            "pattern", "Patterns and prints?", "",
            options = listOf(
                QuizOption("solid", "Solids only", weights = w(Aesthetic.MINIMALIST to 1.5)),
                QuizOption("stripes", "Stripes and checks", weights = w(Aesthetic.PREPPY to 1.5, Aesthetic.CLASSIC to 0.5)),
                QuizOption("graphic", "Graphics and logos", weights = w(Aesthetic.STREETWEAR to 1.5)),
                QuizOption("florals", "Florals and paisley", weights = w(Aesthetic.BOHEMIAN to 1.0, Aesthetic.ROMANTIC to 1.0)),
            ),
        ),
        QuizQuestion(
            "occasions", "What do you dress for most?", "Pick up to three.", multiSelect = true,
            options = Occasion.entries.map { QuizOption(it.name, "${it.emoji}  ${it.label}", occasion = it) },
        ),
    )

    /** Builds a profile from the selected option ids per question. */
    fun score(answers: Map<String, Set<String>>): StyleProfile {
        val weights = mutableMapOf<Aesthetic, Double>()
        val occasions = mutableSetOf<Occasion>()
        val palettes = mutableSetOf<Palette>()
        var fit = FitPreference.REGULAR
        for (q in questions) {
            val chosen = answers[q.id].orEmpty()
            val picked = q.options.filter { it.id in chosen }
            // Multi-select answers share one question's worth of influence.
            val share = if (q.multiSelect && picked.isNotEmpty()) 1.0 / picked.size * minOf(picked.size, 2) else 1.0
            for (opt in picked) {
                opt.weights.forEach { (a, v) -> weights[a] = (weights[a] ?: 0.0) + v * share }
                opt.occasion?.let(occasions::add)
                opt.palette?.let(palettes::add)
                opt.fit?.let { fit = it }
            }
        }
        if (weights.isEmpty()) return StyleProfile.DEFAULT
        return StyleProfile(weights, occasions.ifEmpty { setOf(Occasion.EVERYDAY) }, fit, palettes.ifEmpty { setOf(Palette.NEUTRALS) })
    }
}
