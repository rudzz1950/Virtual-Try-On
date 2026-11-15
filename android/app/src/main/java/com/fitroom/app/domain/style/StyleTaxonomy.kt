package com.fitroom.app.domain.style

/**
 * Two independent axes, following how stylists and dress-code guides describe clothes:
 *
 *  - [Aesthetic]: personal taste (what a person likes to look like). People are a blend
 *    of several, so profiles store a weight per aesthetic rather than a single label.
 *  - [Occasion]: where the outfit is worn, which sets a formality range on the
 *    dress-code scale (casual → smart casual → business casual → cocktail → business formal → black tie).
 */
enum class Aesthetic(val label: String, val blurb: String) {
    CLASSIC("Classic", "Timeless, tailored pieces in neutral colours."),
    MINIMALIST("Minimalist", "Clean lines, few colours, no fuss."),
    CASUAL("Relaxed casual", "Comfortable everyday basics."),
    STREETWEAR("Streetwear", "Graphic tees, oversized fits, sneakers."),
    SPORTY("Sporty", "Athleisure and performance fabrics."),
    PREPPY("Preppy", "Polished, collegiate, crisp collars and stripes."),
    BOHEMIAN("Bohemian", "Flowing shapes, earthy tones, prints."),
    EDGY("Edgy", "Dark palette, leather, bold contrast."),
    ROMANTIC("Romantic", "Soft colours, delicate details."),
    GLAM("Glam", "Statement pieces, shine, made to be noticed."),
}

/** Dress-code formality, 1 (most relaxed) to 5 (most formal). */
@JvmInline
value class Formality(val level: Int) {
    init { require(level in 1..5) { "formality must be 1..5" } }
    companion object {
        val CASUAL = Formality(1)
        val SMART_CASUAL = Formality(2)
        val BUSINESS_CASUAL = Formality(3)
        val COCKTAIL = Formality(4)
        val FORMAL = Formality(5)
        fun label(level: Int) = when (level) {
            1 -> "Casual"
            2 -> "Smart casual"
            3 -> "Business casual"
            4 -> "Cocktail / dressy"
            else -> "Formal"
        }
    }
}

enum class Occasion(val label: String, val minFormality: Int, val maxFormality: Int, val emoji: String) {
    EVERYDAY("Everyday", 1, 2, "☀️"),
    WORKOUT("Active", 1, 1, "🏃"),
    WORK("Work", 3, 4, "💼"),
    DATE("Date night", 2, 4, "🌙"),
    PARTY("Party", 2, 4, "🎉"),
    FORMAL_EVENT("Formal event", 4, 5, "🥂"),
    TRAVEL("Travel", 1, 2, "✈️");

    val targetFormality: Double get() = (minFormality + maxFormality) / 2.0
}

enum class GarmentCategory(val label: String, val isTop: Boolean) {
    TEE("T-shirt", true),
    LONG_SLEEVE("Long sleeve", true),
    SHIRT("Shirt", true),
    KNIT("Sweater", true),
    JACKET("Jacket / blazer", true),
    PANTS("Trousers / jeans", false),
    SHORTS("Shorts", false),
    SKIRT("Skirt", false);

    val hasSleeves: Boolean get() = isTop
    val longSleeves: Boolean get() = this == LONG_SLEEVE || this == SHIRT || this == KNIT || this == JACKET
    val hasLegs: Boolean get() = this == PANTS || this == SHORTS
}

enum class FitPreference(val label: String) { SLIM("Slim"), REGULAR("Regular"), RELAXED("Relaxed") }
