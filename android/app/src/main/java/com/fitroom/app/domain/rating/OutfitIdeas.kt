package com.fitroom.app.domain.rating

import com.fitroom.app.domain.catalog.Garment
import com.fitroom.app.domain.style.Occasion
import com.fitroom.app.domain.style.StyleProfile

data class OutfitIdea(val top: Garment?, val bottom: Garment?, val rating: OutfitRating)

/** Pairs the user's tops and bottoms and keeps the best-rated, varied outfits. */
object OutfitIdeas {
    fun generate(closet: List<Garment>, occasion: Occasion, profile: StyleProfile, limit: Int = 8): List<OutfitIdea> {
        val tops = closet.filter { it.isTop }.take(40)
        val bottoms = closet.filter { !it.isTop }.take(40)
        val combos = when {
            tops.isNotEmpty() && bottoms.isNotEmpty() -> tops.flatMap { t -> bottoms.map { b -> t to b } }
            tops.isNotEmpty() -> tops.map { it to null }
            else -> bottoms.map { null to it }
        }
        val rated = combos.map { (t, b) -> OutfitIdea(t, b, OutfitRater.rate(t, b, occasion, profile)) }
            .sortedByDescending { it.rating.overall }
        // Variety: don't let one garment appear in more than two ideas.
        val uses = HashMap<String, Int>()
        val out = ArrayList<OutfitIdea>()
        for (idea in rated) {
            val ids = listOfNotNull(idea.top?.id, idea.bottom?.id)
            if (ids.any { (uses[it] ?: 0) >= 2 }) continue
            ids.forEach { uses[it] = (uses[it] ?: 0) + 1 }
            out += idea
            if (out.size == limit) break
        }
        return out
    }
}
