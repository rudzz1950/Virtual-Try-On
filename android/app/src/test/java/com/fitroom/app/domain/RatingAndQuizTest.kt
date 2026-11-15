package com.fitroom.app.domain

import com.fitroom.app.domain.catalog.Garment
import com.fitroom.app.domain.rating.ColorHarmony
import com.fitroom.app.domain.rating.FitObservation
import com.fitroom.app.domain.rating.Facet
import com.fitroom.app.domain.rating.OutfitRater
import com.fitroom.app.domain.style.Aesthetic
import com.fitroom.app.domain.style.FitPreference
import com.fitroom.app.domain.style.GarmentCategory
import com.fitroom.app.domain.style.Occasion
import com.fitroom.app.domain.style.StyleQuiz
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class RatingAndQuizTest {

    private fun g(id: String, cat: GarmentCategory, formality: Int, color: Int, vararg tags: Aesthetic, fit: FitPreference = FitPreference.REGULAR) =
        Garment(id, id, cat, "", 1, 1, emptyMap(), tags.toSet(), formality, listOf(color), fit)

    private val navy = 0xFF1F2A44.toInt()
    private val white = 0xFFF2F0EA.toInt()
    private val red = 0xFFD0202A.toInt()
    private val green = 0xFF20B040.toInt()

    private val minimalist = StyleQuiz.score(mapOf("words" to setOf("clean", "polished"), "palette" to setOf("neutrals"), "occasions" to setOf("WORK")))

    @Test
    fun quizBuildsBlendedProfile() {
        val top = minimalist.topAesthetics(3).map { it.first }
        assertTrue(Aesthetic.MINIMALIST in top && Aesthetic.CLASSIC in top)
        assertEquals(setOf(Occasion.WORK), minimalist.occasions)
        assertTrue(minimalist.topAesthetics(3).sumOf { it.second } <= 100)
    }

    @Test
    fun neutralsPairWell_clashingBrightsDoNot() {
        assertTrue(ColorHarmony.pair(navy, white).score >= 90)
        assertTrue(ColorHarmony.pair(red, green).score < ColorHarmony.pair(red, white).score)
        val orange = 0xFFE07A10.toInt(); val violet = 0xFF7A20D0.toInt()
        assertTrue(ColorHarmony.pair(green, violet).score < 60 || ColorHarmony.pair(orange, green).score < 60)
    }

    @Test
    fun teeAndJoggersAreTooCasualForWork() {
        val tee = g("Graphic tee", GarmentCategory.TEE, 1, red, Aesthetic.STREETWEAR)
        val joggers = g("Joggers", GarmentCategory.PANTS, 1, navy, Aesthetic.SPORTY)
        val r = OutfitRater.rate(tee, joggers, Occasion.WORK, minimalist)
        val occ = r.facets.first { it.facet == Facet.OCCASION }
        assertTrue(occ.score < 40)
        assertTrue(occ.note.contains("Too casual"))
        assertTrue(r.overall < 60)
    }

    @Test
    fun polishedNeutralOutfitScoresHighForWork() {
        val shirt = g("Oxford shirt", GarmentCategory.SHIRT, 3, white, Aesthetic.CLASSIC, Aesthetic.MINIMALIST)
        val chinos = g("Navy chinos", GarmentCategory.PANTS, 3, navy, Aesthetic.CLASSIC, fit = FitPreference.SLIM)
        val r = OutfitRater.rate(shirt, chinos, Occasion.WORK, minimalist, FitObservation(0.9f, topHemBelowHips = 0.25f))
        assertTrue("got ${r.overall}", r.overall >= 85)
        assertEquals("Great look", r.verdict)
    }

    @Test
    fun longTopIsFlaggedFromLiveFit() {
        val tee = g("Tee", GarmentCategory.TEE, 1, white, Aesthetic.CASUAL)
        val r = OutfitRater.rate(tee, null, Occasion.EVERYDAY, minimalist, FitObservation(0.9f, topHemBelowHips = 0.7f))
        assertTrue(r.tips.any { "runs long" in it })
    }

    @Test
    fun bestPartnersPrefersMatchingFormality() {
        val shirt = g("Shirt", GarmentCategory.SHIRT, 3, white, Aesthetic.CLASSIC)
        val chinos = g("Chinos", GarmentCategory.PANTS, 3, navy, Aesthetic.CLASSIC)
        val shorts = g("Gym shorts", GarmentCategory.SHORTS, 1, red, Aesthetic.SPORTY)
        val best = OutfitRater.bestPartners(shirt, listOf(shorts, chinos), Occasion.WORK, minimalist)
        assertEquals("Chinos", best.first().first.name)
    }
}
