package com.fitroom.app.tryon.geometry

import com.fitroom.app.domain.style.GarmentCategory

/**
 * Anchor points marked on a front-view garment photo, in garment-image pixels.
 * "L" / "R" are image-left / image-right (image-left is the wearer's right).
 */
object Anchor {
    // Tops
    const val NECK = "neck"
    const val SEAM_L = "seamL"; const val SEAM_R = "seamR"
    const val ARMPIT_L = "armpitL"; const val ARMPIT_R = "armpitR"
    const val HEM_L = "hemL"; const val HEM_R = "hemR"
    const val CUFF_OUT_L = "cuffOutL"; const val CUFF_IN_L = "cuffInL"
    const val CUFF_OUT_R = "cuffOutR"; const val CUFF_IN_R = "cuffInR"
    // Bottoms
    const val WAIST_L = "waistL"; const val WAIST_R = "waistR"
    const val CROTCH = "crotch"
    const val LEG_OUT_L = "legOutL"; const val LEG_IN_L = "legInL"
    const val LEG_OUT_R = "legOutR"; const val LEG_IN_R = "legInR"

    fun required(category: GarmentCategory): List<String> = when {
        category.isTop -> listOf(NECK, SEAM_L, SEAM_R, ARMPIT_L, ARMPIT_R, HEM_L, HEM_R, CUFF_OUT_L, CUFF_IN_L, CUFF_OUT_R, CUFF_IN_R)
        category.hasLegs -> listOf(WAIST_L, WAIST_R, CROTCH, LEG_OUT_L, LEG_IN_L, LEG_OUT_R, LEG_IN_R)
        else -> listOf(WAIST_L, WAIST_R, HEM_L, HEM_R)  // skirt
    }

    fun label(key: String) = when (key) {
        NECK -> "Collar centre"; SEAM_L, SEAM_R -> "Shoulder seam"; ARMPIT_L, ARMPIT_R -> "Armpit"
        HEM_L, HEM_R -> "Hem corner"; CUFF_OUT_L, CUFF_OUT_R -> "Cuff (outer)"; CUFF_IN_L, CUFF_IN_R -> "Cuff (inner)"
        WAIST_L, WAIST_R -> "Waistband corner"; CROTCH -> "Crotch"; LEG_OUT_L, LEG_OUT_R -> "Leg hem (outer)"
        LEG_IN_L, LEG_IN_R -> "Leg hem (inner)"; else -> key
    }
}

enum class PartKind { TORSO, SLEEVE_L, SLEEVE_R, LEG_L, LEG_R, SKIRT }

class GarmentRig(val category: GarmentCategory, val anchors: Map<String, Vec2>, val width: Int, val height: Int) {
    init {
        val missing = Anchor.required(category).filterNot(anchors::containsKey)
        require(missing.isEmpty()) { "missing anchors: $missing" }
    }

    operator fun get(key: String): Vec2 = anchors.getValue(key)

    val parts: List<PartKind> = when {
        category.isTop -> listOf(PartKind.TORSO, PartKind.SLEEVE_L, PartKind.SLEEVE_R)
        category.hasLegs -> listOf(PartKind.LEG_L, PartKind.LEG_R)
        else -> listOf(PartKind.SKIRT)
    }

    /**
     * Which part a garment pixel belongs to. Tops: inside the torso outline
     * (shoulder seam → armpit → hem on each side) is torso, outside is the
     * sleeve on that side. Trousers: split at the crotch line.
     */
    fun partAt(x: Float, y: Float): PartKind = when {
        category.isTop -> {
            val inside = pointInPolygon(x, y, torsoOutline)
            when {
                inside -> PartKind.TORSO
                x < Vec2.mid(this[Anchor.SEAM_L], this[Anchor.SEAM_R]).x -> PartKind.SLEEVE_L
                else -> PartKind.SLEEVE_R
            }
        }
        category.hasLegs -> if (x < this[Anchor.CROTCH].x) PartKind.LEG_L else PartKind.LEG_R
        else -> PartKind.SKIRT
    }

    private val torsoOutline: List<Vec2> by lazy {
        val sl = this[Anchor.SEAM_L]; val sr = this[Anchor.SEAM_R]
        val al = this[Anchor.ARMPIT_L]; val ar = this[Anchor.ARMPIT_R]
        val hl = this[Anchor.HEM_L]; val hr = this[Anchor.HEM_R]
        val h = height.toFloat()
        listOf(Vec2(sl.x, -1f), Vec2(sr.x, -1f), sr, ar, hr, Vec2(hr.x, h + 1), Vec2(hl.x, h + 1), hl, al, sl)
    }

    companion object {
        fun pointInPolygon(x: Float, y: Float, poly: List<Vec2>): Boolean {
            var inside = false
            var j = poly.size - 1
            for (i in poly.indices) {
                val a = poly[i]; val b = poly[j]
                if ((a.y > y) != (b.y > y) && x < (b.x - a.x) * (y - a.y) / (b.y - a.y) + a.x) inside = !inside
                j = i
            }
            return inside
        }
    }
}
