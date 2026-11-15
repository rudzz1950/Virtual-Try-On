package com.fitroom.app.garments

import com.fitroom.app.domain.style.GarmentCategory
import com.fitroom.app.tryon.geometry.Anchor
import com.fitroom.app.tryon.geometry.GarmentRig
import com.fitroom.app.tryon.geometry.Vec2
import kotlin.math.max
import kotlin.math.min

/**
 * Guesses garment anchor points from a cut-out's silhouette (front view, garment
 * roughly upright). The user can drag any point afterwards, so this aims to be
 * close rather than perfect.
 */
class AnchorEstimator(private val w: Int, private val h: Int, private val opaque: (Int, Int) -> Boolean) {

    private data class Run(val start: Int, val end: Int) { val mid get() = (start + end) / 2 }

    private val rows: Array<List<Run>> = Array(h) { y ->
        val runs = mutableListOf<Run>()
        var x = 0
        while (x < w) {
            while (x < w && !opaque(x, y)) x++
            if (x >= w) break
            val s = x
            while (x < w && opaque(x, y)) x++
            if (x - s >= 2) runs += Run(s, x - 1)
        }
        runs
    }
    private val top = rows.indexOfFirst { it.isNotEmpty() }
    private val bottom = rows.indexOfLast { it.isNotEmpty() }
    private val minX = rows.flatMap { it }.minOfOrNull { it.start } ?: 0
    private val maxX = rows.flatMap { it }.maxOfOrNull { it.end } ?: (w - 1)
    private val cx = (minX + maxX) / 2

    fun estimate(category: GarmentCategory): Map<String, Vec2> {
        if (top < 0) return fallback(category)
        return runCatching {
            when {
                category.isTop -> top()
                category.hasLegs -> legs()
                else -> skirt()
            }
        }.getOrElse { fallback(category) }
    }

    private fun runAt(y: Int, x: Int): Run? = rows[y].firstOrNull { x in it.start..it.end }
    private fun topYAt(x: Int): Int = (top..bottom).firstOrNull { y -> opaque(x.coerceIn(0, w - 1), y) } ?: top

    private fun top(): Map<String, Vec2> {
        val height = bottom - top
        val hemY = bottom - max(2, height / 60)
        val hemRun = runAt(hemY, cx) ?: rows[hemY].maxBy { it.end - it.start }
        // Torso edges: walk up from the hem; the run containing the centre widens
        // sharply where it merges with a sleeve (the armpit).
        fun armpit(left: Boolean): Vec2 {
            var prev = if (left) hemRun.start else hemRun.end
            val jump = max(6, (maxX - minX) / 18)
            for (y in hemY downTo top + height / 10) {
                val r = runAt(y, cx) ?: continue
                val edge = if (left) r.start else r.end
                val outward = if (left) prev - edge else edge - prev
                if (outward > jump) return Vec2(prev.toFloat(), (y + 1).toFloat())
                prev = edge
            }
            return Vec2(prev.toFloat(), (top + height * 0.33f))
        }
        val armL = armpit(true); val armR = armpit(false)
        val seamInset = (maxX - minX) * 0.02f
        val seamLx = (armL.x - seamInset).toInt(); val seamRx = (armR.x + seamInset).toInt()
        val seamL = Vec2(seamLx.toFloat(), topYAt(seamLx).toFloat())
        val seamR = Vec2(seamRx.toFloat(), topYAt(seamRx).toFloat())
        val neck = Vec2(cx.toFloat(), (topYAt(cx)).toFloat().coerceAtMost(min(seamL.y, seamR.y) + height * 0.12f))
        val hemL = Vec2(hemRun.start.toFloat(), hemY.toFloat()); val hemR = Vec2(hemRun.end.toFloat(), hemY.toFloat())

        val partial = mapOf(Anchor.NECK to neck, Anchor.SEAM_L to seamL, Anchor.SEAM_R to seamR, Anchor.ARMPIT_L to armL,
            Anchor.ARMPIT_R to armR, Anchor.HEM_L to hemL, Anchor.HEM_R to hemR)
        val outline = listOf(Vec2(seamL.x, -1f), Vec2(seamR.x, -1f), seamR, armR, hemR, Vec2(hemR.x, h.toFloat()), Vec2(hemL.x, h.toFloat()), hemL, armL, seamL)

        fun cuffs(left: Boolean): Pair<Vec2, Vec2> {
            val start = Vec2.mid(if (left) seamL else seamR, if (left) armL else armR)
            var far = start; var farD = 0f
            val pts = ArrayList<Vec2>()
            val step = max(1, min(w, h) / 200)
            for (y in top..bottom step step) for (r in rows[y]) for (x in r.start..r.end step step) {
                if (left != (x < cx)) continue
                if (GarmentRig.pointInPolygon(x.toFloat(), y.toFloat(), outline)) continue
                val p = Vec2(x.toFloat(), y.toFloat())
                pts += p
                val d = p.dist(start)
                if (d > farD) { farD = d; far = p }
            }
            if (pts.isEmpty()) return start to start
            // Cuff corners are the extremes along the two diagonals "down the sleeve ± across it";
            // this finds the corners even when the sleeve edges slant towards the cuff.
            val dir = (far - start).normalized()
            var inward = dir.perp()
            if ((inward.x > 0) != left) inward = inward * -1f
            val inDiag = dir + inward; val outDiag = dir - inward
            val out = pts.maxBy { (it - start) dot outDiag }
            val inn = pts.maxBy { (it - start) dot inDiag }
            return out to inn
        }
        val (outL, inL) = cuffs(true); val (outR, inR) = cuffs(false)
        return partial + mapOf(Anchor.CUFF_OUT_L to outL, Anchor.CUFF_IN_L to inL, Anchor.CUFF_OUT_R to outR, Anchor.CUFF_IN_R to inR)
    }

    private fun legs(): Map<String, Vec2> {
        val height = bottom - top
        val waistY = top + max(2, height / 80)
        val waist = rows[waistY].let { Run(it.first().start, it.last().end) }
        // Crotch: first row (below the waistband) where the garment splits in two around the centre.
        val crotchY = (top + height / 8..bottom).firstOrNull { y -> rows[y].size >= 2 && runAt(y, cx) == null } ?: (top + height / 3)
        val hemY = bottom - max(2, height / 80)
        val hemRuns = rows[hemY]
        val (lRun, rRun) = if (hemRuns.size >= 2) hemRuns.first() to hemRuns.last()
            else hemRuns.first().let { Run(it.start, cx - 1) to Run(cx + 1, it.end) }
        return mapOf(
            Anchor.WAIST_L to Vec2(waist.start.toFloat(), waistY.toFloat()), Anchor.WAIST_R to Vec2(waist.end.toFloat(), waistY.toFloat()),
            Anchor.CROTCH to Vec2(cx.toFloat(), crotchY.toFloat()),
            Anchor.LEG_OUT_L to Vec2(lRun.start.toFloat(), hemY.toFloat()), Anchor.LEG_IN_L to Vec2(lRun.end.toFloat(), hemY.toFloat()),
            Anchor.LEG_OUT_R to Vec2(rRun.end.toFloat(), hemY.toFloat()), Anchor.LEG_IN_R to Vec2(rRun.start.toFloat(), hemY.toFloat()),
        )
    }

    private fun skirt(): Map<String, Vec2> {
        val waistY = top + max(2, (bottom - top) / 80)
        val hemY = bottom - max(2, (bottom - top) / 80)
        val wr = rows[waistY]; val hr = rows[hemY]
        return mapOf(
            Anchor.WAIST_L to Vec2(wr.first().start.toFloat(), waistY.toFloat()), Anchor.WAIST_R to Vec2(wr.last().end.toFloat(), waistY.toFloat()),
            Anchor.HEM_L to Vec2(hr.first().start.toFloat(), hemY.toFloat()), Anchor.HEM_R to Vec2(hr.last().end.toFloat(), hemY.toFloat()),
        )
    }

    /** Template proportions scaled to the image, used when the silhouette is unreadable. */
    private fun fallback(category: GarmentCategory): Map<String, Vec2> {
        fun p(fx: Float, fy: Float) = Vec2(fx * w, fy * h)
        return when {
            category.isTop -> {
                val long = category.longSleeves
                mapOf(Anchor.NECK to p(.5f, .07f), Anchor.SEAM_L to p(.27f, .12f), Anchor.SEAM_R to p(.73f, .12f),
                    Anchor.ARMPIT_L to p(.3f, .35f), Anchor.ARMPIT_R to p(.7f, .35f), Anchor.HEM_L to p(.3f, .94f), Anchor.HEM_R to p(.7f, .94f),
                    Anchor.CUFF_OUT_L to if (long) p(.07f, .84f) else p(.12f, .35f), Anchor.CUFF_IN_L to if (long) p(.17f, .86f) else p(.21f, .41f),
                    Anchor.CUFF_OUT_R to if (long) p(.93f, .84f) else p(.88f, .35f), Anchor.CUFF_IN_R to if (long) p(.83f, .86f) else p(.79f, .41f))
            }
            category.hasLegs -> mapOf(Anchor.WAIST_L to p(.3f, .03f), Anchor.WAIST_R to p(.7f, .03f), Anchor.CROTCH to p(.5f, .3f),
                Anchor.LEG_OUT_L to p(.28f, .97f), Anchor.LEG_IN_L to p(.46f, .97f), Anchor.LEG_OUT_R to p(.72f, .97f), Anchor.LEG_IN_R to p(.54f, .97f))
            else -> mapOf(Anchor.WAIST_L to p(.32f, .03f), Anchor.WAIST_R to p(.68f, .03f), Anchor.HEM_L to p(.15f, .97f), Anchor.HEM_R to p(.85f, .97f))
        }
    }
}
