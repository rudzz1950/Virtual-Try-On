package com.fitroom.app.tryon.geometry

import com.fitroom.app.domain.style.GarmentCategory
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class GeometryTest {

    private fun near(expected: Vec2, actual: Vec2, tol: Float = 0.5f) {
        assertTrue("expected $expected got $actual", expected.dist(actual) < tol)
    }

    @Test
    fun tpsMapsControlPointsExactly() {
        val src = listOf(Vec2(0f, 0f), Vec2(100f, 0f), Vec2(0f, 100f), Vec2(100f, 100f), Vec2(50f, 50f))
        val dst = listOf(Vec2(10f, 5f), Vec2(130f, 0f), Vec2(0f, 120f), Vec2(110f, 140f), Vec2(60f, 70f))
        val tps = ThinPlateSpline(src, dst)
        src.zip(dst).forEach { (s, d) -> near(d, tps.map(s)) }
    }

    @Test
    fun tpsReproducesAffineTransformEverywhere() {
        val src = listOf(Vec2(0f, 0f), Vec2(100f, 0f), Vec2(0f, 100f), Vec2(100f, 100f))
        val f = { p: Vec2 -> Vec2(2f * p.x + 10f, 0.5f * p.y - 3f) }
        val tps = ThinPlateSpline(src, src.map(f))
        near(f(Vec2(37f, 81f)), tps.map(Vec2(37f, 81f)))
    }

    @Test
    fun stripFollowsBentArm() {
        // Garment axis straight down x=0 from y=0 to y=100; body bends right at the "elbow".
        val strip = StripMapping(Vec2(0f, 0f), Vec2(0f, 100f), floatArrayOf(0f, 0.5f, 1f),
            listOf(Vec2(0f, 0f), Vec2(0f, 50f), Vec2(50f, 50f)), widthScale = 1f)
        near(Vec2(0f, 50f), strip.map(Vec2(0f, 50f)))      // elbow
        near(Vec2(50f, 50f), strip.map(Vec2(0f, 100f)))    // wrist
        near(Vec2(0f, 25f), strip.map(Vec2(0f, 25f)))      // mid upper arm
    }

    @Test
    fun stripScalesWidth() {
        val strip = StripMapping(Vec2(0f, 0f), Vec2(0f, 100f), floatArrayOf(0f, 1f),
            listOf(Vec2(0f, 0f), Vec2(0f, 200f)), widthScale = 2f)
        // Garment axis and body bone both point down, so sides are preserved: 10 px left lands 20 px left.
        near(Vec2(-20f, 100f), strip.map(Vec2(-10f, 50f)))
    }

    @Test
    fun oneEuroSmoothsJitterButFollowsMotion() {
        val f = OneEuroFilter()
        var t = 0.0
        var out = 0.0
        repeat(60) { i -> t += 1 / 30.0; out = f.filter(100.0 + if (i % 2 == 0) 3.0 else -3.0, t) }
        assertTrue("jitter should shrink", kotlin.math.abs(out - 100.0) < 2.0)
        repeat(30) { t += 1 / 30.0; out = f.filter(200.0, t) }
        assertEquals(200.0, out, 5.0)
    }

    private fun teeRig(category: GarmentCategory = GarmentCategory.TEE) = GarmentRig(
        category,
        mapOf(
            "neck" to Vec2(400f, 62f), "seamL" to Vec2(212f, 108f), "seamR" to Vec2(588f, 108f),
            "armpitL" to Vec2(236f, 318f), "armpitR" to Vec2(564f, 318f),
            "hemL" to Vec2(238f, 868f), "hemR" to Vec2(562f, 868f),
            "cuffOutL" to Vec2(92f, 318f), "cuffInL" to Vec2(168f, 378f),
            "cuffOutR" to Vec2(708f, 318f), "cuffInR" to Vec2(632f, 378f),
        ), 800, 920,
    )

    @Test
    fun rigSplitsTopIntoParts() {
        val rig = teeRig()
        assertEquals(PartKind.TORSO, rig.partAt(400f, 500f))
        assertEquals(PartKind.SLEEVE_L, rig.partAt(130f, 300f))
        assertEquals(PartKind.SLEEVE_R, rig.partAt(670f, 300f))
    }

    /** Front-facing person: shoulders 200 px apart around x=320, hips below. */
    private fun standingPose(): BodyPose {
        val pts = MutableList(33) { Vec2(0f, 0f) }
        val vis = MutableList(33) { 0f }
        fun set(i: Int, x: Float, y: Float) { pts[i] = Vec2(x, y); vis[i] = 0.99f }
        set(BodyPose.SHOULDER_R, 220f, 200f); set(BodyPose.SHOULDER_L, 420f, 200f)
        set(BodyPose.ELBOW_R, 200f, 350f); set(BodyPose.ELBOW_L, 440f, 350f)
        set(BodyPose.WRIST_R, 195f, 480f); set(BodyPose.WRIST_L, 445f, 480f)
        set(BodyPose.HIP_R, 255f, 470f); set(BodyPose.HIP_L, 385f, 470f)
        set(BodyPose.KNEE_R, 255f, 660f); set(BodyPose.KNEE_L, 385f, 660f)
        set(BodyPose.ANKLE_R, 255f, 850f); set(BodyPose.ANKLE_L, 385f, 850f)
        return BodyPose(pts, vis)
    }

    @Test
    fun teeLandsOnTorso() {
        val rig = teeRig()
        val body = BodyFrame(standingPose())
        val maps = FitSolver.solve(rig, body)
        val neck = maps.getValue(PartKind.TORSO).map(rig["neck"])
        assertTrue("neck near shoulder line: $neck", neck.y in 180f..205f && neck.x in 310f..330f)
        val hem = maps.getValue(PartKind.TORSO).map(Vec2.mid(rig["hemL"], rig["hemR"]))
        assertTrue("hem below hips: $hem", hem.y in 470f..640f)
        // Same garment on a longer torso sits higher relative to the hips.
        val longTorso = BodyPose(standingPose().points.mapIndexed { i, p -> if (i in 23..28) p + Vec2(0f, 80f) else p }, standingPose().visibility)
        assertTrue(FitSolver.topHemBelowHips(rig, BodyFrame(longTorso)) < FitSolver.topHemBelowHips(rig, body))
        // Short sleeve ends on the upper arm, above the elbow.
        val cuff = maps.getValue(PartKind.SLEEVE_L).map(Vec2.mid(rig["cuffOutL"], rig["cuffInL"]))
        assertTrue("cuff on upper arm: $cuff", cuff.y in 220f..350f && cuff.x < 240f)
    }

    @Test
    fun longSleeveEndsAtWrist() {
        val rig = GarmentRig(GarmentCategory.LONG_SLEEVE, teeRig().anchors + mapOf(
            "cuffOutL" to Vec2(56f, 770f), "cuffInL" to Vec2(136f, 792f),
            "cuffOutR" to Vec2(744f, 770f), "cuffInR" to Vec2(664f, 792f)), 800, 920)
        val maps = FitSolver.solve(rig, BodyFrame(standingPose()))
        val cuff = maps.getValue(PartKind.SLEEVE_L).map(Vec2.mid(rig["cuffOutL"], rig["cuffInL"]))
        near(Vec2(195f, 480f), cuff, tol = 12f)
    }

    @Test
    fun trousersReachAnkles() {
        val rig = GarmentRig(GarmentCategory.PANTS, mapOf(
            "waistL" to Vec2(250f, 40f), "waistR" to Vec2(550f, 40f), "crotch" to Vec2(400f, 300f),
            "legOutL" to Vec2(230f, 1000f), "legInL" to Vec2(370f, 1000f),
            "legOutR" to Vec2(570f, 1000f), "legInR" to Vec2(430f, 1000f)), 800, 1040)
        val maps = FitSolver.solve(rig, BodyFrame(standingPose()))
        val hem = maps.getValue(PartKind.LEG_L).map(Vec2.mid(rig["legOutL"], rig["legInL"]))
        near(Vec2(255f, 850f), hem, tol = 6f)
    }

    @Test
    fun meshCoversOnlyUsedCells() {
        val grid = PartGrid.build(PartKind.TORSO, 100, 100, 10) { x, y -> x in 20..59 && y in 10..89 }!!
        val (buf, verts) = MeshBuilder.build(grid, { it }, 100, 100)
        assertEquals(grid.usedCells * 6, verts)
        // Identity mapping: screen coords equal texture coords * size.
        assertEquals(buf[0], buf[2] * 100, 1e-3f)
    }
}
