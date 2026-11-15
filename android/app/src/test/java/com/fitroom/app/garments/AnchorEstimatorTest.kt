package com.fitroom.app.garments

import com.fitroom.app.domain.style.GarmentCategory
import com.fitroom.app.tryon.geometry.GarmentRig
import com.fitroom.app.tryon.geometry.Vec2
import org.junit.Assert.assertTrue
import org.junit.Test

class AnchorEstimatorTest {

    /** Rasterises the same tee outline the sample-garment generator draws. */
    private fun teeMask(long: Boolean): Pair<Int, (Int, Int) -> Boolean> {
        val cuff = if (long) listOf(Vec2(56f, 770f), Vec2(136f, 792f)) else listOf(Vec2(92f, 318f), Vec2(168f, 378f))
        val cuffR = cuff.map { Vec2(800 - it.x, it.y) }
        val poly = listOf(Vec2(212f, 108f), Vec2(330f, 58f), Vec2(400f, 92f), Vec2(470f, 58f), Vec2(588f, 108f),
            cuffR[0], cuffR[1], Vec2(564f, 318f), Vec2(556f, 600f), Vec2(562f, 868f), Vec2(400f, 874f),
            Vec2(238f, 868f), Vec2(244f, 600f), Vec2(236f, 318f), cuff[1], cuff[0])
        return 920 to { x: Int, y: Int -> GarmentRig.pointInPolygon(x + 0.5f, y + 0.5f, poly) }
    }

    private fun near(name: String, expected: Vec2, actual: Vec2?, tol: Float) {
        assertTrue("$name expected ~$expected got $actual", actual != null && expected.dist(actual) < tol)
    }

    @Test
    fun shortSleeveTee() {
        val (h, mask) = teeMask(long = false)
        val a = AnchorEstimator(800, h, mask).estimate(GarmentCategory.TEE)
        near("armpitL", Vec2(236f, 318f), a["armpitL"], 30f)
        near("armpitR", Vec2(564f, 318f), a["armpitR"], 30f)
        near("hemL", Vec2(238f, 868f), a["hemL"], 15f)
        near("cuffOutL", Vec2(92f, 318f), a["cuffOutL"], 45f)
        near("seamL", Vec2(212f, 108f), a["seamL"], 45f)
    }

    @Test
    fun longSleeveSeparatesSleevesFromTorso() {
        val (h, mask) = teeMask(long = true)
        val a = AnchorEstimator(800, h, mask).estimate(GarmentCategory.LONG_SLEEVE)
        near("hemR", Vec2(562f, 868f), a["hemR"], 15f)
        near("armpitL", Vec2(236f, 318f), a["armpitL"], 40f)
        near("cuffInL", Vec2(136f, 792f), a["cuffInL"], 50f)
    }

    @Test
    fun trousers() {
        // Two legs joined above y=300.
        val mask = { x: Int, y: Int ->
            y in 20..1000 && (if (y < 300) x in 250..550 else (x in 240..385 || x in 415..560))
        }
        val a = AnchorEstimator(800, 1040, mask).estimate(GarmentCategory.PANTS)
        near("crotch", Vec2(400f, 300f), a["crotch"], 20f)
        near("legOutL", Vec2(240f, 1000f), a["legOutL"], 15f)
        near("legInR", Vec2(415f, 1000f), a["legInR"], 15f)
    }
}
