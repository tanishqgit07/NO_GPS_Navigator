package org.abraxas.dr

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.PI
import kotlin.math.sqrt

class DemoLogicTest {
    @Test
    fun k95IsChiSquare2Quantile() = assertEquals(sqrt(5.991464547), Ellipse.K95, 1e-6)

    @Test
    fun ellipseOfDiagonalCovariance() {
        val e = Ellipse.fromCov(9.0, 0.0, 4.0, k = 1.0)!!
        assertEquals(3.0, e.a, 1e-12)
        assertEquals(2.0, e.b, 1e-12)
        assertEquals(0.0, e.angleRad, 1e-12)
        val n = Ellipse.fromCov(1.0, 0.0, 16.0, k = 1.0)!!  // major axis along North
        assertEquals(4.0, n.a, 1e-12)
        assertEquals(PI / 2, kotlin.math.abs(n.angleRad), 1e-12)
    }

    @Test
    fun ellipseOfCorrelatedCovarianceIsRotated45() {
        // [[2,1],[1,2]]: eigenvalues 3 and 1, major axis along (1,1)
        val e = Ellipse.fromCov(2.0, 1.0, 2.0, k = 1.0)!!
        assertEquals(sqrt(3.0), e.a, 1e-12)
        assertEquals(1.0, e.b, 1e-12)
        assertEquals(PI / 4, e.angleRad, 1e-12)
    }

    @Test
    fun ellipseFromPposUsesRowMajorEN() {
        val st = DoubleArray(EngineLayout.N_STATE)
        val p = EngineLayout.S_PPOS
        st[p] = 2.0; st[p + 1] = 1.0; st[p + 3] = 1.0; st[p + 4] = 2.0; st[p + 8] = 100.0
        val e = Ellipse.fromPpos(st, p)!!
        assertEquals(Ellipse.K95 * sqrt(3.0), e.a, 1e-12)
        assertNull(Ellipse.fromCov(Double.NaN, 0.0, 1.0))
    }

    @Test
    fun enuOffsetOneArcMinuteNorthAndEast() {
        val d = Geo.enuOffset(0.0, 0.0, 1.0 / 60, 1.0 / 60)
        assertEquals(1855.3, d[0], 0.5)  // 1' of longitude at the equator, R = 6378137 m
        assertEquals(1855.3, d[1], 0.5)
        val w = Geo.enuOffset(10.0, 179.9999, 10.0, -179.9999)  // across the antimeridian: short way east
        assertTrue(w[0] > 0 && w[0] < 50)
    }

    @Test
    fun errorVsFixCompensatesTimeGap() {
        val lat = 20.0; val lon = 78.0
        val north100 = lat + 100.0 / 6378137.0 * 180 / PI
        assertEquals(100.0, Geo.errorVsFix(lat, lon, 0.0, 0.0, 10.0, north100, lon, 10.0), 0.01)
        // estimate moving north at 20 m/s, fix 0.5 s later 10 m ahead: zero error once moved to the fix time
        val north10 = lat + 10.0 / 6378137.0 * 180 / PI
        assertEquals(0.0, Geo.errorVsFix(lat, lon, 0.0, 20.0, 10.0, north10, lon, 10.5), 0.01)
        // gap clamped to 2 s
        assertEquals(60.0, Geo.errorVsFix(lat, lon, 0.0, 20.0, 0.0, north100, lon, 100.0), 0.05)
        assertTrue(Geo.errorVsFix(Double.NaN, lon, 0.0, 0.0, 0.0, lat, lon, 0.0).isNaN())
    }

    @Test
    fun niceScale() {
        assertEquals(50.0, Geo.niceScale(73.0), 0.0)
        assertEquals(20.0, Geo.niceScale(20.0), 0.0)
        assertEquals(1.0, Geo.niceScale(1.9), 0.0)
        assertEquals(0.5, Geo.niceScale(0.7), 1e-12)
        assertEquals(1.0, Geo.niceScale(-1.0), 0.0)
    }

    @Test
    fun drClockCountsOnlyTheCurrentDeniedStretch() {
        val c = DrClock()
        assertEquals(0.0, c.update(1.0, 1), 0.0)
        assertEquals(0.0, c.update(2.0, 2), 0.0)
        assertEquals(5.0, c.update(7.0, 2), 0.0)
        assertEquals(0.0, c.update(8.0, 3), 0.0)
        c.update(10.0, 2)
        assertEquals(1.0, c.update(11.0, 2), 0.0)
    }

    @Test
    fun blackoutGateWithholdsAndRecordsWindows() {
        val g = BlackoutGate()
        assertTrue(g.onFix(1.0))
        g.withhold = true
        assertFalse(g.onFix(2.0)); g.recordError(3.0)
        assertFalse(g.onFix(3.0)); g.recordError(7.0)
        assertFalse(g.onFix(4.0)); g.recordError(Double.NaN)  // ignored
        g.withhold = false
        assertTrue(g.onFix(5.0))
        g.recordError(99.0)  // no open window: ignored
        assertEquals(1, g.windows.size)
        val w = g.windows[0]
        assertEquals(2.0, w.startS, 0.0)
        assertEquals(5.0, w.endS, 0.0)
        assertEquals(2, w.n)
        assertEquals(7.0, w.lastErrM, 0.0)
        assertEquals(7.0, w.maxErrM, 0.0)
        g.withhold = true
        assertFalse(g.onFix(10.0))
        assertEquals(2, g.windows.size)
        g.reset()
        assertTrue(g.windows.isEmpty() && !g.withhold && g.current() == null)
    }

    @Test
    fun replaySamplerAndIndex() {
        val s = ReplayPlayback.Sampler(0.1)
        val st = DoubleArray(EngineLayout.N_STATE)
        st[EngineLayout.S_MODE] = -1.0
        st[EngineLayout.S_T] = 0.0
        s.accept(st)  // no output yet: skipped
        st[EngineLayout.S_MODE] = 1.0
        for (k in 0..100) { st[EngineLayout.S_T] = k * 0.01; s.accept(st) }
        assertEquals(11, s.out.size)
        assertEquals(-1, ReplayPlayback.indexAt(s.out, -0.5))
        assertEquals(5, ReplayPlayback.indexAt(s.out, 0.55))
        assertEquals(10, ReplayPlayback.indexAt(s.out, 99.0))
    }
}
