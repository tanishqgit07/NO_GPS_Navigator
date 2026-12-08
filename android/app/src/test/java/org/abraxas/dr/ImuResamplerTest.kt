package org.abraxas.dr

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class ImuResamplerTest {
    private data class S(val t: Long, val a: DoubleArray, val g: DoubleArray)

    @Test
    fun interleavedStreamsLandOnAUniformGridWithLinearValues() {
        val out = mutableListOf<S>()
        val r = ImuResampler { t, ax, ay, az, gx, gy, gz -> out += S(t, doubleArrayOf(ax, ay, az), doubleArrayOf(gx, gy, gz)) }
        // accel at 100 Hz from 3 ms, gyro at ~200 Hz from 1 ms; both linear ramps in time
        for (k in 0 until 2000) {
            val tg = 1_000_000L + k * 5_000_000L
            r.pushGyro(tg, tg * 1e-9, 0.0, 1.0)
            if (k % 2 == 0) {
                val ta = 3_000_000L + (k / 2) * 10_000_000L
                r.pushAccel(ta, 2.0 * ta * 1e-9, 9.8, 0.0)
            }
        }
        assertTrue(out.size > 900)
        for (i in 1 until out.size) assertEquals(10_000_000L, out[i].t - out[i - 1].t)
        for (s in out) {
            assertEquals(s.t * 1e-9, s.g[0], 1e-12)
            assertEquals(2.0 * s.t * 1e-9, s.a[0], 1e-12)
            assertEquals(9.8, s.a[1], 1e-12)
        }
        assertEquals(0L, r.gaps)
    }

    @Test
    fun gapRestartsTheGridAndOutOfOrderIsDropped() {
        val out = mutableListOf<Long>()
        val r = ImuResampler { t, _, _, _, _, _, _ -> out += t }
        for (k in 0 until 100) {
            r.pushAccel(k * 10_000_000L, 0.0, 0.0, 9.8)
            r.pushGyro(k * 10_000_000L, 0.0, 0.0, 0.0)
        }
        r.pushAccel(500_000_000L, 0.0, 0.0, 9.8)  // older than the newest sample
        val gapStart = 5_000_000_000L
        for (k in 0 until 100) {
            r.pushAccel(gapStart + k * 10_000_000L, 0.0, 0.0, 9.8)
            r.pushGyro(gapStart + k * 10_000_000L, 0.0, 0.0, 0.0)
        }
        assertEquals(1L, r.dropped)
        assertEquals(1L, r.gaps)
        assertTrue(out.none { it in 1_000_000_000L until gapStart })
        assertTrue(out.last() >= gapStart)
    }
}
