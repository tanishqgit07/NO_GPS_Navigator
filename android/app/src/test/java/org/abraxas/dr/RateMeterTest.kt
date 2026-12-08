package org.abraxas.dr

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class RateMeterTest {
    @Test
    fun measuresAUniformRate() {
        val m = RateMeter(windowNs = 1_000_000_000L)
        for (k in 0..500) m.mark(k * 10_000_000L)  // 100 Hz for 5 s
        assertEquals(100.0, m.rateHz(), 1e-9)
    }

    @Test
    fun windowForgetsOldEventsAndNeedsTwoEvents() {
        val m = RateMeter(windowNs = 1_000_000_000L)
        assertTrue(m.rateHz().isNaN())
        for (k in 0..100) m.mark(k * 10_000_000L)       // 100 Hz
        for (k in 1..200) m.mark(1_000_000_000L + k * 20_000_000L)  // then 50 Hz for 4 s
        assertEquals(50.0, m.rateHz(), 1e-9)
    }
}
