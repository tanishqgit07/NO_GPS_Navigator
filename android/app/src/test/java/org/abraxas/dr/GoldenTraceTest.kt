package org.abraxas.dr

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Test
import java.io.File

/** The JVM reads the committed golden trace exactly (hex floats), and a truncated asset fails cleanly (RPL-03). */
class GoldenTraceTest {
    private val dir = File(System.getProperty("abraxas.goldenDir") ?: error("abraxas.goldenDir not set"))
    private fun reader(override: Map<String, String> = emptyMap()): (String) -> String =
        { name -> override[name] ?: File(dir, name).readText() }

    @Test
    fun parsesTheCommittedTrace() {
        val t = GoldenTrace.parse(reader())
        assertEquals(0.01, t.dt, 0.0)
        assertEquals(100.0, t.imuRateHz, 0.0)
        assertTrue(t.nImu > 1000)
        assertTrue(t.gnss.isNotEmpty() && t.states.isNotEmpty())
        assertEquals(t.records.size, t.recordT.size)
        assertTrue(t.stateRel > 0 && t.atol > 0)
    }

    @Test
    fun hexFloatsAreExact() {
        assertEquals(java.lang.Double.doubleToRawLongBits(0.1), java.lang.Double.doubleToRawLongBits(GoldenTrace.hex("0x1.999999999999ap-4", "t")))
        assertEquals(java.lang.Double.doubleToRawLongBits(-0.0), java.lang.Double.doubleToRawLongBits(GoldenTrace.hex("-0x0.0p+0", "t")))
        assertTrue(GoldenTrace.hex("nan", "t").isNaN())
        assertEquals(4.9e-324, GoldenTrace.hex("0x0.0000000000001p-1022", "t"), 0.0)
    }

    @Test
    fun truncatedImuIsACleanError() {
        val imu = File(dir, "imu.csv").readText()
        val cut = imu.substring(0, imu.length / 2)
        try {
            GoldenTrace.parse(reader(mapOf("imu.csv" to cut)))
            fail("expected ReplayFormatException")
        } catch (e: ReplayFormatException) {
            assertTrue(e.message!!.contains("imu.csv"))
        }
    }

    @Test
    fun corruptNumberIsACleanError() {
        val g = File(dir, "gnss.csv").readText().replaceFirst("0x", "0q")
        try {
            GoldenTrace.parse(reader(mapOf("gnss.csv" to g)))
            fail("expected ReplayFormatException")
        } catch (e: ReplayFormatException) {
            assertTrue(e.message!!.contains("gnss.csv"))
        }
    }
}
