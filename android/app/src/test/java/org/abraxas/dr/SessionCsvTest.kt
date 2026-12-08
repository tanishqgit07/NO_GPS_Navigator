package org.abraxas.dr

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.StringWriter

class SessionCsvTest {
    @Test
    fun rowsHaveHeaderWidthAndEmptyMissingValues() {
        val w = StringWriter()
        val c = SessionCsv(w)
        c.est(12.3456, 2, 20.123456789, 78.5, 500.0, 1.0, 2.0, 3.0, 4.0, 5.0, 90.0, 6.5, 1.0, 0.5, 2.0, true)
        c.fix(13.0, 20.1, 78.6, 501.0, 4.0, Double.NaN, Double.NaN, true, 12.25)
        c.flush()
        val lines = w.toString().trimEnd('\n').split('\n')
        assertTrue(lines[0].startsWith("#") && lines[0].contains("not ground truth"))
        assertEquals(SessionCsv.HEADER.joinToString(","), lines[1])
        val n = SessionCsv.HEADER.size
        val est = lines[2].split(',')
        val fix = lines[3].split(',')
        assertEquals(n, est.size)
        assertEquals(n, fix.size)
        assertEquals("est", est[0]); assertEquals("12.346", est[1]); assertEquals("2", est[2])
        assertEquals("20.12345679", est[3]); assertEquals("1", est[22]); assertEquals("", est[23])
        assertEquals("fix", fix[0]); assertEquals("", fix[2]); assertEquals("", fix[3])
        assertEquals("20.10000000", fix[16]); assertEquals("", fix[20]); assertEquals("1", fix[22]); assertEquals("12.250", fix[23])
    }
}
