package org.abraxas.dr

import android.os.Build
import android.util.Log
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Test
import org.junit.runner.RunWith

/** RPL-01 (replay parity on the device ABI), RPL-03, RPL-05 / JNI-06 and the device side of JNI-03/05. */
@RunWith(AndroidJUnit4::class)
class ReplayParityTest {
    private val assets = InstrumentationRegistry.getInstrumentation().targetContext.assets
    private fun read(name: String) = assets.open("replay/$name").bufferedReader().use { it.readText() }

    @Test
    fun rpl01_goldenReplayWithinTolerance() {
        val trace = GoldenTrace.parse(::read)
        val r = ReplayManager().run(trace)
        val abi = Build.SUPPORTED_ABIS.firstOrNull() ?: "?"
        Log.i("AbraxasParity", "ABI $abi\n" + r.summary())
        InstrumentationRegistry.getInstrumentation().sendStatus(0, android.os.Bundle().apply {
            putString("stream", "RPL-01 on $abi\n" + r.summary())
        })
        assertEquals(r.expectedRows, r.comparedRows)
        assertEquals(0, r.modeMismatches)
        assertTrue(r.summary(), r.pass)
    }

    @Test
    fun rpl03_truncatedAssetIsACleanError() {
        try {
            GoldenTrace.parse { name -> if (name == "imu.csv") read(name).substring(0, 1000) else read(name) }
            fail("expected ReplayFormatException")
        } catch (e: ReplayFormatException) {
            assertTrue(e.message!!.contains("imu.csv"))
        }
    }

    @Test
    fun jni06_forcedInternalErrorBecomesIllegalStateException() {
        val h = JniBridge.nativeCreate(EngineLayout.defaultParams())
        assertTrue(h != 0L)
        try {
            JniBridge.nativeForceError(h)
            fail("expected IllegalStateException")
        } catch (e: IllegalStateException) {
            assertTrue(e.message!!.contains("forced error"))
        }
        // the engine is still usable afterwards
        val st = DoubleArray(EngineLayout.N_STATE)
        assertEquals(4, JniBridge.nativeGetState(h, st))  // NotReady: no output yet
        assertEquals(0, JniBridge.nativeDestroy(h))
    }

    @Test
    fun jni03_05_badParamsNullAndDoubleDestroy() {
        assertEquals(0L, JniBridge.nativeCreate(DoubleArray(3)))
        val h = JniBridge.nativeCreate(EngineLayout.defaultParams())
        assertEquals(0, JniBridge.nativeDestroy(h))
        assertEquals(EngineLayout.R_INVALID_HANDLE, JniBridge.nativeDestroy(h))
        assertEquals(EngineLayout.R_INVALID_HANDLE, JniBridge.nativePushImu(0L, 0L, 0.0, 0.0, 9.8, 0.0, 0.0, 0.0))
        assertEquals(EngineLayout.R_INVALID_HANDLE, JniBridge.nativeGetState(h, DoubleArray(EngineLayout.N_STATE)))
        val h2 = JniBridge.nativeCreate(EngineLayout.defaultParams())
        assertEquals(3, JniBridge.nativeGetState(h2, DoubleArray(5)))  // BadInput: wrong array length
        JniBridge.nativeDestroy(h2)
    }
}
