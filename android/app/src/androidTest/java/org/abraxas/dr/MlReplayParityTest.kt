package org.abraxas.dr

import android.os.Build
import android.util.Log
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith

/**
 * Rung 3 on the device ABI: the golden ML replay (golden model, every ML prediction and gate decision compared with
 * the Python reference), model refusal, and - when the APK carries the production model asset - ML switching on for
 * the default parameters and running on the golden stream (no reference for that model; counts and timing only).
 */
@RunWith(AndroidJUnit4::class)
class MlReplayParityTest {
    private val ctx = InstrumentationRegistry.getInstrumentation().targetContext
    private fun read(name: String) = ctx.assets.open("replay/$name").bufferedReader().use { it.readText() }
    private fun goldenModel() = ctx.assets.open("replay/ml/model.abxm").use { it.readBytes() }
    private fun status(msg: String) = InstrumentationRegistry.getInstrumentation().sendStatus(0, android.os.Bundle().apply {
        putString("stream", msg)
    })

    @Test
    fun rpl01_ml_goldenRung3ReplayWithinTolerance() {
        val trace = GoldenTrace.parseRung3(::read)
        val r = ReplayManager(model = goldenModel()).run(trace)
        val abi = Build.SUPPORTED_ABIS.firstOrNull() ?: "?"
        Log.i("AbraxasParity", "rung 3 ABI $abi\n" + r.summary())
        status("RPL-01 rung 3 on $abi\n" + r.summary())
        assertEquals(r.expectedRows, r.comparedRows)
        assertEquals(trace.ml!!.size, r.mlCompared)
        assertEquals(0, r.mlMismatches)
        assertTrue(r.summary(), r.pass)
    }

    @Test
    fun refusedModelKeepsMlOff() {
        val h = JniBridge.nativeCreate(EngineLayout.defaultParams())
        assertTrue(h != 0L)
        val bad = goldenModel().also { it[it.size / 2] = (it[it.size / 2].toInt() xor 1).toByte() }
        assertEquals(EngineLayout.MODEL_CHECKSUM, JniBridge.nativeSetModel(h, bad))
        val m = DoubleArray(EngineLayout.N_ML)
        assertEquals(0, JniBridge.nativeGetMl(h, m))
        assertEquals(EngineLayout.ML_OFF_NO_MODEL.toDouble(), m[EngineLayout.M_STATUS], 0.0)
        assertEquals(EngineLayout.MODEL_OK, JniBridge.nativeSetModel(h, goldenModel()))
        assertEquals(0, JniBridge.nativeGetMl(h, m))
        assertEquals(EngineLayout.ML_ON.toDouble(), m[EngineLayout.M_STATUS], 0.0)
        assertEquals(3, JniBridge.nativeGetMl(h, DoubleArray(2)))  // BadInput: wrong length
        assertEquals(0, JniBridge.nativeDestroy(h))
        assertEquals(EngineLayout.R_INVALID_HANDLE, JniBridge.nativeGetMl(h, m))
    }

    @Test
    fun productionModelAssetSwitchesMlOnWhenPackaged() {
        val st = MlModel.ensureLoaded(ctx)
        val packaged = MlModel.assetBytes > 0
        status("production model asset: ${MlModel.describeModel(st, MlModel.assetBytes)}")
        val h = JniBridge.nativeCreate(EngineLayout.defaultParams())
        val m = DoubleArray(EngineLayout.N_ML)
        JniBridge.nativeGetMl(h, m)
        JniBridge.nativeDestroy(h)
        if (!packaged) {
            assertEquals(EngineLayout.ML_OFF_NO_MODEL.toDouble(), m[EngineLayout.M_STATUS], 0.0)
            return
        }
        assertEquals(EngineLayout.MODEL_OK, st)
        assertEquals(EngineLayout.ML_ON.toDouble(), m[EngineLayout.M_STATUS], 0.0)
        // the golden stream through rung 3 with the production model (SIMULATION; no Python reference for this model)
        val trace = GoldenTrace.parse(::read)
        val params = EngineLayout.defaultParams(trace.imuRateHz).also {
            it[EngineLayout.P_ANCHOR_MODE] = 1.0
            it[EngineLayout.P_LAT0] = trace.anchor[0]
            it[EngineLayout.P_LON0] = trace.anchor[1]
            it[EngineLayout.P_H0] = trace.anchor[2]
        }
        val e = JniBridge.nativeCreate(params)
        var fi = 0
        var bad = 0
        val t0 = System.nanoTime()
        for (k in 0 until trace.nImu) {
            val tk = k.toDouble() * trace.dt
            while (fi < trace.gnss.size && trace.gnss[fi][0] < tk) {
                val g = trace.gnss[fi++]
                JniBridge.nativePushGnssEnu(e, g[0], g[1], g[2], g[3], g[4], g[5], g[6], g[7])
            }
            val o = k * 6
            if (JniBridge.nativePushImuSec(e, tk, trace.imu[o], trace.imu[o + 1], trace.imu[o + 2], trace.imu[o + 3], trace.imu[o + 4], trace.imu[o + 5]) != 0) bad++
        }
        JniBridge.nativeFinish(e)
        val ms = (System.nanoTime() - t0) / 1e6
        JniBridge.nativeGetMl(e, m)
        JniBridge.nativeDestroy(e)
        val line = "rung 3, production model, golden stream (SIMULATION): ${MlModel.describe(m)}; %.0f ms for %d samples".format(ms, trace.nImu)
        Log.i("AbraxasParity", line)
        status(line)
        assertEquals(0, bad)
        assertTrue(m[EngineLayout.M_N_PRED] >= 20)
        assertEquals(m[EngineLayout.M_N_PRED], m[EngineLayout.M_N_ACCEPT] + m[EngineLayout.M_N_DOWNWEIGHT] + m[EngineLayout.M_N_REJECT], 0.0)
    }
}
