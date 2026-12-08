package org.abraxas.dr

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File

/** The rung-3 golden trace parses (ML rows included), and the ML status line covers every state. */
class MlModelTest {
    private val dir = File(System.getProperty("abraxas.goldenDir") ?: error("abraxas.goldenDir not set"))

    @Test
    fun parsesTheRung3Trace() {
        val t = GoldenTrace.parseRung3 { name -> File(dir, name).readText() }
        assertEquals(3, t.rung)
        val ml = t.ml
        assertNotNull(ml)
        assertTrue(ml!!.isNotEmpty())
        assertTrue(ml.all { it[6] in 0.0..2.0 && it[7] in 0.0..5.0 && it[3] >= it[1] })
        assertTrue(t.mlRel > 0)
        assertTrue(File(dir, "ml/model.abxm").length() > 1000)
        assertNull(GoldenTrace.parse { name -> File(dir, name).readText() }.ml)  // rung-2 trace: no ML rows
    }

    private fun ml(status: Int, model: Int = EngineLayout.MODEL_NONE) = DoubleArray(EngineLayout.N_ML) { Double.NaN }.also {
        it[EngineLayout.M_STATUS] = status.toDouble()
        it[EngineLayout.M_MODEL] = model.toDouble()
        it[EngineLayout.M_N_PRED] = 0.0
        it[EngineLayout.M_N_ACCEPT] = 0.0
        it[EngineLayout.M_N_DOWNWEIGHT] = 0.0
        it[EngineLayout.M_N_REJECT] = 0.0
        it[EngineLayout.M_LAST_DECISION] = -1.0
        it[EngineLayout.M_FEATURES_READY] = 0.0
    }

    @Test
    fun statusLines() {
        assertEquals("ML: off (no model)", MlModel.describe(ml(EngineLayout.ML_OFF_NO_MODEL)))
        assertEquals("ML: off (model refused: checksum mismatch)",
            MlModel.describe(ml(EngineLayout.ML_OFF_NO_MODEL, EngineLayout.MODEL_CHECKSUM)))
        assertEquals("ML: off (rung < 3)", MlModel.describe(ml(EngineLayout.ML_OFF_RUNG)))
        assertTrue(MlModel.describe(ml(EngineLayout.ML_ON, EngineLayout.MODEL_OK)).endsWith("warming up"))
        val on = ml(EngineLayout.ML_ON, EngineLayout.MODEL_OK).also {
            it[EngineLayout.M_N_PRED] = 3.0
            it[EngineLayout.M_N_ACCEPT] = 2.0
            it[EngineLayout.M_N_DOWNWEIGHT] = 1.0
            it[EngineLayout.M_LAST_Q] = 9.0
            it[EngineLayout.M_LAST_Q + 1] = 10.0
            it[EngineLayout.M_LAST_Q + 2] = 11.0
            it[EngineLayout.M_LAST_DECISION] = 0.0
            it[EngineLayout.M_LAST_REASON] = 0.0
        }
        val s = MlModel.describe(on)
        assertTrue(s, s.startsWith("ML: on  3 predictions (2 accept, 1 down-weight, 0 reject)") && s.contains("accept (ok)"))
        assertEquals("no model asset", MlModel.describeModel(EngineLayout.MODEL_NONE, 0))
    }
}
