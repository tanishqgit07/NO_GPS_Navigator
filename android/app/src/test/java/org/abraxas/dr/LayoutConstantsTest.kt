package org.abraxas.dr

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File

/** AND-03: every `inline constexpr int` in namespace abraxas::layout (engine.hpp) equals the Kotlin constant. */
class LayoutConstantsTest {
    private fun headerConstants(): Map<String, Int> {
        val path = System.getProperty("abraxas.engineHeader") ?: error("abraxas.engineHeader not set")
        val text = File(path).readText()
        val start = text.indexOf("namespace layout {")
        val end = text.indexOf("}  // namespace layout")
        assertTrue("layout namespace not found", start >= 0 && end > start)
        val re = Regex("""inline constexpr int (\w+) = (-?\d+);""")
        return re.findAll(text.substring(start, end)).associate { it.groupValues[1] to it.groupValues[2].toInt() }
    }

    @Test
    fun kotlinConstantsMirrorTheHeader() {
        val header = headerConstants()
        assertTrue(header.size >= 40)
        val kotlin = EngineLayout::class.java.declaredFields
            .filter { java.lang.reflect.Modifier.isStatic(it.modifiers) && it.type == Int::class.javaPrimitiveType }
            .associate { it.name to it.getInt(null) }
        for ((name, value) in header) assertEquals("constant $name", value, kotlin[name])
        for ((name, value) in kotlin) assertEquals("Kotlin-only constant $name", value, header[name])
    }

    @Test
    fun defaultParamsHaveTheDocumentedShape() {
        val p = EngineLayout.defaultParams()
        assertEquals(EngineLayout.N_PARAMS, p.size)
        assertEquals(EngineLayout.PARAMS_VERSION.toDouble(), p[EngineLayout.P_VERSION], 0.0)
        assertEquals(3.0, p[EngineLayout.P_RUNG], 0.0)  // rung 3: ML speed when a model is loaded, else rung 2
        assertEquals(0.0, p[EngineLayout.P_ML_OFF], 0.0)
    }
}
