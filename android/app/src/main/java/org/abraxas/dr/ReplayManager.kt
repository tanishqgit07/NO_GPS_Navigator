package org.abraxas.dr

import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min

/** The engine calls the replay needs; [Native] is the real JNI library (an interface so the JVM tests can fake it). */
interface ReplayApi {
    fun create(params: DoubleArray): Long
    fun pushImuSec(h: Long, t: Double, f: DoubleArray, off: Int): Int
    fun pushGnssEnu(h: Long, fix: DoubleArray): Int
    fun finish(h: Long): Int
    fun getState(h: Long, out: DoubleArray): Int
    fun destroy(h: Long): Int
    fun setModel(h: Long, bytes: ByteArray?): Int = EngineLayout.MODEL_NONE
    fun getMl(h: Long, out: DoubleArray): Int = EngineLayout.R_INVALID_HANDLE

    object Native : ReplayApi {
        override fun create(params: DoubleArray) = JniBridge.nativeCreate(params)
        override fun pushImuSec(h: Long, t: Double, f: DoubleArray, off: Int) =
            JniBridge.nativePushImuSec(h, t, f[off], f[off + 1], f[off + 2], f[off + 3], f[off + 4], f[off + 5])
        override fun pushGnssEnu(h: Long, fix: DoubleArray) =
            JniBridge.nativePushGnssEnu(h, fix[0], fix[1], fix[2], fix[3], fix[4], fix[5], fix[6], fix[7])
        override fun finish(h: Long) = JniBridge.nativeFinish(h)
        override fun getState(h: Long, out: DoubleArray) = JniBridge.nativeGetState(h, out)
        override fun destroy(h: Long) = JniBridge.nativeDestroy(h)
        override fun setModel(h: Long, bytes: ByteArray?) = JniBridge.nativeSetModel(h, bytes)
        override fun getMl(h: Long, out: DoubleArray) = JniBridge.nativeGetMl(h, out)
    }
}

/** Measured parity of one group of quantities. */
class ParityGroup(val name: String) {
    var maxAbs = 0.0
    var maxRel = 0.0
    var n = 0
    var fails = 0

    fun add(c: Double, py: Double, rtol: Double, atol: Double, angleDeg: Boolean = false) {
        n++
        if (c.isNaN() || py.isNaN()) {
            if (c.isNaN() != py.isNaN()) fails++
            return
        }
        var d = abs(c - py)
        if (angleDeg) d = min(d, 360.0 - d)
        val m = max(abs(c), abs(py))
        maxAbs = max(maxAbs, d)
        if (m > 0) maxRel = max(maxRel, d / m)
        if (!(d <= rtol * m + atol)) fails++
    }

    override fun toString() = "%-14s max|d| %.2e rel %.2e n=%d fail=%d".format(name, maxAbs, maxRel, n, fails)
}

class ReplayResult(
    val pass: Boolean,
    val groups: List<ParityGroup>,
    val comparedRows: Int,
    val expectedRows: Int,
    val modeMismatches: Int,
    val badStatus: Int,
    val elapsedMs: Long,
    val finalState: DoubleArray,
    val mlCompared: Int = 0,
    val mlExpected: Int = 0,
    val mlMismatches: Int = 0,
) {
    fun summary(): String = buildString {
        append(if (pass) "PASS" else "FAIL")
        append("  rows %d/%d  mode mismatches %d  bad status %d  %d ms\n".format(comparedRows, expectedRows, modeMismatches, badStatus, elapsedMs))
        if (mlExpected > 0) append("  ML predictions %d/%d  decision mismatches %d\n".format(mlCompared, mlExpected, mlMismatches))
        groups.forEach { append(it).append('\n') }
    }
}

/**
 * Streams the golden trace through the native engine in the same event order as the Python reference (fixes with
 * t_fix < t_k before IMU sample k, one sample per call) and compares every 1 Hz checkpoint (PAR-03 on the device).
 * For the rung-3 trace pass its golden [model] (ABXM bytes); every ML prediction and gate decision is compared too.
 * Call from a background thread: it parses ~0.7 MB and makes ~16 000 JNI calls.
 */
class ReplayManager(private val api: ReplayApi = ReplayApi.Native, private val model: ByteArray? = null) {
    /** [onState] (optional) sees the state array after every IMU sample, read-only; used by the visual replay. */
    fun run(trace: GoldenTrace, progress: (Int) -> Unit = {}, onState: ((DoubleArray) -> Unit)? = null,
            onMl: ((DoubleArray) -> Unit)? = null): ReplayResult {
        val mlView = DoubleArray(EngineLayout.N_ML)
        val t0 = System.nanoTime()
        val params = EngineLayout.defaultParams(trace.imuRateHz).also {
            it[EngineLayout.P_RUNG] = trace.rung.toDouble()
            it[EngineLayout.P_ANCHOR_MODE] = 1.0
            it[EngineLayout.P_LAT0] = trace.anchor[0]
            it[EngineLayout.P_LON0] = trace.anchor[1]
            it[EngineLayout.P_H0] = trace.anchor[2]
        }
        val h = api.create(params)
        if (h == 0L) throw ReplayFormatException("native engine refused the replay parameters")
        if (trace.ml != null) {
            val st = api.setModel(h, model)
            if (st != EngineLayout.MODEL_OK) {
                api.destroy(h)
                throw ReplayFormatException("rung-3 replay: golden model ${EngineLayout.MODEL_NAMES[st] ?: "status $st"}")
            }
        }
        val expectedByT = HashMap<Double, DoubleArray>()
        for (row in trace.states) expectedByT[row[1]] = row
        val recordByT = HashMap<Double, IntArray>()
        trace.records.forEachIndexed { i, r -> recordByT[trace.recordT[i]] = r }
        val expectedRows = trace.states.count { row -> recordByT[row[1]]?.get(5) == 1 }

        val gLl = ParityGroup("lat/lon")
        val gH = ParityGroup("height")
        val gPv = ParityGroup("p,v")
        val gHd = ParityGroup("heading")
        val gP = ParityGroup("P_pos")
        val gB = ParityGroup("ba,bg")
        val st = DoubleArray(EngineLayout.N_STATE)
        var lastRecords = -1.0
        var compared = 0
        var modeMismatch = 0
        var bad = 0
        val compared_t = HashSet<Double>()
        val gMl = ParityGroup("ML q,sigma,nis")
        val ml = DoubleArray(EngineLayout.N_ML)
        var mlCompared = 0
        var mlMismatch = 0

        fun checkMl() {
            val exp = trace.ml ?: return
            if (api.getMl(h, ml) != 0) { bad++; return }
            val n = ml[EngineLayout.M_N_PRED].toInt()
            if (n == mlCompared) return
            if (n != mlCompared + 1 || n > exp.size) { mlMismatch++; mlCompared = n; return }
            val e = exp[n - 1]
            if (ml[EngineLayout.M_LAST_T] != e[0] || ml[EngineLayout.M_LAST_DECISION] != e[6] || ml[EngineLayout.M_LAST_REASON] != e[7]) mlMismatch++
            for (j in 0..2) gMl.add(ml[EngineLayout.M_LAST_Q + j], e[1 + j], trace.mlRel, trace.atol)
            gMl.add(ml[EngineLayout.M_LAST_SIGMA], e[4], trace.mlRel, trace.atol)
            gMl.add(ml[EngineLayout.M_LAST_NIS], e[5], trace.mlRel, trace.atol)
            mlCompared = n
        }

        fun check() {
            checkMl()
            api.getState(h, st)
            onState?.invoke(st)
            if (onMl != null && api.getMl(h, mlView) == 0) onMl(mlView)  // read-only, for the visual replay
            val rec = st[EngineLayout.S_RECORDS]
            if (rec == lastRecords) return
            lastRecords = rec
            val t = st[EngineLayout.S_T]
            val exp = expectedByT[t] ?: return
            if (!compared_t.add(t)) return
            compared++
            val r = recordByT[t]
            if (r == null || r[1] != st[EngineLayout.S_MODE].toInt()) modeMismatch++
            val rx = trace.stateRel
            val rp = trace.pRel
            val a = trace.atol
            gLl.add(st[EngineLayout.S_LAT], exp[2], rx, a)
            gLl.add(st[EngineLayout.S_LON], exp[3], rx, a)
            gH.add(st[EngineLayout.S_H], exp[4], rx, a)
            for (j in 0..2) {
                gPv.add(st[EngineLayout.S_PE + j], exp[5 + j], rx, a)
                gPv.add(st[EngineLayout.S_VE + j], exp[8 + j], rx, a)
            }
            gHd.add(st[EngineLayout.S_HEADING], exp[11], rx, a, angleDeg = true)
            gP.add(st[EngineLayout.S_PPOS + 1], exp[12], rp, a)
            gP.add(st[EngineLayout.S_PPOS + 2], exp[13], rp, a)
            gP.add(st[EngineLayout.S_PPOS + 5], exp[14], rp, a)
            if (!exp[15].isNaN()) {  // filter running: P diagonal and biases are exposed through the state array
                for (j in 0..2) {
                    gP.add(st[EngineLayout.S_PPOS + 4 * j], exp[34 + j], rp, a)
                    gB.add(st[EngineLayout.S_BA + j], exp[25 + j], rx, a)
                    gB.add(st[EngineLayout.S_BG + j], exp[28 + j], rx, a)
                }
            }
        }

        var fi = 0
        val n = trace.nImu
        for (k in 0 until n) {
            val tk = k.toDouble() * trace.dt  // numpy.arange(n) * dt
            while (fi < trace.gnss.size && trace.gnss[fi][0] < tk) {
                if (api.pushGnssEnu(h, trace.gnss[fi]) != 0) bad++
                fi++
            }
            if (api.pushImuSec(h, tk, trace.imu, k * 6) != 0) bad++
            check()
            if (k % 500 == 0) progress(100 * k / n)
        }
        while (fi < trace.gnss.size) api.pushGnssEnu(h, trace.gnss[fi++])
        api.finish(h)
        check()
        api.getState(h, st)
        api.destroy(h)
        val groups = if (trace.ml != null) listOf(gLl, gH, gPv, gHd, gP, gB, gMl) else listOf(gLl, gH, gPv, gHd, gP, gB)
        val mlExpected = trace.ml?.size ?: 0
        val pass = compared == expectedRows && expectedRows > 0 && modeMismatch == 0 && bad == 0 && groups.all { it.fails == 0 } &&
            mlCompared == mlExpected && mlMismatch == 0
        progress(100)
        return ReplayResult(
            pass, groups, compared, expectedRows, modeMismatch, bad, (System.nanoTime() - t0) / 1_000_000, st.copyOf(),
            mlCompared, mlExpected, mlMismatch,
        )
    }
}
