package org.abraxas.dr

/**
 * Merges the separate accelerometer and gyroscope event streams onto one uniform grid (t0 + k * period), by linear
 * interpolation between the samples that bracket each grid time. The engine (like the Python navigator) integrates
 * with a fixed dt = 1/fs, so it must receive samples on exactly that grid. A gap longer than [maxGapNs] in either
 * stream restarts the grid (and is counted), because interpolating across it would invent motion.
 */
class ImuResampler(
    private val periodNs: Long = 10_000_000L,
    private val maxGapNs: Long = 200_000_000L,
    private val emit: (tNs: Long, ax: Double, ay: Double, az: Double, gx: Double, gy: Double, gz: Double) -> Unit,
) {
    private class Stream {
        val t = LongArray(64)
        val v = Array(64) { DoubleArray(3) }
        var n = 0
        fun add(tNs: Long, x: Double, y: Double, z: Double): Boolean {
            if (n > 0 && tNs <= t[n - 1]) return false  // out of order or duplicate: dropped
            if (n == t.size) drop(1)
            t[n] = tNs
            v[n][0] = x; v[n][1] = y; v[n][2] = z
            n++
            return true
        }
        fun drop(k: Int) {
            for (i in k until n) {
                t[i - k] = t[i]
                v[i - k][0] = v[i][0]; v[i - k][1] = v[i][1]; v[i - k][2] = v[i][2]
            }
            n -= k
        }
        /** Index i with t[i] <= tg < t[i+1], or -1. */
        fun bracket(tg: Long): Int {
            for (i in 0 until n - 1) if (t[i] <= tg && tg <= t[i + 1]) return i
            return -1
        }
        fun interp(i: Int, tg: Long, out: DoubleArray) {
            val span = (t[i + 1] - t[i]).toDouble()
            val a = if (span > 0) (tg - t[i]).toDouble() / span else 0.0
            for (j in 0..2) out[j] = v[i][j] + a * (v[i + 1][j] - v[i][j])
        }
    }

    private val acc = Stream()
    private val gyr = Stream()
    private var t0 = Long.MIN_VALUE
    private var k = 0L
    private val a = DoubleArray(3)
    private val g = DoubleArray(3)
    var emitted = 0L
        private set
    var gaps = 0L
        private set
    var dropped = 0L
        private set

    fun pushAccel(tNs: Long, x: Double, y: Double, z: Double) {
        if (!acc.add(tNs, x, y, z)) dropped++
        pump()
    }

    fun pushGyro(tNs: Long, x: Double, y: Double, z: Double) {
        if (!gyr.add(tNs, x, y, z)) dropped++
        pump()
    }

    private fun pump() {
        if (acc.n < 2 || gyr.n < 2) return
        if (acc.t[acc.n - 1] - acc.t[acc.n - 2] > maxGapNs || gyr.t[gyr.n - 1] - gyr.t[gyr.n - 2] > maxGapNs) {
            if (t0 != Long.MIN_VALUE) gaps++
            acc.drop(acc.n - 1)
            gyr.drop(gyr.n - 1)
            t0 = Long.MIN_VALUE
            return
        }
        if (t0 == Long.MIN_VALUE) {
            t0 = maxOf(acc.t[0], gyr.t[0])
            k = 0
        }
        while (true) {
            val tg = t0 + k * periodNs
            val ia = acc.bracket(tg)
            val ig = gyr.bracket(tg)
            if (ia < 0 || ig < 0) {
                // grid time older than the buffers (cannot happen after a reset) or not yet bracketed
                if (tg < acc.t[0] || tg < gyr.t[0]) k++ else break
                continue
            }
            acc.interp(ia, tg, a)
            gyr.interp(ig, tg, g)
            emit(tg, a[0], a[1], a[2], g[0], g[1], g[2])
            emitted++
            k++
            // keep one sample at or before the next grid time
            val next = t0 + k * periodNs
            while (acc.n > 2 && acc.t[1] <= next) acc.drop(1)
            while (gyr.n > 2 && gyr.t[1] <= next) gyr.drop(1)
        }
    }
}
