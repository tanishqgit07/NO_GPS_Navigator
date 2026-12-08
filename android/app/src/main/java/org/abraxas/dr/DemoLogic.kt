package org.abraxas.dr

import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.floor
import kotlin.math.hypot
import kotlin.math.log10
import kotlin.math.max
import kotlin.math.min
import kotlin.math.pow
import kotlin.math.sqrt

/** Pure demo helpers (no Android types) so the JVM tests cover them. */

/** Confidence ellipse of a 2x2 horizontal covariance: semi-axes [m] and the major-axis angle [rad] from East, CCW. */
data class Ellipse(val a: Double, val b: Double, val angleRad: Double) {
    companion object {
        /** sqrt of the chi-square(2 dof) 95 % quantile, -2 ln(0.05) = 5.99146. */
        val K95: Double = sqrt(-2.0 * kotlin.math.ln(0.05))

        /** From P_pos (row-major 3x3, ENU) at [off]; null if not finite. [k] scales the 1-sigma axes. */
        fun fromPpos(p: DoubleArray, off: Int, k: Double = K95): Ellipse? =
            fromCov(p[off], p[off + 1], p[off + 4], k)

        fun fromCov(ee: Double, en: Double, nn: Double, k: Double = K95): Ellipse? {
            if (!ee.isFinite() || !en.isFinite() || !nn.isFinite()) return null
            val tr = 0.5 * (ee + nn)
            val d = sqrt(max(0.0, 0.25 * (ee - nn) * (ee - nn) + en * en))
            val l1 = max(0.0, tr + d)
            val l2 = max(0.0, tr - d)
            val ang = 0.5 * atan2(2.0 * en, ee - nn)
            return Ellipse(k * sqrt(l1), k * sqrt(l2), ang)
        }
    }
}

object Geo {
    private const val R_EARTH = 6378137.0

    /** East/North offset [m] from (lat0, lon0) to (lat, lon), local tangent approximation (fine for < a few km). */
    fun enuOffset(lat0: Double, lon0: Double, lat: Double, lon: Double): DoubleArray {
        val dLat = Math.toRadians(lat - lat0)
        var dLonDeg = lon - lon0
        if (dLonDeg > 180) dLonDeg -= 360.0
        if (dLonDeg < -180) dLonDeg += 360.0
        val dLon = Math.toRadians(dLonDeg)
        val cl = cos(Math.toRadians(0.5 * (lat + lat0)))
        return doubleArrayOf(R_EARTH * dLon * cl, R_EARTH * dLat)
    }

    /**
     * Horizontal distance [m] between the DR estimate and a phone fix. The estimate (time [estTs] s) is moved to the
     * fix time [fixTs] with its ENU velocity (gap clamped to +-2 s), because the fix and the latest state are not
     * simultaneous. This is the error versus phone GNSS, not versus ground truth.
     */
    fun errorVsFix(estLat: Double, estLon: Double, ve: Double, vn: Double, estTs: Double, fixLat: Double, fixLon: Double, fixTs: Double): Double {
        if (!estLat.isFinite() || !estLon.isFinite() || !fixLat.isFinite() || !fixLon.isFinite()) return Double.NaN
        val gap = (fixTs - estTs).let { if (it.isFinite()) min(2.0, max(-2.0, it)) else 0.0 }
        val d = enuOffset(estLat, estLon, fixLat, fixLon)
        val e = d[0] - (if (ve.isFinite()) ve * gap else 0.0)
        val n = d[1] - (if (vn.isFinite()) vn * gap else 0.0)
        return hypot(e, n)
    }

    /** Speed [m/s] over ground from the ENU velocity. */
    fun groundSpeed(ve: Double, vn: Double) = hypot(ve, vn)

    /** Largest "nice" length (1, 2 or 5 x 10^k) not above [maxM]. */
    fun niceScale(maxM: Double): Double {
        if (!(maxM > 0)) return 1.0
        val p = 10.0.pow(floor(log10(maxM)))
        val f = maxM / p
        return p * when {
            f >= 5 -> 5.0
            f >= 2 -> 2.0
            else -> 1.0
        }
    }

    fun headingDeg(ve: Double, vn: Double): Double {
        val h = Math.toDegrees(atan2(ve, vn))
        return if (h < 0) h + 360.0 else h
    }

}

/** Time spent in the current GNSS-DENIED (DR) stretch, on the engine clock. */
class DrClock {
    private var start = Double.NaN

    /** Returns seconds in DR (0 when not in DR). */
    fun update(t: Double, mode: Int): Double {
        if (mode != MODE_DENIED) {
            start = Double.NaN
            return 0.0
        }
        if (start.isNaN()) start = t
        return max(0.0, t - start)
    }

    companion object {
        const val MODE_DENIED = 2
    }
}

/**
 * "Simulate GNSS blackout": phone fixes keep arriving but are withheld from the engine while [withhold] is on.
 * Each withheld fix is compared with the DR estimate and the error is recorded per blackout window.
 */
class BlackoutGate {
    data class Window(val startS: Double, var endS: Double, var n: Int = 0, var lastErrM: Double = Double.NaN, var maxErrM: Double = Double.NaN)

    @Volatile var withhold = false
    val windows = ArrayList<Window>()
    private var open: Window? = null

    /** Called for every phone fix at time [tS] [s]; returns true if it may go to the engine. */
    fun onFix(tS: Double): Boolean {
        if (!withhold) {
            open?.let { it.endS = max(it.endS, tS) }
            open = null
            return true
        }
        val w = open ?: Window(tS, tS).also { windows.add(it); open = it }
        w.endS = tS
        return false
    }

    /** Record the error of a withheld fix (call after [onFix] returned false). */
    fun recordError(errM: Double) {
        val w = open ?: return
        if (!errM.isFinite()) return
        w.n++
        w.lastErrM = errM
        w.maxErrM = if (w.maxErrM.isNaN()) errM else max(w.maxErrM, errM)
    }

    fun current(): Window? = open

    fun reset() {
        windows.clear()
        open = null
        withhold = false
    }
    fun last(): Window? = windows.lastOrNull()
}

/** One drawn sample of the estimated track (ENU metres). */
data class TrackPt(val t: Double, val e: Double, val n: Double, val mode: Int)

/** One phone (or simulated) GNSS fix in the engine's ENU frame; [withheld] = not given to the engine. */
data class FixPt(val t: Double, val e: Double, val n: Double, val withheld: Boolean)
