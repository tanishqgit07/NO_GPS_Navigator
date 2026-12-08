package org.abraxas.dr

import java.io.Writer
import java.util.Locale

/**
 * LIVE session log: one "est" row per published engine state (5 Hz) and one "fix" row per phone GNSS fix.
 * Times are seconds on the elapsedRealtime clock; empty cells are missing values. err_vs_phone_m is filled only for
 * withheld fixes and is the error versus phone GNSS, not ground truth.
 */
class SessionCsv(private val out: Writer) {
    init {
        out.write("# Abraxas DR LIVE session. Reference is phone GNSS, not ground truth.\n")
        out.write(HEADER.joinToString(",") + "\n")
    }

    fun est(tS: Double, mode: Int, lat: Double, lon: Double, h: Double, e: Double, n: Double, u: Double,
            ve: Double, vn: Double, headingDeg: Double, sigmaH: Double, pEE: Double, pEN: Double, pNN: Double, blackout: Boolean) {
        row("est", tS, mode.toString(), lat, lon, h, e, n, u, ve, vn, headingDeg, sigmaH, pEE, pEN, pNN,
            Double.NaN, Double.NaN, Double.NaN, Double.NaN, Double.NaN, Double.NaN, if (blackout) "1" else "0", Double.NaN)
    }

    fun fix(tS: Double, lat: Double, lon: Double, alt: Double, accH: Double, speed: Double, bearing: Double, withheld: Boolean, errM: Double) {
        row("fix", tS, "", Double.NaN, Double.NaN, Double.NaN, Double.NaN, Double.NaN, Double.NaN, Double.NaN, Double.NaN,
            Double.NaN, Double.NaN, Double.NaN, Double.NaN, Double.NaN, lat, lon, alt, accH, speed, bearing, if (withheld) "1" else "0", errM)
    }

    private fun row(kind: String, tS: Double, mode: String, vararg rest: Any) {
        val sb = StringBuilder(kind).append(',').append(num(tS, 3)).append(',').append(mode)
        for ((i, v) in rest.withIndex()) {
            sb.append(',')
            when (v) {
                is Double -> sb.append(num(v, if (i <= 1 || i in 13..14) 8 else 3))
                else -> sb.append(v)
            }
        }
        out.write(sb.append('\n').toString())
    }

    fun flush() = out.flush()
    fun close() = out.close()

    companion object {
        val HEADER = listOf(
            "kind", "t_s", "mode", "lat", "lon", "h", "e", "n", "u", "ve", "vn", "heading_deg", "sigma_h_m",
            "p_ee", "p_en", "p_nn", "gnss_lat", "gnss_lon", "gnss_alt", "gnss_acc_h", "gnss_speed", "gnss_bearing",
            "blackout", "err_vs_phone_m",
        )

        fun num(v: Double, decimals: Int): String = if (v.isFinite()) String.format(Locale.ROOT, "%.${decimals}f", v) else ""
    }
}
