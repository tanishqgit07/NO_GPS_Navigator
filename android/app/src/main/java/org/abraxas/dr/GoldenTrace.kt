package org.abraxas.dr

/** A malformed or truncated replay asset (RPL-03): reported as a clean message, never a crash. */
class ReplayFormatException(message: String) : Exception(message)

/**
 * The golden replay trace written by `python -m abraxas export-golden` (tests/golden, packaged as assets/replay/).
 * Values are hex floats (java.lang.Double.parseDouble reads them exactly); "nan"/"inf" are handled here.
 * The rung-3 trace (tests/golden/ml, assets/replay/ml/) adds `ml.csv`: every ML prediction and its gate decision.
 */
class GoldenTrace(
    val dt: Double,
    val imuRateHz: Double,
    val rung: Int,
    val anchor: DoubleArray,
    val stateRel: Double,
    val pRel: Double,
    val atol: Double,
    val imu: DoubleArray,          // 6 per sample: f_x, f_y, f_z, w_x, w_y, w_z
    val gnss: Array<DoubleArray>,  // t, e, n, u, acc_h, acc_v, speed, course_deg
    val records: Array<IntArray>,  // tick, mode, stationary, nhc_on, mount_ok, has_output
    val recordT: DoubleArray,
    val states: Array<DoubleArray>, // tick, then 53 values (see abraxas/io/golden.py)
    val ml: Array<DoubleArray>? = null, // t, q10, q50, q90, sigma, nis, decision code, reason code (rung 3 only)
    val mlRel: Double = stateRel,
) {
    val nImu: Int get() = imu.size / 6

    companion object {
        const val STATE_COLS = 54
        private val DECISIONS = listOf("accept", "downweight", "reject")
        private val REASONS = listOf("ok", "version", "nan", "spread", "nis", "mount")

        fun hex(s: String, where: String): Double = when (s) {
            "nan" -> Double.NaN
            "inf" -> Double.POSITIVE_INFINITY
            "-inf" -> Double.NEGATIVE_INFINITY
            else -> s.toDoubleOrNull() ?: throw ReplayFormatException("$where: cannot parse number '$s'")
        }

        private fun lines(text: String): List<String> =
            text.split('\n').map { it.trimEnd('\r') }.filter { it.isNotEmpty() && !it.startsWith("#") }

        private fun jsonValue(json: String, key: String): String {
            val m = Regex("\"" + Regex.escape(key) + "\"\\s*:\\s*(\"[^\"]*\"|\\[[^\\]]*\\]|[^,}\\n]+)").find(json)
                ?: throw ReplayFormatException("manifest.json: missing \"$key\"")
            return m.groupValues[1].trim()
        }

        private fun jsonNum(json: String, key: String): Double =
            jsonValue(json, key).trim('"').toDoubleOrNull() ?: throw ReplayFormatException("manifest.json: bad \"$key\"")

        /** The rung-3 trace: inputs from the replay directory, everything else from its ml/ subdirectory. */
        fun parseRung3(read: (String) -> String): GoldenTrace =
            parse { name -> if (name == "imu.csv" || name == "gnss.csv") read(name) else read("ml/$name") }

        /** [read] returns the text of a file in the replay directory (throws if missing). */
        fun parse(read: (String) -> String): GoldenTrace {
            val man = try { read("manifest.json") } catch (e: Exception) {
                throw ReplayFormatException("manifest.json: ${e.message}")
            }
            val dt = hex(jsonValue(man, "dt").trim('"'), "manifest.json dt")
            val anchorStr = jsonValue(man, "anchor_lat_lon_h").trim('[', ']').split(',').map { it.trim().trim('"') }
            if (anchorStr.size != 3) throw ReplayFormatException("manifest.json: anchor must have 3 values")
            val anchor = DoubleArray(3) { hex(anchorStr[it], "manifest.json anchor") }
            val nImuExpected = jsonNum(man, "n_imu").toInt()

            val imuLines = lines(read("imu.csv"))
            if (imuLines.size != nImuExpected)
                throw ReplayFormatException("imu.csv has ${imuLines.size} samples, manifest says $nImuExpected (truncated?)")
            val imu = DoubleArray(imuLines.size * 6)
            imuLines.forEachIndexed { i, l ->
                val c = l.split(',')
                if (c.size != 6) throw ReplayFormatException("imu.csv sample $i: expected 6 values, got ${c.size}")
                for (j in 0..5) imu[i * 6 + j] = hex(c[j], "imu.csv sample $i")
            }
            val gnss = lines(read("gnss.csv")).mapIndexed { i, l ->
                val c = l.split(',')
                if (c.size != 8) throw ReplayFormatException("gnss.csv fix $i: expected 8 values, got ${c.size}")
                DoubleArray(8) { hex(c[it], "gnss.csv fix $i") }
            }.toTypedArray()
            val recLines = lines(read("records.csv"))
            val recordT = DoubleArray(recLines.size)
            val records = recLines.mapIndexed { i, l ->
                val c = l.split(',')
                if (c.size != 7) throw ReplayFormatException("records.csv row $i: expected 7 values, got ${c.size}")
                recordT[i] = hex(c[1], "records.csv row $i")
                intArrayOf(c[0].toInt(), c[2].toInt(), c[3].toInt(), c[4].toInt(), c[5].toInt(), c[6].toInt())
            }.toTypedArray()
            val states = lines(read("states.csv")).mapIndexed { i, l ->
                val c = l.split(',')
                if (c.size != STATE_COLS) throw ReplayFormatException("states.csv row $i: expected $STATE_COLS values, got ${c.size}")
                DoubleArray(STATE_COLS) { if (it == 0) c[0].toDouble() else hex(c[it], "states.csv row $i") }
            }.toTypedArray()
            val mlText = try { read("ml.csv") } catch (e: Exception) { null }  // only the rung-3 trace has it
            val ml = mlText?.let { txt ->
                lines(txt).mapIndexed { i, l ->
                    val c = l.split(',')
                    if (c.size != 8) throw ReplayFormatException("ml.csv row $i: expected 8 values, got ${c.size}")
                    val d = DECISIONS.indexOf(c[6])
                    val r = REASONS.indexOf(c[7])
                    if (d < 0 || r < 0) throw ReplayFormatException("ml.csv row $i: unknown decision '${c[6]}/${c[7]}'")
                    DoubleArray(8) { if (it < 6) hex(c[it], "ml.csv row $i") else if (it == 6) d.toDouble() else r.toDouble() }
                }.toTypedArray()
            }
            val stateRel = jsonNum(man, "state_rel")
            return GoldenTrace(
                dt = dt, imuRateHz = jsonNum(man, "imu_rate_hz"), rung = jsonNum(man, "rung").toInt(), anchor = anchor,
                stateRel = stateRel, pRel = jsonNum(man, "P_rel"), atol = jsonNum(man, "atol"),
                imu = imu, gnss = gnss, records = records, recordT = recordT, states = states,
                ml = ml, mlRel = if (ml != null) jsonNum(man, "ml_q_rel") else stateRel,
            )
        }
    }
}
