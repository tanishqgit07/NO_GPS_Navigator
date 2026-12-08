package org.abraxas.dr

/**
 * Visual SIMULATION replay: the golden trace is run once through the native engine (the same run as the self-test),
 * sampled every 0.1 s of engine time, then played back on the track view at 1x or 10x. Kept in a process-wide
 * object so playback survives rotation.
 */
class ReplayFrame(val t: Double, val e: Double, val n: Double, val mode: Int, val pEE: Double, val pEN: Double,
                  val pNN: Double, val sigmaH: Double, val headingDeg: Double, val speed: Double,
                  var ml: String = "")

object ReplayPlayback {
    @Volatile var frames: List<ReplayFrame> = emptyList()
    @Volatile var fixes: List<FixPt> = emptyList()
    @Volatile var startWallMs = 0L
    @Volatile var speed = 0.0  // 0 = not playing
    @Volatile var resultText = ""

    /** Collects frames from a state stream (call per IMU sample). */
    class Sampler(private val every: Double = 0.1) {
        val out = ArrayList<ReplayFrame>()
        private var lastMl = ""

        /** ML status line of the latest sample (from nativeGetMl), attached to the next frame. */
        fun acceptMl(ml: DoubleArray) {
            lastMl = MlModel.describe(ml)
            out.lastOrNull()?.ml = lastMl
        }
        private var next = 0.0
        fun accept(st: DoubleArray) {
            val mode = st[EngineLayout.S_MODE].toInt()
            val t = st[EngineLayout.S_T]
            if (mode < 0 || !(t >= next)) return
            next = t + every - 1e-9
            val p = EngineLayout.S_PPOS
            out += ReplayFrame(t, st[EngineLayout.S_PE], st[EngineLayout.S_PE + 1], mode, st[p], st[p + 1], st[p + 4],
                st[EngineLayout.S_SIGMA_H], st[EngineLayout.S_HEADING], Geo.groundSpeed(st[EngineLayout.S_VE], st[EngineLayout.S_VE + 1]), lastMl)
        }
    }

    /** Index of the last frame at or before playback time [t] (binary search), -1 if none. */
    fun indexAt(frames: List<ReplayFrame>, t: Double): Int {
        var lo = 0
        var hi = frames.size - 1
        var ans = -1
        while (lo <= hi) {
            val mid = (lo + hi) ushr 1
            if (frames[mid].t <= t) { ans = mid; lo = mid + 1 } else hi = mid - 1
        }
        return ans
    }
}
