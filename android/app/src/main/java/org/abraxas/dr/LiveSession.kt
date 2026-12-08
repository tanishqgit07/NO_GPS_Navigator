package org.abraxas.dr

import java.io.File

/**
 * Per-process LIVE session state shared by [SensorService] (writer, sensor thread) and [MainActivity] (reader, UI
 * thread). It lives outside the Activity so the track survives rotation; after process death the service is gone
 * too and the CSV on disk is what remains.
 */
object LiveSession {
    private const val MAX_TRACK = 20_000
    private val lock = Any()
    private val track = ArrayList<TrackPt>()
    private val fixes = ArrayList<FixPt>()
    val gate = BlackoutGate()
    private val drClock = DrClock()

    @Volatile var drSeconds = 0.0
    @Volatile var file: File? = null

    fun reset() = synchronized(lock) {
        track.clear(); fixes.clear(); gate.reset(); drSeconds = 0.0
    }

    fun addEstimate(p: TrackPt) = synchronized(lock) {
        drSeconds = drClock.update(p.t, p.mode)
        if (track.isEmpty() || hypotM(track.last(), p) > 0.2 || track.last().mode != p.mode) track.add(p)
        if (track.size > MAX_TRACK) track.subList(0, track.size - MAX_TRACK).clear()
    }

    fun addFix(f: FixPt) = synchronized(lock) {
        fixes.add(f)
        if (fixes.size > MAX_TRACK) fixes.subList(0, fixes.size - MAX_TRACK).clear()
    }

    fun snapshot(): Pair<List<TrackPt>, List<FixPt>> = synchronized(lock) { ArrayList(track) to ArrayList(fixes) }

    fun blackoutWindows(): List<BlackoutGate.Window> = synchronized(lock) { gate.windows.map { it.copy() } }

    private fun hypotM(a: TrackPt, b: TrackPt) = kotlin.math.hypot(a.e - b.e, a.n - b.n)

    /** Runs [f] under the session lock (gate updates from the sensor thread). */
    fun <T> locked(f: () -> T): T = synchronized(lock) { f() }
}
