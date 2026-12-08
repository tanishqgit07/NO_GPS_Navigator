package org.abraxas.dr

import android.Manifest
import android.app.Activity
import android.content.Intent
import android.content.pm.PackageManager
import android.os.Build
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.content.ClipData
import android.graphics.Color
import android.net.Uri
import android.os.SystemClock
import android.text.SpannableString
import android.text.style.ForegroundColorSpan
import android.text.style.RelativeSizeSpan
import android.view.View
import android.view.WindowManager
import android.widget.Button
import android.widget.TextView
import android.widget.Toast
import android.widget.ToggleButton
import java.util.concurrent.Executors

class MainActivity : Activity() {
    private val ui = Handler(Looper.getMainLooper())
    private val worker = Executors.newSingleThreadExecutor()
    private lateinit var txtReplay: TextView
    private lateinit var txtLive: TextView
    private lateinit var txtBadge: TextView
    private lateinit var txtSource: TextView
    private lateinit var txtErr: TextView
    private lateinit var txtMl: TextView
    private lateinit var track: TrackView
    private lateinit var rSpeed: TextView
    private lateinit var rHeading: TextView
    private lateinit var rSigma: TextView
    private lateinit var rDr: TextView
    private lateinit var btnBlackout: ToggleButton
    private lateinit var details: View

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)
        txtReplay = findViewById(R.id.txt_replay)
        txtLive = findViewById(R.id.txt_live)
        txtBadge = findViewById(R.id.txt_badge)
        txtSource = findViewById(R.id.txt_source)
        txtErr = findViewById(R.id.txt_err)
        txtMl = findViewById(R.id.txt_ml)
        track = findViewById(R.id.track)
        rSpeed = findViewById(R.id.r_speed)
        rHeading = findViewById(R.id.r_heading)
        rSigma = findViewById(R.id.r_sigma)
        rDr = findViewById(R.id.r_dr)
        btnBlackout = findViewById(R.id.btn_blackout)
        details = findViewById(R.id.scroll_details)
        txtReplay.text = ReplayPlayback.resultText
        findViewById<Button>(R.id.btn_replay).setOnClickListener { runReplay(0.0) }
        findViewById<Button>(R.id.btn_play1).setOnClickListener { runReplay(1.0) }
        findViewById<Button>(R.id.btn_play10).setOnClickListener { runReplay(10.0) }
        findViewById<Button>(R.id.btn_details).setOnClickListener {
            details.visibility = if (details.visibility == View.VISIBLE) View.GONE else View.VISIBLE
        }
        findViewById<Button>(R.id.btn_live_start).setOnClickListener { ReplayPlayback.speed = 0.0; startLive() }
        findViewById<Button>(R.id.btn_live_stop).setOnClickListener { stopService(Intent(this, SensorService::class.java)) }
        findViewById<Button>(R.id.btn_share).setOnClickListener { shareSession() }
        btnBlackout.setOnCheckedChangeListener { _, on -> if (LiveBus.running) LiveSession.gate.withhold = on }
        if (intent?.getBooleanExtra("autorun_selftest", false) == true) runReplay(0.0)
        ui.post(refresh)
    }

    override fun onDestroy() {
        ui.removeCallbacks(refresh)
        worker.shutdown()
        super.onDestroy()
    }

    /** Self-test (speed 0) or visual SIMULATION playback at [speed]x; both run the same engine pass. */
    private fun runReplay(speed: Double) {
        if (speed > 0 && ReplayPlayback.frames.isNotEmpty()) {
            ReplayPlayback.startWallMs = SystemClock.elapsedRealtime()
            ReplayPlayback.speed = speed
            return
        }
        txtReplay.text = "running SIMULATION replay..."
        worker.execute {
            val sampler = ReplayPlayback.Sampler()
            var fixes: List<FixPt> = emptyList()
            val read = { name: String -> assets.open("replay/$name").bufferedReader().use { it.readText() } }
            fun line(label: String, block: () -> String) = try {
                block()
            } catch (e: ReplayFormatException) {
                "$label FAIL: replay asset error: ${e.message}\n"
            } catch (e: Exception) {
                "$label FAIL: ${e.javaClass.simpleName}: ${e.message}\n"
            }
            val r2 = line("rung 2") {
                val trace = GoldenTrace.parse(read)
                fixes = trace.gnss.map { FixPt(it[0], it[1], it[2], false) }
                val r = ReplayManager().run(trace, { p -> ui.post { txtReplay.text = "SIMULATION self-test rung 2... $p %" } })
                val s = r.finalState
                "SIMULATION self-test rung 2: ${r.summary()}final: ${EngineLayout.MODE_NAMES[s[EngineLayout.S_MODE].toInt()]}  t=%.2f s  sigma_h=%.2f m\n"
                    .format(s[EngineLayout.S_T], s[EngineLayout.S_SIGMA_H])
            }
            // rung 3 with the golden fixture model (not the trained model); the playback shows this run
            val r3 = line("rung 3 (ML)") {
                val model = assets.open("replay/ml/model.abxm").use { it.readBytes() }
                val trace = GoldenTrace.parseRung3(read)
                val r = ReplayManager(model = model).run(trace, { p -> ui.post { txtReplay.text = "SIMULATION self-test rung 3 (ML)... $p %" } },
                    sampler::accept, sampler::acceptMl)
                "SIMULATION self-test rung 3 (ML, golden fixture model): ${r.summary()}"
            }
            val text = r2 + r3 + "ABI: ${Build.SUPPORTED_ABIS.firstOrNull() ?: "?"}"
            ui.post {
                txtReplay.text = text
                ReplayPlayback.resultText = text
                if (sampler.out.isNotEmpty()) {
                    ReplayPlayback.frames = sampler.out
                    ReplayPlayback.fixes = fixes
                }
                if (speed > 0 && sampler.out.isNotEmpty()) {
                    ReplayPlayback.startWallMs = SystemClock.elapsedRealtime()
                    ReplayPlayback.speed = speed
                }
            }
        }
    }

    private fun shareSession() {
        val f = LiveSession.file ?: SessionFileProvider.sessionsDir(this).listFiles()?.filter { it.name.endsWith(".csv") }?.maxByOrNull { it.lastModified() }
        if (f == null || !f.isFile) {
            Toast.makeText(this, R.string.no_session, Toast.LENGTH_SHORT).show()
            return
        }
        val uri = Uri.parse("content://${SessionFileProvider.AUTHORITY}/${f.name}")
        val send = Intent(Intent.ACTION_SEND).apply {
            type = "text/csv"
            putExtra(Intent.EXTRA_STREAM, uri)
            putExtra(Intent.EXTRA_SUBJECT, "Abraxas DR LIVE session ${f.name} (reference: phone GNSS, not ground truth)")
            clipData = ClipData.newRawUri(f.name, uri)
            addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
        }
        startActivity(Intent.createChooser(send, getString(R.string.share)))
    }

    private fun startLive() {
        val perms = mutableListOf(Manifest.permission.ACCESS_FINE_LOCATION, Manifest.permission.ACCESS_COARSE_LOCATION)
        if (Build.VERSION.SDK_INT >= 33) perms += Manifest.permission.POST_NOTIFICATIONS
        if (checkSelfPermission(Manifest.permission.ACCESS_FINE_LOCATION) == PackageManager.PERMISSION_GRANTED) {
            if (Build.VERSION.SDK_INT >= 33 && checkSelfPermission(Manifest.permission.POST_NOTIFICATIONS) != PackageManager.PERMISSION_GRANTED) {
                requestPermissions(arrayOf(Manifest.permission.POST_NOTIFICATIONS), REQ_NOTIF_ONLY)
            }
            startForegroundService(Intent(this, SensorService::class.java))
        } else {
            txtLive.text = getString(R.string.perm_rationale)
            requestPermissions(perms.toTypedArray(), REQ_LOCATION)
        }
    }

    override fun onRequestPermissionsResult(requestCode: Int, permissions: Array<out String>, grantResults: IntArray) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults)
        if (requestCode != REQ_LOCATION) return
        if (checkSelfPermission(Manifest.permission.ACCESS_FINE_LOCATION) == PackageManager.PERMISSION_GRANTED) {
            startForegroundService(Intent(this, SensorService::class.java))
        } else {
            txtLive.text = getString(R.string.perm_rationale) + "\n(permission denied: LIVE not started)"
        }
    }

    private val refresh = object : Runnable {
        override fun run() {
            if (LiveBus.running) window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
            else window.clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
            if (ReplayPlayback.speed > 0) drawReplay() else drawLive()
            ui.postDelayed(this, 200)
        }
    }

    private fun setBadge(mode: Int?) {
        val (name, color) = when (mode) {
            0 -> "INIT" to "#8b96a3"
            1 -> "GNSS-AIDED" to "#3fb950"
            2 -> "GNSS-DENIED (DR)" to "#d29922"
            3 -> "RECOVERING" to "#58a6ff"
            else -> getString(R.string.mode_idle) to "#39424d"
        }
        txtBadge.text = name
        txtBadge.setBackgroundColor(Color.parseColor(color))
    }

    private fun setReadouts(speed: Double, heading: Double, sigma: Double, dr: Double) {
        rSpeed.text = readout(if (speed.isFinite()) "%.1f".format(speed * 3.6) else "--", "km/h")
        rHeading.text = readout(if (heading.isFinite() && speed.isFinite()) "%03.0f°".format(heading) else "--", "heading")
        rSigma.text = readout(if (sigma.isFinite()) "%.1f m".format(sigma) else "--", "1σ horizontal")
        rDr.text = readout("%.0f s".format(dr), "time in DR")
    }

    private fun readout(value: String, label: String): CharSequence {
        val sp = SpannableString("$value\n$label")
        sp.setSpan(RelativeSizeSpan(0.5f), value.length + 1, sp.length, 0)
        sp.setSpan(ForegroundColorSpan(Color.parseColor("#8b96a3")), value.length + 1, sp.length, 0)
        return sp
    }

    private fun drawReplay() {
        val frames = ReplayPlayback.frames
        if (frames.isEmpty()) return
        val t = (SystemClock.elapsedRealtime() - ReplayPlayback.startWallMs) / 1000.0 * ReplayPlayback.speed
        val i = ReplayPlayback.indexAt(frames, frames[0].t + t)
        if (i < 0) return
        val f = frames[i]
        if (i == frames.size - 1) ReplayPlayback.speed = 0.0  // finished: the last frame stays until LIVE starts
        txtSource.text = getString(R.string.sim_title) + "  t=%.1f s  %.0fx".format(f.t, ReplayPlayback.speed.coerceAtLeast(0.0))
        setBadge(f.mode)
        var drStart = f.t
        var k = i
        while (k >= 0 && frames[k].mode == DrClock.MODE_DENIED) { drStart = frames[k].t; k-- }
        setReadouts(f.speed, f.headingDeg, f.sigmaH, if (f.mode == DrClock.MODE_DENIED) f.t - drStart else 0.0)
        val pts = frames.subList(0, i + 1).map { TrackPt(it.t, it.e, it.n, it.mode) }
        track.update(pts, ReplayPlayback.fixes.filter { it.t <= f.t }, Ellipse.fromCov(f.pEE, f.pEN, f.pNN), "SIMULATION")
        txtErr.visibility = View.GONE
        txtMl.text = "SIMULATION (fixture model) " + f.ml.ifEmpty { "ML: n/a" }
    }

    private fun drawLive() {
        txtSource.text = getString(R.string.live_title)
        btnBlackout.isEnabled = LiveBus.running
        if (!LiveBus.running && btnBlackout.isChecked) btnBlackout.isChecked = false
        if (LiveBus.running && btnBlackout.isChecked != LiveSession.gate.withhold) btnBlackout.isChecked = LiveSession.gate.withhold
        val s = LiveBus.latest
        if (s == null) {
            setBadge(null)
            setReadouts(Double.NaN, Double.NaN, Double.NaN, 0.0)
            track.update(emptyList(), emptyList(), null, "LIVE (phone GNSS reference)")
            return
        }
        txtLive.text = (if (LiveBus.running) "" else "stopped\n") + format(s)
        val st = s.state
        val mode = st[EngineLayout.S_MODE].toInt()
        setBadge(if (LiveBus.running || mode >= 0) mode else null)
        setReadouts(Geo.groundSpeed(st[EngineLayout.S_VE], st[EngineLayout.S_VE + 1]), st[EngineLayout.S_HEADING],
            st[EngineLayout.S_SIGMA_H], LiveSession.drSeconds)
        val (pts, fixes) = LiveSession.snapshot()
        txtMl.text = "LIVE " + (s.ml?.let { MlModel.describe(it) } ?: "ML: n/a") + "  [model: ${MlModel.describeModel(MlModel.status, MlModel.assetBytes)}]"
        track.update(pts, fixes, if (mode >= 0) Ellipse.fromPpos(st, EngineLayout.S_PPOS) else null,
            if (LiveSession.gate.withhold) "LIVE  GNSS WITHHELD (simulated blackout)" else "LIVE (phone GNSS reference)")
        val w = LiveSession.blackoutWindows().lastOrNull()
        if (w == null) {
            txtErr.visibility = View.GONE
        } else {
            txtErr.visibility = View.VISIBLE
            val on = LiveSession.gate.withhold && LiveSession.gate.current() != null
            txtErr.text = (if (on) "BLACKOUT ON " else "Last blackout ") +
                "%.0f s, %d fixes withheld. Error vs phone GNSS (not ground truth): now %s, max %s".format(
                    w.endS - w.startS, w.n, fmtM(w.lastErrM), fmtM(w.maxErrM))
        }
    }

    private fun fmtM(v: Double) = if (v.isFinite()) "%.1f m".format(v) else "n/a"

    private fun format(s: LiveSnapshot): String {
        val st = s.state
        val d = s.diag
        val mode = EngineLayout.MODE_NAMES[st[EngineLayout.S_MODE].toInt()] ?: "?"
        val bias = s.osGyroBias?.let { "%.5f %.5f %.5f".format(it[0], it[1], it[2]) } ?: "n/a"
        return buildString {
            append("LIVE (reference: phone GNSS, not ground truth)\n")
            append("mode       $mode\n")
            append("t          %.2f s\n".format(st[EngineLayout.S_T]))
            append("lat, lon   %.7f, %.7f\n".format(st[EngineLayout.S_LAT], st[EngineLayout.S_LON]))
            append("h          %.1f m\n".format(st[EngineLayout.S_H]))
            append("ENU        %.1f %.1f %.1f m\n".format(st[EngineLayout.S_PE], st[EngineLayout.S_PE + 1], st[EngineLayout.S_PE + 2]))
            append("v ENU      %.2f %.2f %.2f m/s\n".format(st[EngineLayout.S_VE], st[EngineLayout.S_VE + 1], st[EngineLayout.S_VE + 2]))
            append("heading    %.1f deg\n".format(st[EngineLayout.S_HEADING]))
            append("sigma_h    %.2f m (1-sigma, largest axis)\n".format(st[EngineLayout.S_SIGMA_H]))
            append("b_a        %.4f %.4f %.4f m/s2\n".format(st[EngineLayout.S_BA], st[EngineLayout.S_BA + 1], st[EngineLayout.S_BA + 2]))
            append("b_g        %.5f %.5f %.5f rad/s\n".format(st[EngineLayout.S_BG], st[EngineLayout.S_BG + 1], st[EngineLayout.S_BG + 2]))
            append("OS gyro bias (comparison only) $bias\n")
            append("mount ok   ${st[EngineLayout.S_MOUNT_OK] == 1.0}   stationary ${d[EngineLayout.D_STATIONARY] == 1.0}   NHC ${d[EngineLayout.D_NHC] == 1.0}\n")
            append("rates      accel %.1f Hz  gyro %.1f Hz  grid %.1f Hz  GNSS %.2f Hz (measured)\n".format(s.accelRateHz, s.gyroRateHz, s.gridRateHz, s.gnssRateHz))
            append("IMU        ${if (s.uncalibrated) "uncalibrated" else "CALIBRATED FALLBACK"}  resampler gaps ${s.resamplerGaps}\n")
            append("GNSS       fixes %d  accepted %d  rejected %d  resets %d\n".format(d[EngineLayout.D_FIXES].toLong(), d[EngineLayout.D_GNSS_ACCEPT].toLong(), d[EngineLayout.D_GNSS_REJECT].toLong(), d[EngineLayout.D_RESETS].toLong()))
            append("aligned at %.1f s   samples %d   bad input %d\n".format(d[EngineLayout.D_ALIGN_T], d[EngineLayout.D_IMU].toLong(), d[EngineLayout.D_BAD_INPUT].toLong()))
            append(s.message)
        }
    }

    companion object {
        private const val REQ_LOCATION = 1
        private const val REQ_NOTIF_ONLY = 2
    }
}
