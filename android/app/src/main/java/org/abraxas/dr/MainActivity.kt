package org.abraxas.dr

import android.Manifest
import android.app.Activity
import android.content.Intent
import android.content.pm.PackageManager
import android.os.Build
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.widget.Button
import android.widget.TextView
import java.util.concurrent.Executors

class MainActivity : Activity() {
    private val ui = Handler(Looper.getMainLooper())
    private val worker = Executors.newSingleThreadExecutor()
    private lateinit var txtReplay: TextView
    private lateinit var txtLive: TextView

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)
        txtReplay = findViewById(R.id.txt_replay)
        txtLive = findViewById(R.id.txt_live)
        findViewById<Button>(R.id.btn_replay).setOnClickListener { runReplay() }
        findViewById<Button>(R.id.btn_live_start).setOnClickListener { startLive() }
        findViewById<Button>(R.id.btn_live_stop).setOnClickListener { stopService(Intent(this, SensorService::class.java)) }
        if (intent?.getBooleanExtra("autorun_selftest", false) == true) runReplay()
        ui.post(refresh)
    }

    override fun onDestroy() {
        ui.removeCallbacks(refresh)
        worker.shutdown()
        super.onDestroy()
    }

    private fun runReplay() {
        txtReplay.text = "running SIMULATION replay..."
        worker.execute {
            val text = try {
                val trace = GoldenTrace.parse { name -> assets.open("replay/$name").bufferedReader().use { it.readText() } }
                val r = ReplayManager().run(trace) { p -> ui.post { txtReplay.text = "running SIMULATION replay... $p %" } }
                val s = r.finalState
                "${r.summary()}final: ${EngineLayout.MODE_NAMES[s[EngineLayout.S_MODE].toInt()]}  t=%.2f s  sigma_h=%.2f m\nABI: %s"
                    .format(s[EngineLayout.S_T], s[EngineLayout.S_SIGMA_H], Build.SUPPORTED_ABIS.firstOrNull() ?: "?")
            } catch (e: ReplayFormatException) {
                "FAIL: replay asset error: ${e.message}"
            } catch (e: Exception) {
                "FAIL: ${e.javaClass.simpleName}: ${e.message}"
            }
            ui.post { txtReplay.text = text }
        }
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
            val s = LiveBus.latest
            if (s != null) txtLive.text = (if (LiveBus.running) "" else "stopped\n") + format(s)
            ui.postDelayed(this, 250)
        }
    }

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
