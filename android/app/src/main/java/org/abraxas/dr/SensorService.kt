package org.abraxas.dr

import android.Manifest
import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.Service
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.content.pm.ServiceInfo
import android.hardware.Sensor
import android.hardware.SensorEvent
import android.hardware.SensorEventListener
import android.hardware.SensorManager
import android.location.Location
import android.location.LocationListener
import android.location.LocationManager
import android.os.Build
import android.os.Handler
import android.os.HandlerThread
import android.os.IBinder

/** Latest LIVE snapshot for the UI (written on the sensor thread, read on the main thread). */
data class LiveSnapshot(
    val state: DoubleArray,
    val diag: DoubleArray,
    val accelRateHz: Double,
    val gyroRateHz: Double,
    val gridRateHz: Double,
    val gnssRateHz: Double,
    val uncalibrated: Boolean,
    val osGyroBias: DoubleArray?,
    val resamplerGaps: Long,
    val message: String,
    val ml: DoubleArray? = null,
)

object LiveBus {
    @Volatile var latest: LiveSnapshot? = null
    @Volatile var running = false
}

/**
 * Foreground location service: uncalibrated accelerometer + gyroscope (calibrated fallback, flagged) requested at
 * 100 Hz on a background HandlerThread, GNSS from LocationManager.GPS_PROVIDER at 1 Hz (no Play Services), both on
 * the elapsedRealtimeNanos clock. IMU events are merged onto a uniform 100 Hz grid ([ImuResampler]) and pushed to
 * the native engine with the GNSS fixes. Raw values[0..2] feed the engine; the OS bias estimate values[3..5] of the
 * uncalibrated gyroscope is only shown for comparison.
 */
class SensorService : Service(), SensorEventListener, LocationListener {
    private lateinit var thread: HandlerThread
    private lateinit var handler: Handler
    private lateinit var sm: SensorManager
    private lateinit var lm: LocationManager
    private var engine = 0L
    private var uncalibrated = true
    private val accelRate = RateMeter()
    private val gyroRate = RateMeter()
    private val gridRate = RateMeter()
    private val gnssRate = RateMeter()
    private var osGyroBias: DoubleArray? = null
    private val state = DoubleArray(EngineLayout.N_STATE)
    private val diag = DoubleArray(EngineLayout.N_DIAG)
    private lateinit var resampler: ImuResampler
    private var t0Ns = Long.MIN_VALUE  // first timestamp pushed to the engine (its clock origin)
    private var csv: SessionCsv? = null
    private var lastCsvT = Double.NEGATIVE_INFINITY
    private var csvRows = 0L

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onCreate() {
        super.onCreate()
        sm = getSystemService(Context.SENSOR_SERVICE) as SensorManager
        lm = getSystemService(Context.LOCATION_SERVICE) as LocationManager
    }

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        if (LiveBus.running) return START_NOT_STICKY
        if (checkSelfPermission(Manifest.permission.ACCESS_FINE_LOCATION) != PackageManager.PERMISSION_GRANTED) {
            stopSelf()
            return START_NOT_STICKY
        }
        startInForeground()
        LiveBus.running = true
        LiveSession.reset()
        thread = HandlerThread("abraxas-sensors").also { it.start() }
        handler = Handler(thread.looper)
        handler.post { startSensors() }
        return START_NOT_STICKY
    }

    private fun startInForeground() {
        val nm = getSystemService(NotificationManager::class.java)
        val channel = NotificationChannel("abraxas", getString(R.string.notif_channel), NotificationManager.IMPORTANCE_LOW)
        nm.createNotificationChannel(channel)
        val n: Notification = Notification.Builder(this, "abraxas")
            .setContentTitle(getString(R.string.app_name))
            .setContentText(getString(R.string.notif_text))
            .setSmallIcon(android.R.drawable.ic_menu_mylocation)
            .setOngoing(true)
            .build()
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            startForeground(1, n, ServiceInfo.FOREGROUND_SERVICE_TYPE_LOCATION)
        } else {
            startForeground(1, n)
        }
    }

    private fun startSensors() {
        engine = JniBridge.nativeCreate(EngineLayout.defaultParams(100.0))
        resampler = ImuResampler { t, ax, ay, az, gx, gy, gz ->
            gridRate.mark(t)
            if (t0Ns == Long.MIN_VALUE) t0Ns = t
            JniBridge.nativePushImu(engine, t, ax, ay, az, gx, gy, gz)
        }
        csv = openSessionCsv()
        var acc = sm.getDefaultSensor(Sensor.TYPE_ACCELEROMETER_UNCALIBRATED)
        var gyr = sm.getDefaultSensor(Sensor.TYPE_GYROSCOPE_UNCALIBRATED)
        uncalibrated = acc != null && gyr != null
        if (acc == null) acc = sm.getDefaultSensor(Sensor.TYPE_ACCELEROMETER)
        if (gyr == null) gyr = sm.getDefaultSensor(Sensor.TYPE_GYROSCOPE)
        var msg = if (uncalibrated) "uncalibrated IMU" else "FALLBACK: calibrated IMU (uncalibrated types absent)"
        if (acc == null || gyr == null) msg = "no accelerometer/gyroscope on this device"
        acc?.let { sm.registerListener(this, it, 10_000, handler) }
        gyr?.let { sm.registerListener(this, it, 10_000, handler) }
        try {
            lm.requestLocationUpdates(LocationManager.GPS_PROVIDER, 1000L, 0f, this, thread.looper)
        } catch (e: SecurityException) {
            msg += "; location permission missing"
        } catch (e: IllegalArgumentException) {
            msg += "; no GPS provider"
        }
        publish(msg)
        handler.postDelayed(object : Runnable {
            override fun run() {
                if (!LiveBus.running) return
                publish(msg)
                handler.postDelayed(this, 200)
            }
        }, 200)
    }

    private fun publish(msg: String) {
        if (engine == 0L) return
        JniBridge.nativeGetState(engine, state)
        JniBridge.nativeGetDiag(engine, diag)
        LiveBus.latest = LiveSnapshot(
            state.copyOf(), diag.copyOf(), accelRate.rateHz(), gyroRate.rateHz(), gridRate.rateHz(), gnssRate.rateHz(),
            uncalibrated, osGyroBias?.copyOf(), resampler.gaps, msg,
            DoubleArray(EngineLayout.N_ML).takeIf { JniBridge.nativeGetMl(engine, it) == 0 },
        )
        val mode = state[EngineLayout.S_MODE].toInt()
        if (mode < 0) return
        val e = state[EngineLayout.S_PE]; val n = state[EngineLayout.S_PE + 1]
        if (e.isFinite() && n.isFinite()) LiveSession.addEstimate(TrackPt(state[EngineLayout.S_T], e, n, mode))
        val tS = engineTimeToElapsedS(state[EngineLayout.S_T])
        if (tS > lastCsvT) {
            lastCsvT = tS
            val p = EngineLayout.S_PPOS
            csv?.est(tS, mode, state[EngineLayout.S_LAT], state[EngineLayout.S_LON], state[EngineLayout.S_H], e, n,
                state[EngineLayout.S_PE + 2], state[EngineLayout.S_VE], state[EngineLayout.S_VE + 1], state[EngineLayout.S_HEADING],
                state[EngineLayout.S_SIGMA_H], state[p], state[p + 1], state[p + 4], LiveSession.gate.withhold)
            if (++csvRows % 25L == 0L) try { csv?.flush() } catch (_: java.io.IOException) {}  // ~5 s: Share sees recent rows
        }
    }

    /** Engine time [s] back on the elapsedRealtime clock [s]: the engine counts from the first pushed timestamp. */
    private fun engineTimeToElapsedS(t: Double) = if (t0Ns == Long.MIN_VALUE) Double.NaN else t0Ns * 1e-9 + t

    private fun openSessionCsv(): SessionCsv? = try {
        val dir = SessionFileProvider.sessionsDir(this).apply { mkdirs() }
        val name = "session_" + java.text.SimpleDateFormat("yyyyMMdd_HHmmss", java.util.Locale.ROOT).format(java.util.Date()) + ".csv"
        val f = java.io.File(dir, name)
        LiveSession.file = f
        SessionCsv(java.io.BufferedWriter(java.io.FileWriter(f)))
    } catch (e: java.io.IOException) {
        null
    }

    override fun onSensorChanged(e: SensorEvent) {
        val v = e.values
        when (e.sensor.type) {
            Sensor.TYPE_ACCELEROMETER_UNCALIBRATED, Sensor.TYPE_ACCELEROMETER -> {
                accelRate.mark(e.timestamp)
                resampler.pushAccel(e.timestamp, v[0].toDouble(), v[1].toDouble(), v[2].toDouble())
            }
            Sensor.TYPE_GYROSCOPE_UNCALIBRATED, Sensor.TYPE_GYROSCOPE -> {
                gyroRate.mark(e.timestamp)
                if (e.sensor.type == Sensor.TYPE_GYROSCOPE_UNCALIBRATED && v.size >= 6) {
                    osGyroBias = doubleArrayOf(v[3].toDouble(), v[4].toDouble(), v[5].toDouble())
                }
                resampler.pushGyro(e.timestamp, v[0].toDouble(), v[1].toDouble(), v[2].toDouble())
            }
        }
    }

    override fun onAccuracyChanged(sensor: Sensor?, accuracy: Int) {}

    override fun onLocationChanged(loc: Location) {
        val t = loc.elapsedRealtimeNanos
        gnssRate.mark(t)
        var flags = 0
        if (loc.hasSpeed()) flags = flags or EngineLayout.G_HAS_SPEED
        if (loc.hasBearing()) flags = flags or EngineLayout.G_HAS_BEARING
        val accV = if (loc.hasVerticalAccuracy()) loc.verticalAccuracyMeters.toDouble() else Double.NaN
        if (loc.hasVerticalAccuracy()) flags = flags or EngineLayout.G_HAS_VACC
        val accH = if (loc.hasAccuracy()) loc.accuracy.toDouble() else Double.NaN
        val tS = t * 1e-9
        val give = LiveSession.locked { LiveSession.gate.onFix(tS) }
        if (give) {
            if (t0Ns == Long.MIN_VALUE) t0Ns = t
            JniBridge.nativePushGnss(
                engine, t, loc.latitude, loc.longitude, loc.altitude, accH, accV,
                loc.speed.toDouble(), loc.bearing.toDouble(), flags,
            )
        }
        // place the fix in the engine's ENU frame relative to the current estimate (its anchor is not exposed)
        JniBridge.nativeGetState(engine, state)
        var err = Double.NaN
        if (state[EngineLayout.S_MODE] >= 0 && state[EngineLayout.S_LAT].isFinite()) {
            val d = Geo.enuOffset(state[EngineLayout.S_LAT], state[EngineLayout.S_LON], loc.latitude, loc.longitude)
            LiveSession.addFix(FixPt(tS, state[EngineLayout.S_PE] + d[0], state[EngineLayout.S_PE + 1] + d[1], !give))
            if (!give) {
                err = Geo.errorVsFix(state[EngineLayout.S_LAT], state[EngineLayout.S_LON], state[EngineLayout.S_VE],
                    state[EngineLayout.S_VE + 1], engineTimeToElapsedS(state[EngineLayout.S_T]), loc.latitude, loc.longitude, tS)
                LiveSession.locked { LiveSession.gate.recordError(err) }
            }
        }
        csv?.fix(tS, loc.latitude, loc.longitude, loc.altitude, accH, if (loc.hasSpeed()) loc.speed.toDouble() else Double.NaN,
            if (loc.hasBearing()) loc.bearing.toDouble() else Double.NaN, !give, err)
    }

    @Deprecated("required for API < 30")
    override fun onStatusChanged(provider: String?, status: Int, extras: android.os.Bundle?) {}
    override fun onProviderEnabled(provider: String) {}
    override fun onProviderDisabled(provider: String) {}

    override fun onDestroy() {
        if (LiveBus.running) {
            LiveBus.running = false
            sm.unregisterListener(this)
            lm.removeUpdates(this)
            val h = engine
            val c = csv
            csv = null
            LiveSession.gate.withhold = false
            handler.post {
                try { c?.close() } catch (_: java.io.IOException) {}
                JniBridge.nativeDestroy(h)
                thread.quitSafely()
            }
            engine = 0L
        }
        super.onDestroy()
    }
}
