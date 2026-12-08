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
            JniBridge.nativePushImu(engine, t, ax, ay, az, gx, gy, gz)
        }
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
        )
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
        JniBridge.nativePushGnss(
            engine, t, loc.latitude, loc.longitude, loc.altitude, accH, accV,
            loc.speed.toDouble(), loc.bearing.toDouble(), flags,
        )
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
            handler.post {
                JniBridge.nativeDestroy(h)
                thread.quitSafely()
            }
            engine = 0L
        }
        super.onDestroy()
    }
}
