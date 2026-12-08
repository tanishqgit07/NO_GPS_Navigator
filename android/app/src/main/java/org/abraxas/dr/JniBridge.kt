package org.abraxas.dr

/** JNI entry points of libabraxas_jni (cpp/src/jni_bridge.cpp). Array layouts: [EngineLayout]. */
object JniBridge {
    init {
        System.loadLibrary("abraxas_jni")
    }

    /** Returns a handle, or 0 if the params are invalid (wrong length, version, rung, mount...). */
    external fun nativeCreate(params: DoubleArray): Long

    /** One IMU sample on the uniform grid: specific force [m/s^2] and angular rate [rad/s], device frame. */
    external fun nativePushImu(h: Long, tNs: Long, ax: Double, ay: Double, az: Double, gx: Double, gy: Double, gz: Double): Int

    /** Replay variant: time in seconds on the engine clock (exact for the golden trace). */
    external fun nativePushImuSec(h: Long, t: Double, ax: Double, ay: Double, az: Double, gx: Double, gy: Double, gz: Double): Int

    /** GNSS fix (WGS-84 degrees / metres); accuracies are 68 % values as reported by Location. */
    external fun nativePushGnss(
        h: Long, tNs: Long, lat: Double, lon: Double, alt: Double, accH: Double, accV: Double,
        speed: Double, bearingDeg: Double, flags: Int,
    ): Int

    /** Replay variant: fix already in the engine's ENU frame, time in seconds. */
    external fun nativePushGnssEnu(
        h: Long, t: Double, e: Double, n: Double, u: Double, accH: Double, accV: Double, speed: Double, courseDeg: Double,
    ): Int

    external fun nativeFinish(h: Long): Int
    external fun nativeGetState(h: Long, out: DoubleArray): Int
    external fun nativeGetDiag(h: Long, out: DoubleArray): Int

    /**
     * ML speed model (ABXM asset bytes, `python -m abraxas export-model-asset`) for every engine created afterwards;
     * null clears it. Returns an [EngineLayout] MODEL_* code: anything but MODEL_OK leaves ML off (rung 3 = rung 2).
     */
    external fun nativeLoadModel(bytes: ByteArray?): Int

    /** Replaces the model of one engine (replay / tests). Returns a MODEL_* code, or R_INVALID_HANDLE. */
    external fun nativeSetModel(h: Long, bytes: ByteArray?): Int

    /** ML speed aider status, counts and last prediction; layout [EngineLayout] M_*, size N_ML. */
    external fun nativeGetMl(h: Long, out: DoubleArray): Int

    /** JNI-06 check only: forces a C++ exception inside the engine; must surface as IllegalStateException. */
    external fun nativeForceError(h: Long): Int
    external fun nativeDestroy(h: Long): Int
}
