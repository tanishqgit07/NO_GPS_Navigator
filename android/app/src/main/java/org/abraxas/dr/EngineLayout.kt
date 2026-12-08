package org.abraxas.dr

/**
 * Flat-array ABI of the native engine. Mirrors `namespace abraxas::layout` in cpp/include/abraxas/engine.hpp;
 * LayoutConstantsTest parses that header and fails if any value differs (AND-03).
 */
object EngineLayout {
    // params (nativeCreate)
    const val PARAMS_VERSION = 1
    const val P_VERSION = 0
    const val P_FS_HZ = 1
    const val P_RUNG = 2
    const val P_MOUNT_SOURCE = 3
    const val P_CDB0 = 4
    const val P_MOUNT_SIGMA_DEG = 13
    const val P_ANCHOR_MODE = 14
    const val P_LAT0 = 15
    const val P_LON0 = 16
    const val P_H0 = 17
    const val P_TICK_SAMPLES = 18
    const val P_ML_OFF = 19
    const val N_PARAMS = 20

    // state (nativeGetState)
    const val S_T = 0
    const val S_LAT = 1
    const val S_LON = 2
    const val S_H = 3
    const val S_PE = 4
    const val S_VE = 7
    const val S_HEADING = 10
    const val S_PPOS = 11
    const val S_MODE = 20
    const val S_BA = 21
    const val S_BG = 24
    const val S_SIGMA_H = 27
    const val S_RECORDS = 28
    const val S_MOUNT_OK = 29
    const val N_STATE = 30

    // diagnostics (nativeGetDiag)
    const val D_IMU = 0
    const val D_FIXES = 1
    const val D_GNSS_ACCEPT = 2
    const val D_GNSS_REJECT = 3
    const val D_RESETS = 4
    const val D_LATE_APPLIED = 5
    const val D_LATE_DROPPED = 6
    const val D_BAD_INPUT = 7
    const val D_ALIGN_T = 8
    const val D_NHC = 9
    const val D_STATIONARY = 10
    const val D_OVERFLOW = 11
    const val N_DIAG = 12

    // ML speed aider (nativeGetMl)
    const val M_STATUS = 0
    const val M_MODEL = 1
    const val M_N_PRED = 2
    const val M_N_ACCEPT = 3
    const val M_N_DOWNWEIGHT = 4
    const val M_N_REJECT = 5
    const val M_LAST_T = 6
    const val M_LAST_Q = 7
    const val M_LAST_SIGMA = 10
    const val M_LAST_NIS = 11
    const val M_LAST_DECISION = 12
    const val M_LAST_REASON = 13
    const val M_FEATURES_READY = 14
    const val M_MODEL_NODES = 15
    const val N_ML = 16
    const val ML_OFF_RUNG = 0
    const val ML_OFF_NO_MODEL = 1
    const val ML_OFF_FLAG = 2
    const val ML_OFF_RATE = 3
    const val ML_ON = 4
    const val MODEL_NONE = 0
    const val MODEL_OK = 1
    const val MODEL_BAD_FORMAT = 2
    const val MODEL_CHECKSUM = 3
    const val MODEL_FEATURE_VERSION = 4
    const val MODEL_FEATURE_NAMES = 5

    // GNSS flags (nativePushGnss)
    const val G_HAS_SPEED = 1
    const val G_HAS_BEARING = 2
    const val G_HAS_VACC = 4

    // return codes besides the Status values (0 Ok, 1 Rejected, 2 NotSPD, 3 BadInput, 4 NotReady, 5 Overflow)
    const val R_INVALID_HANDLE = -1
    const val R_INTERNAL_ERROR = -2

    val MODE_NAMES = mapOf(-1 to "NO OUTPUT", 0 to "INIT", 1 to "GNSS-AIDED", 2 to "GNSS-DENIED (DR)", 3 to "RECOVERING")
    val ML_STATUS_NAMES = mapOf(
        ML_OFF_RUNG to "off (rung < 3)", ML_OFF_NO_MODEL to "off (no model)", ML_OFF_FLAG to "off (disabled)",
        ML_OFF_RATE to "off (IMU rate is not 100 Hz)", ML_ON to "on",
    )
    val MODEL_NAMES = mapOf(
        MODEL_NONE to "no model", MODEL_OK to "ok", MODEL_BAD_FORMAT to "bad asset format", MODEL_CHECKSUM to "checksum mismatch",
        MODEL_FEATURE_VERSION to "feature version mismatch", MODEL_FEATURE_NAMES to "feature names mismatch",
    )
    val ML_DECISION_NAMES = mapOf(-1 to "-", 0 to "accept", 1 to "down-weight", 2 to "reject")
    val ML_REASON_NAMES = mapOf(0 to "ok", 1 to "version", 2 to "nan", 3 to "spread", 4 to "nis", 5 to "mount")

    /**
     * Default parameters: 100 Hz, rung 3 (ESKF + ZUPT/ZARU + NHC + online mount + ML speed when a model is loaded;
     * without one it runs exactly as rung 2), first fix anchors ENU.
     */
    fun defaultParams(fsHz: Double = 100.0): DoubleArray = DoubleArray(N_PARAMS).also {
        it[P_VERSION] = PARAMS_VERSION.toDouble()
        it[P_FS_HZ] = fsHz
        it[P_RUNG] = 3.0
        it[P_MOUNT_SOURCE] = 0.0
        it[P_ANCHOR_MODE] = 0.0
    }
}
