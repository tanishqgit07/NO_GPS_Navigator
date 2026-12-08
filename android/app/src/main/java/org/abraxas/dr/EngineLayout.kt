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
    const val P_RESERVED = 19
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

    // GNSS flags (nativePushGnss)
    const val G_HAS_SPEED = 1
    const val G_HAS_BEARING = 2
    const val G_HAS_VACC = 4

    // return codes besides the Status values (0 Ok, 1 Rejected, 2 NotSPD, 3 BadInput, 4 NotReady, 5 Overflow)
    const val R_INVALID_HANDLE = -1
    const val R_INTERNAL_ERROR = -2

    val MODE_NAMES = mapOf(-1 to "NO OUTPUT", 0 to "INIT", 1 to "GNSS-AIDED", 2 to "GNSS-DENIED (DR)", 3 to "RECOVERING")

    /** Default parameters: 100 Hz, rung 2 (ESKF + ZUPT/ZARU + NHC + online mount), first fix anchors ENU. */
    fun defaultParams(fsHz: Double = 100.0): DoubleArray = DoubleArray(N_PARAMS).also {
        it[P_VERSION] = PARAMS_VERSION.toDouble()
        it[P_FS_HZ] = fsHz
        it[P_RUNG] = 2.0
        it[P_MOUNT_SOURCE] = 0.0
        it[P_ANCHOR_MODE] = 0.0
    }
}
