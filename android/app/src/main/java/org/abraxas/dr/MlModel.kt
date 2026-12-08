package org.abraxas.dr

import android.content.ContentProvider
import android.content.ContentValues
import android.content.Context
import android.database.Cursor
import android.net.Uri
import android.util.Log

/**
 * The ML speed model shipped as `assets/ml/speed_q.abxm`. The asset is generated at build time from the gitignored
 * `models/` directory (Gradle task `modelAsset`); a clone without a trained model builds an APK without it, and the
 * app then runs with "ML: off" (rung 3 behaves exactly as rung 2).
 */
object MlModel {
    const val ASSET = "ml/speed_q.abxm"
    private const val TAG = "AbraxasML"

    /** MODEL_* code of the process-wide model ([EngineLayout]); MODEL_NONE until [ensureLoaded] ran. */
    @Volatile
    var status: Int = EngineLayout.MODEL_NONE
        private set

    /** Asset size in bytes (0 without one). */
    @Volatile
    var assetBytes: Int = 0
        private set

    @Volatile
    private var loaded = false

    /** Loads the asset once into the native core; engines created afterwards use it. Returns the MODEL_* code. */
    @Synchronized
    fun ensureLoaded(context: Context): Int {
        if (loaded) return status
        val bytes = readAsset(context)
        assetBytes = bytes?.size ?: 0
        status = if (bytes == null) EngineLayout.MODEL_NONE else JniBridge.nativeLoadModel(bytes)
        loaded = true
        Log.i(TAG, "speed model: ${describeModel(status, assetBytes)}")
        return status
    }

    private fun readAsset(context: Context): ByteArray? = try {
        context.assets.open(ASSET).use { it.readBytes() }
    } catch (e: java.io.IOException) {
        null
    }

    /** "ok (707 kB)", "no model asset", "checksum mismatch", ... */
    fun describeModel(status: Int, bytes: Int): String = when {
        status == EngineLayout.MODEL_NONE && bytes == 0 -> "no model asset"
        status == EngineLayout.MODEL_OK -> "ok (%d kB)".format(bytes / 1000)
        else -> EngineLayout.MODEL_NAMES[status] ?: "status $status"
    }

    /** One status line from a nativeGetMl array, e.g. "ML: on  7 predictions (6 accept, 1 down-weight, 0 reject)". */
    fun describe(ml: DoubleArray): String {
        require(ml.size == EngineLayout.N_ML)
        val st = ml[EngineLayout.M_STATUS].toInt()
        val name = EngineLayout.ML_STATUS_NAMES[st] ?: "status $st"
        if (st != EngineLayout.ML_ON) {
            val m = ml[EngineLayout.M_MODEL].toInt()
            return if (st == EngineLayout.ML_OFF_NO_MODEL && m != EngineLayout.MODEL_NONE) {
                "ML: off (model refused: ${EngineLayout.MODEL_NAMES[m] ?: m.toString()})"
            } else {
                "ML: $name"
            }
        }
        val n = ml[EngineLayout.M_N_PRED].toLong()
        val head = "ML: on  %d predictions (%d accept, %d down-weight, %d reject)".format(
            n, ml[EngineLayout.M_N_ACCEPT].toLong(), ml[EngineLayout.M_N_DOWNWEIGHT].toLong(), ml[EngineLayout.M_N_REJECT].toLong(),
        )
        if (n == 0L) return head + if (ml[EngineLayout.M_FEATURES_READY] == 1.0) "; waiting for GNSS denial" else "; warming up"
        val q = EngineLayout.M_LAST_Q
        return head + "; last v %.2f m/s [%.2f, %.2f] %s (%s)".format(
            ml[q + 1], ml[q], ml[q + 2], EngineLayout.ML_DECISION_NAMES[ml[EngineLayout.M_LAST_DECISION].toInt()],
            EngineLayout.ML_REASON_NAMES[ml[EngineLayout.M_LAST_REASON].toInt()],
        )
    }
}

/**
 * Loads the speed model at process start (before any engine is created), so every engine gets it without the
 * activity or service knowing about ML. Declared in the manifest; holds no data.
 */
class MlModelInitProvider : ContentProvider() {
    override fun onCreate(): Boolean {
        val ctx = context ?: return false
        try {
            MlModel.ensureLoaded(ctx)
        } catch (e: Throwable) {  // ML is optional: a failure here must never stop the app
            Log.w("AbraxasML", "speed model not loaded: ${e.message}")
        }
        return true
    }

    override fun query(uri: Uri, projection: Array<out String>?, selection: String?, selectionArgs: Array<out String>?, sortOrder: String?): Cursor? = null
    override fun getType(uri: Uri): String? = null
    override fun insert(uri: Uri, values: ContentValues?): Uri? = null
    override fun delete(uri: Uri, selection: String?, selectionArgs: Array<out String>?): Int = 0
    override fun update(uri: Uri, values: ContentValues?, selection: String?, selectionArgs: Array<out String>?): Int = 0
}
