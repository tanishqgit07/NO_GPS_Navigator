package org.abraxas.dr

import android.content.ContentProvider
import android.content.ContentValues
import android.database.Cursor
import android.database.MatrixCursor
import android.net.Uri
import android.os.ParcelFileDescriptor
import android.provider.OpenableColumns
import java.io.File
import java.io.FileNotFoundException

/**
 * Minimal read-only provider for session CSVs (content://org.abraxas.dr.sessions/<file>.csv), so they can be sent
 * with ACTION_SEND without AndroidX. Not exported; readers get access only through a per-URI grant.
 */
class SessionFileProvider : ContentProvider() {
    override fun onCreate() = true

    private fun fileFor(uri: Uri): File {
        val name = uri.lastPathSegment ?: throw FileNotFoundException("no name")
        if (!isSafeName(name)) throw FileNotFoundException("bad name")
        val f = File(sessionsDir(context!!), name)
        if (!f.isFile) throw FileNotFoundException(name)
        return f
    }

    override fun openFile(uri: Uri, mode: String): ParcelFileDescriptor {
        if (mode != "r") throw SecurityException("read-only")
        return ParcelFileDescriptor.open(fileFor(uri), ParcelFileDescriptor.MODE_READ_ONLY)
    }

    override fun query(uri: Uri, projection: Array<out String>?, selection: String?, selectionArgs: Array<out String>?, sortOrder: String?): Cursor {
        val f = fileFor(uri)
        val cols = projection ?: arrayOf(OpenableColumns.DISPLAY_NAME, OpenableColumns.SIZE)
        val c = MatrixCursor(cols)
        c.addRow(cols.map { if (it == OpenableColumns.DISPLAY_NAME) f.name else if (it == OpenableColumns.SIZE) f.length() else null })
        return c
    }

    override fun getType(uri: Uri) = "text/csv"
    override fun insert(uri: Uri, values: ContentValues?): Uri? = null
    override fun delete(uri: Uri, selection: String?, selectionArgs: Array<out String>?) = 0
    override fun update(uri: Uri, values: ContentValues?, selection: String?, selectionArgs: Array<out String>?) = 0

    companion object {
        const val AUTHORITY = "org.abraxas.dr.sessions"

        fun sessionsDir(ctx: android.content.Context) = File(ctx.getExternalFilesDir(null) ?: ctx.filesDir, "sessions")

        /** Only plain session file names: no separators, no "..". */
        fun isSafeName(name: String) = Regex("[A-Za-z0-9_.-]+\\.csv").matches(name) && !name.contains("..")
    }
}
