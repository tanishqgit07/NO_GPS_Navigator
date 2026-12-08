package org.abraxas.dr

import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Path
import android.graphics.RectF
import android.util.AttributeSet
import android.view.View
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min

/**
 * ENU track plot: estimated track (blue; amber underlay while GNSS-DENIED), GNSS fixes (green dots, hollow =
 * withheld from the engine), the current 95 % confidence ellipse, a follow camera with auto-zoom, scale bar and
 * north arrow. North is up (ENU), so the north arrow is fixed.
 */
class TrackView @JvmOverloads constructor(ctx: Context, attrs: AttributeSet? = null) : View(ctx, attrs) {
    private var track: List<TrackPt> = emptyList()
    private var fixes: List<FixPt> = emptyList()
    private var ellipse: Ellipse? = null
    private var tag = ""
    private var halfSpan = 50.0  // metres shown from centre to the nearer edge (smoothed)

    private val dp = resources.displayMetrics.density
    private val pTrack = stroke(Color.parseColor("#58a6ff"), 3f)
    private val pDenied = stroke(Color.parseColor("#66d29922"), 10f)
    private val pFix = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = Color.parseColor("#3fb950") }
    private val pFixHollow = stroke(Color.parseColor("#3fb950"), 1.5f)
    private val pEllFill = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = Color.parseColor("#40ffb347"); style = Paint.Style.FILL }
    private val pEll = stroke(Color.parseColor("#ffb347"), 2f)
    private val pHere = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = Color.WHITE }
    private val pGrid = stroke(Color.parseColor("#1b2330"), 1f)
    private val pText = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = Color.parseColor("#d8e1ea"); textSize = 12f * dp }
    private val pTag = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = Color.parseColor("#ffb347"); textSize = 12f * dp; isFakeBoldText = true }
    private val pScale = stroke(Color.parseColor("#d8e1ea"), 2f)
    private val pNorth = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = Color.parseColor("#d8e1ea"); style = Paint.Style.FILL }

    private fun stroke(c: Int, w: Float) = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = c; style = Paint.Style.STROKE; strokeWidth = w * dp; strokeJoin = Paint.Join.ROUND; strokeCap = Paint.Cap.ROUND
    }

    init {
        setBackgroundColor(Color.parseColor("#0d1117"))
    }

    fun update(track: List<TrackPt>, fixes: List<FixPt>, ellipse: Ellipse?, tag: String) {
        this.track = track
        this.fixes = fixes
        this.ellipse = ellipse
        this.tag = tag
        invalidate()
    }

    override fun onDraw(c: Canvas) {
        val w = width.toFloat()
        val h = height.toFloat()
        val cur = track.lastOrNull()
        val cx0 = cur?.e ?: 0.0
        val cy0 = cur?.n ?: 0.0
        // auto-zoom: keep the last 20 s of track and the ellipse in view, at least 30 m
        var need = 30.0
        val tMin = (cur?.t ?: 0.0) - 20.0
        for (i in track.indices.reversed()) {
            if (track[i].t < tMin) break
            need = max(need, hypot(track[i].e - cx0, track[i].n - cy0) * 1.15)
        }
        ellipse?.let { need = max(need, it.a * 1.4) }
        halfSpan = if (need > halfSpan) need else halfSpan + 0.05 * (need - halfSpan)
        val s = (min(w, h) / 2f) / halfSpan.toFloat()  // px per metre
        fun px(e: Double) = (w / 2f + (e - cx0).toFloat() * s)
        fun py(n: Double) = (h / 2f - (n - cy0).toFloat() * s)

        // grid at the scale-bar spacing
        val step = Geo.niceScale(halfSpan / 2)
        val gs = (step * s).toFloat()
        if (gs > 8f) {
            var x = (px(Math.floor(cx0 / step) * step) % gs + gs) % gs
            while (x < w) { c.drawLine(x, 0f, x, h, pGrid); x += gs }
            var y = (py(Math.floor(cy0 / step) * step) % gs + gs) % gs
            while (y < h) { c.drawLine(0f, y, w, y, pGrid); y += gs }
        }

        // denied underlay, then the track
        if (track.size > 1) {
            val denied = Path()
            val all = Path()
            var inDen = false
            track.forEachIndexed { i, p ->
                val x = px(p.e); val y = py(p.n)
                if (i == 0) all.moveTo(x, y) else all.lineTo(x, y)
                val d = p.mode == DrClock.MODE_DENIED
                if (d && !inDen) denied.moveTo(x, y) else if (d) denied.lineTo(x, y)
                inDen = d
            }
            c.drawPath(denied, pDenied)
            c.drawPath(all, pTrack)
        }
        val r = 3f * dp
        for (f in fixes) {
            val x = px(f.e); val y = py(f.n)
            if (x < -r || y < -r || x > w + r || y > h + r) continue
            if (f.withheld) c.drawCircle(x, y, r, pFixHollow) else c.drawCircle(x, y, r, pFix)
        }
        if (cur != null) {
            ellipse?.let { el ->
                c.save()
                c.translate(px(cur.e), py(cur.n))
                c.rotate(-Math.toDegrees(el.angleRad).toFloat())  // screen y is down: CCW angle becomes negative
                val rect = RectF(-(el.a * s).toFloat(), -(el.b * s).toFloat(), (el.a * s).toFloat(), (el.b * s).toFloat())
                c.drawOval(rect, pEllFill)
                c.drawOval(rect, pEll)
                c.restore()
            }
            c.drawCircle(px(cur.e), py(cur.n), 5f * dp, pHere)
        }

        // scale bar (bottom left)
        val m = 12f * dp
        val bar = Geo.niceScale((w * 0.3f / s).toDouble())
        val bl = (bar * s).toFloat()
        c.drawLine(m, h - m, m + bl, h - m, pScale)
        c.drawLine(m, h - m - 5 * dp, m, h - m, pScale)
        c.drawLine(m + bl, h - m - 5 * dp, m + bl, h - m, pScale)
        c.drawText(if (bar >= 1000) "%.0f km".format(bar / 1000) else "%.0f m".format(bar), m, h - m - 8 * dp, pText)

        // north arrow (top right)
        val ax = w - 22 * dp
        val ay = 18 * dp
        val tri = Path().apply { moveTo(ax, ay); lineTo(ax - 7 * dp, ay + 18 * dp); lineTo(ax + 7 * dp, ay + 18 * dp); close() }
        c.drawPath(tri, pNorth)
        c.drawText("N", ax - 4 * dp, ay + 32 * dp, pText)

        // legend + tag
        c.drawText(tag, m, 18 * dp, pTag)
        c.drawText("track  ellipse 95%  ● GNSS  ○ withheld", m, 34 * dp, pText)
        if (track.isEmpty()) c.drawText("no estimate yet", w / 2 - 50 * dp, h / 2, pText)
    }
}
