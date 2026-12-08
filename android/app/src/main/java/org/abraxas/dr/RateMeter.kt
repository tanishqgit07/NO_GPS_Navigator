package org.abraxas.dr

/** Measured event rate over a sliding window (AND-05: rates are measured, never assumed). Not thread-safe. */
class RateMeter(private val windowNs: Long = 2_000_000_000L, capacity: Int = 4096) {
    private val ring = LongArray(capacity)
    private var head = 0
    private var count = 0

    fun mark(tNs: Long) {
        ring[(head + count) % ring.size] = tNs
        if (count < ring.size) count++ else head = (head + 1) % ring.size
        while (count > 0 && tNs - ring[head] > windowNs) {
            head = (head + 1) % ring.size
            count--
        }
    }

    /** Events per second over the window ending at the newest event (NaN with fewer than two events). */
    fun rateHz(): Double {
        if (count < 2) return Double.NaN
        val first = ring[head]
        val last = ring[(head + count - 1) % ring.size]
        if (last <= first) return Double.NaN
        return (count - 1) * 1e9 / (last - first)
    }
}
