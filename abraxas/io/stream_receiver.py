"""Stream receiver core: parse untrusted packets, convert to SI device-frame events, reorder (Milestone 5.1).

Pipeline: raw bytes -> size cap -> JSON -> pydantic validation -> unit/frame conversion -> session time base
-> reorder buffer -> time-ordered ``ImuEvent`` / ``GnssEvent`` for the ``FusionEngine``.

Conventions
- Device frame ``d`` (Android): +x right, +y up, +z out of the screen. W3C DeviceMotion uses the same axes, so
  ``f_d = accel_sign * [ax, ay, az]`` and ``w_d = deg2rad([beta, gamma, alpha])`` (beta about x, gamma about y,
  alpha about z). deg/s -> rad/s happens here and nowhere else.
- Time: browser IMU ``t_ms`` is ``performance.timeOrigin + event.timeStamp`` (performance clock, epoch ms).
  ``ClockSync`` packets give ``epoch_ms - perf_now_ms``; its median maps IMU times to the epoch clock. GNSS
  ``t_ms`` is ``position.timestamp`` (epoch ms). Session time [s] = (epoch ms - first event epoch ms) / 1000.
- Every decision is driven by packet timestamps, never wall-clock time, so a recorded session replays
  identically.
"""

from __future__ import annotations

import json
import logging
import math
from collections import Counter, deque
from dataclasses import dataclass

import numpy as np
from pydantic import ValidationError

from abraxas.io.schemas import (
    BROWSER_ADAPTER,
    Calibration,
    ClockSync,
    GnssFix,
    ImuBatch,
    SensorLoggerPayload,
)

log = logging.getLogger(__name__)

MAX_MESSAGE_BYTES = 256 * 1024
G0 = 9.80665
SIGN_THRESHOLD = 0.7 * G0  # |az_mean| above this decides the accelerometer sign


class PacketError(ValueError):
    """A packet was rejected (the reason is also counted)."""


@dataclass(frozen=True)
class ImuEvent:
    t: float  # session time [s]
    f_d: np.ndarray  # specific force, device frame [m/s^2]
    w_d: np.ndarray  # angular rate, device frame [rad/s]
    seq: int
    kind: str = "imu"


@dataclass(frozen=True)
class GnssEvent:
    t: float
    lat: float
    lon: float
    h: float  # NaN when the browser gives no altitude
    acc_h: float  # reported horizontal accuracy [m]
    acc_v: float
    speed: float | None  # None stays None (stationary / unavailable), never 0
    heading: float | None
    seq: int
    kind: str = "gnss"


def _nonneg(x):
    """Sensor Logger reports unavailable speed/bearing as -1: keep it None, never 0."""
    return x if isinstance(x, (int, float)) and x >= 0 else None


_KIND_ORDER = {"gnss": 0, "imu": 1}


def _key(ev) -> tuple:
    return (ev.t, _KIND_ORDER[ev.kind], ev.seq)


class ReorderBuffer:
    """Hold events for ``window_s`` of data time, release them in timestamp order, drop duplicate seqs."""

    def __init__(self, window_s: float = 0.2, counters: Counter | None = None):
        self.window_s = float(window_s)
        self.c = counters if counters is not None else Counter()
        self._buf: list = []
        self._seen: dict[str, set[int]] = {"imu": set(), "gnss": set()}
        self._last_seq: dict[str, int] = {}
        self._max_t = -math.inf
        self._released_t = -math.inf

    def push(self, ev) -> bool:
        seen = self._seen[ev.kind]
        if ev.seq in seen:
            self.c["duplicates"] += 1
            return False
        seen.add(ev.seq)
        if len(seen) > 50_000:  # bounded memory: forget sequence numbers far in the past
            hi = max(seen)
            self._seen[ev.kind] = {s for s in seen if s > hi - 25_000}
        last = self._last_seq.get(ev.kind)
        if last is not None and ev.seq > last + 1:
            self.c[f"gaps_{ev.kind}"] += ev.seq - last - 1
        if last is None or ev.seq > last:
            self._last_seq[ev.kind] = ev.seq
        if ev.t < self._released_t:
            self.c["late_dropped"] += 1
            return False
        if ev.t < self._max_t:
            self.c["out_of_order"] += 1
        self._max_t = max(self._max_t, ev.t)
        self._buf.append(ev)
        return True

    def release(self) -> list:
        cut = self._max_t - self.window_s
        ready = [e for e in self._buf if e.t <= cut]
        if not ready:
            return []
        self._buf = [e for e in self._buf if e.t > cut]
        ready.sort(key=_key)
        self._released_t = ready[-1].t
        return ready

    def flush(self) -> list:
        out = sorted(self._buf, key=_key)
        self._buf = []
        if out:
            self._released_t = out[-1].t
        return out


class RateMeter:
    """Measured rate: events counted in a sliding window of data time divided by the elapsed time."""

    def __init__(self, window_s: float = 5.0):
        self.window_s = float(window_s)
        self._t: deque[float] = deque()
        self._first: float | None = None

    def add(self, t: float, n: int = 1) -> None:
        if self._first is None:
            self._first = t
        for _ in range(n):
            self._t.append(t)
        while self._t and self._t[0] <= t - self.window_s:
            self._t.popleft()

    def rate(self) -> float:
        if len(self._t) < 2 or self._first is None:
            return 0.0
        now = self._t[-1]
        elapsed = min(self.window_s, now - self._first)
        if elapsed <= 0:
            return 0.0
        return len(self._t) / elapsed


class StreamReceiver:
    """Parse, validate and convert packets of one phone session into time-ordered events."""

    def __init__(self, reorder_window_s: float = 0.2):
        self.counters: Counter = Counter()
        self.buffer = ReorderBuffer(reorder_window_s, self.counters)
        self.accel_sign = 1.0
        self.sign_checked = False
        self.events_log: list[str] = []
        self._clock_offsets: list[float] = []
        self.t0_ms: float | None = None
        self.imu_rate = RateMeter()
        self.gnss_rate = RateMeter()
        self._sl_seq = {"imu": 0, "gnss": 0}

    # ------------------------------------------------------------------ parsing
    def decode(self, raw: bytes | str) -> dict:
        """Size cap first, then JSON. Raises ``PacketError`` (counted)."""
        n = len(raw.encode("utf-8")) if isinstance(raw, str) else len(raw)
        if n > MAX_MESSAGE_BYTES:
            self.counters["rejected_oversize"] += 1
            raise PacketError(f"message of {n} bytes exceeds {MAX_MESSAGE_BYTES}")
        try:
            obj = json.loads(raw)
        except (ValueError, UnicodeDecodeError) as e:
            self.counters["rejected_json"] += 1
            raise PacketError(f"malformed JSON: {e}") from None
        if not isinstance(obj, dict):
            self.counters["rejected_schema"] += 1
            raise PacketError("a packet must be a JSON object")
        return obj

    def validate(self, obj: dict):
        try:
            return BROWSER_ADAPTER.validate_python(obj)
        except ValidationError as e:
            self.counters["rejected_schema"] += 1
            raise PacketError(f"invalid packet: {e.error_count()} error(s): {e.errors()[0]['msg']}") from None

    def parse(self, raw: bytes | str):
        return self.validate(self.decode(raw))

    # ------------------------------------------------------------------ time base
    @property
    def clock_offset_ms(self) -> float:
        return float(np.median(self._clock_offsets)) if self._clock_offsets else 0.0

    def _session_t(self, epoch_ms: float) -> float:
        if self.t0_ms is None:
            self.t0_ms = epoch_ms
        return (epoch_ms - self.t0_ms) / 1000.0

    # ------------------------------------------------------------------ conversion
    def calibrate(self, az_mean: float) -> float:
        """Sign self-check from flat, screen-up samples: expect az ~ +g. Never silently assumed."""
        if az_mean <= -SIGN_THRESHOLD:
            self.accel_sign = -1.0
            msg = f"accel_sign=-1: flat phone reported az={az_mean:.2f} m/s^2 (expected +{G0:.2f})"
        elif az_mean >= SIGN_THRESHOLD:
            self.accel_sign = 1.0
            msg = f"accel_sign=+1: flat phone reported az={az_mean:.2f} m/s^2"
        else:
            msg = f"sign self-check inconclusive: az={az_mean:.2f} m/s^2 (phone not flat?); keeping accel_sign=+1"
        self.sign_checked = abs(az_mean) >= SIGN_THRESHOLD
        self.events_log.append(msg)
        log.info(msg)
        return self.accel_sign

    def imu_event(self, s, offset_ms: float | None = None) -> ImuEvent:
        off = self.clock_offset_ms if offset_ms is None else offset_ms
        t = self._session_t(s.t_ms + off)
        f = self.accel_sign * np.array([s.ax, s.ay, s.az], dtype=float)
        w = np.radians(np.array([s.beta, s.gamma, s.alpha], dtype=float))
        return ImuEvent(t, f, w, int(s.seq))

    def gnss_event(self, g: GnssFix) -> GnssEvent:
        t = self._session_t(g.t_ms)
        return GnssEvent(t, g.lat, g.lon, math.nan if g.alt is None else float(g.alt), float(g.accuracy),
                         math.nan if g.altitude_accuracy is None else float(g.altitude_accuracy),
                         g.speed, g.heading, int(g.seq))

    def convert(self, pkt) -> list:
        """Events of one validated packet (control packets update the session state and return [])."""
        if isinstance(pkt, ClockSync):
            self._clock_offsets.append(pkt.epoch_ms - pkt.perf_now_ms)
            if len(self._clock_offsets) > 64:
                self._clock_offsets.pop(0)
            return []
        if isinstance(pkt, Calibration):
            self.calibrate(pkt.az_mean)
            return []
        if isinstance(pkt, ImuBatch):
            off = self.clock_offset_ms
            return [self.imu_event(s, off) for s in pkt.samples]
        if isinstance(pkt, GnssFix):
            return [self.gnss_event(pkt)]
        raise TypeError(type(pkt))

    def convert_sensorlogger(self, payload: SensorLoggerPayload) -> list:
        """Sensor Logger push: ``totalacceleration`` [m/s^2] + ``gyroscope`` [rad/s] + ``location``."""
        acc = sorted((r for r in payload.payload if r.name.lower() == "totalacceleration"), key=lambda r: r.time)
        gyr = sorted((r for r in payload.payload if r.name.lower() == "gyroscope"), key=lambda r: r.time)
        out: list = []
        if acc and gyr:
            tg = np.array([r.time for r in gyr], dtype=float)
            for r in acc:
                j = int(np.argmin(np.abs(tg - r.time)))
                g = gyr[j].values
                try:
                    f = self.accel_sign * np.array([float(r.values[k]) for k in ("x", "y", "z")])
                    w = np.array([float(g[k]) for k in ("x", "y", "z")])  # already rad/s in the app
                except (KeyError, TypeError, ValueError):
                    self.counters["rejected_schema"] += 1
                    continue
                if not (np.all(np.isfinite(f)) and np.all(np.isfinite(w))):
                    self.counters["rejected_schema"] += 1
                    continue
                out.append(ImuEvent(self._session_t(r.time / 1e6), f, w, self._sl_seq["imu"]))
                self._sl_seq["imu"] += 1
        for r in payload.payload:
            if r.name.lower() != "location":
                continue
            v = r.values
            try:
                g = GnssFix(type="gnss", t_ms=r.time / 1e6, lat=v["latitude"], lon=v["longitude"],
                            alt=v.get("altitude"), accuracy=v["horizontalAccuracy"],
                            altitude_accuracy=v.get("verticalAccuracy"),
                            speed=_nonneg(v.get("speed")), heading=_nonneg(v.get("bearing")),
                            seq=self._sl_seq["gnss"])
            except (KeyError, ValidationError):
                self.counters["rejected_schema"] += 1
                continue
            self._sl_seq["gnss"] += 1
            out.append(self.gnss_event(g))
        return out

    # ------------------------------------------------------------------ buffering
    def push_events(self, events: list) -> list:
        """Push converted events through the reorder buffer and return the released ones in time order."""
        for ev in events:
            if self.buffer.push(ev):
                self.counters[f"accepted_{ev.kind}"] += 1
                (self.imu_rate if ev.kind == "imu" else self.gnss_rate).add(ev.t)
        return self.buffer.release()

    def flush(self) -> list:
        return self.buffer.flush()
