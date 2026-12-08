"""Live fusion session: receiver -> resampler -> ``FusionEngine`` -> HUD messages, with record/replay (5.2, 5.5).

LIVE mode has no ground truth. The only reference is the phone's own GNSS, which has its own error (its
reported accuracy). During a *simulated* blackout GNSS packets are still recorded and still shown on the HUD
(hollow dots) but are withheld from the engine; the estimate is compared with each withheld fix and logged
with ``reference=phone_gnss``.

Phone IMU samples arrive at whatever rate the browser delivers (often ~60 Hz, jittery), while the filter
integrates with a fixed step ``1/fs``. The session therefore resamples the IMU onto a uniform grid at
``fs`` (default ``cfg.sim.imu_rate_hz``, the rate the ML model was trained at) by linear interpolation. This
is done in data time, so it is deterministic.

Determinism: every decision uses packet timestamps and packet order, never wall-clock time. Wall-clock time
is used only to measure processing latency, which is reported but never fed back.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from collections import deque
from collections.abc import Callable
from pathlib import Path

import numpy as np

from abraxas.config import AbraxasConfig, default_config
from abraxas.fusion import FusionEngine, FusionFlags, FusionOutput
from abraxas.io.schemas import SensorLoggerPayload
from abraxas.io.stream_receiver import GnssEvent, ImuEvent, PacketError, StreamReceiver

LIVE_LABEL = "LIVE: reference is phone GNSS, not ground truth"
ELLIPSE_VERTICES = 64


class ImuResampler:
    """Linear interpolation of irregular IMU samples onto the grid ``t0 + k / fs``."""

    def __init__(self, fs: float):
        self.fs = float(fs)
        self._prev: tuple[float, np.ndarray, np.ndarray] | None = None
        self._t0 = 0.0
        self._k = 0
        self.gaps = 0

    def push(self, ev: ImuEvent) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if self._prev is None:
            self._prev = (ev.t, ev.f_d, ev.w_d)
            self._t0, self._k = ev.t, 1
            return np.array([ev.t]), ev.f_d[None, :], ev.w_d[None, :]
        t0, f0, w0 = self._prev
        if ev.t <= t0:
            return np.zeros(0), np.zeros((0, 3)), np.zeros((0, 3))
        if ev.t - t0 > 0.5:
            self.gaps += 1  # bridged by interpolation; counted and shown on the HUD
        k1 = int(math.floor((ev.t - self._t0) * self.fs + 1e-9))
        ks = np.arange(self._k, k1 + 1)
        tg = self._t0 + ks / self.fs
        a = ((tg - t0) / (ev.t - t0))[:, None]
        self._k = k1 + 1
        self._prev = (ev.t, ev.f_d, ev.w_d)
        return tg, f0 + a * (ev.f_d - f0), w0 + a * (ev.w_d - w0)


def _jsonable(x):
    if isinstance(x, float):
        return x if math.isfinite(x) else None
    if isinstance(x, dict):
        return {k: _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    return x


class Recorder:
    """Append every raw validated packet (and blackout control events) as JSONL with the server receive time."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._f = self.path.open("a", encoding="utf-8", newline="\n")

    def write(self, rec: dict) -> None:
        self._f.write(json.dumps(rec, separators=(",", ":")) + "\n")
        self._f.flush()

    def close(self) -> None:
        self._f.close()


class StreamSession:
    def __init__(self, cfg: AbraxasConfig | None = None, model_path: str | Path | None = None,
                 record_path: str | Path | None = None, fs: float | None = None, label: str = "LIVE",
                 reorder_window_s: float = 0.2, wall_clock: Callable[[], float] = time.time):
        self.cfg = cfg or default_config()
        self.label = label
        self.rx = StreamReceiver(reorder_window_s)
        self.fs = float(fs or self.cfg.sim.imu_rate_hz)
        self.resampler = ImuResampler(self.fs)
        self.ml_status = "off: no model given"
        flags = FusionFlags()
        model = None
        if model_path is not None:
            from abraxas.ml.gate import MlAider

            aider = MlAider.from_path(model_path, self.cfg.ml, self.cfg.fusion.t_aid_s)
            if aider.enabled:
                flags, model, self.ml_status = FusionFlags(use_ml=True), aider, "on"
            else:
                why = [m for _, m in aider.log.events if m.startswith("ml_disabled")]
                self.ml_status = f"off: {why[-1][len('ml_disabled: '):] if why else 'model unavailable'}"
        self.engine = FusionEngine(self.cfg, flags, model=model, fs=self.fs)
        self.blackout = False
        self.listeners: list[Callable[[dict], None]] = []
        self.recorder = Recorder(record_path) if record_path else None
        self._wall = wall_clock
        self._hist: deque[FusionOutput] = deque(maxlen=600)
        self._withheld_pending: list[GnssEvent] = []
        self.blackout_errors: list[dict] = []  # every withheld epoch, reference=phone_gnss
        self._blackout_start: int = 0
        self.latency_ms: deque[float] = deque(maxlen=5000)
        self.gate_counts: dict[str, int] = {}
        self.n_outputs = 0
        self.n_packets = 0  # packets handled (valid or not), for synchronisation and stats
        self.last_output: FusionOutput | None = None
        self._digest = hashlib.sha256()
        self._h_anchor = 0.0

    # ------------------------------------------------------------------ input
    def handle_raw(self, raw: bytes | str, src: str = "ws") -> None:
        """Live path: size cap, JSON, validation, recording, processing. Raises ``PacketError``."""
        try:
            obj = self.rx.decode(raw)
        except PacketError:
            self.n_packets += 1
            raise
        self.handle_obj(obj, src, record=True)

    def handle_obj(self, obj: dict, src: str = "ws", record: bool = False) -> None:
        t0 = time.perf_counter()
        self.n_packets += 1
        if src == "sensorlogger":
            try:
                payload = SensorLoggerPayload.model_validate(obj)
            except Exception as e:  # pydantic ValidationError
                self.rx.counters["rejected_schema"] += 1
                raise PacketError(f"invalid Sensor Logger payload: {e}") from None
            if record and self.recorder:
                self.recorder.write({"rx": round(self._wall(), 3), "src": src, "pkt": obj})
            events = self.rx.convert_sensorlogger(payload)
        else:
            pkt = self.rx.validate(obj)
            if record and self.recorder:
                self.recorder.write({"rx": round(self._wall(), 3), "src": src, "pkt": obj})
            events = self.rx.convert(pkt)
        self._process(self.rx.push_events(events))
        self.latency_ms.append((time.perf_counter() - t0) * 1000.0)

    def set_blackout(self, on: bool, record: bool = True) -> None:
        on = bool(on)
        if record and self.recorder:
            self.recorder.write({"rx": round(self._wall(), 3), "ctl": "blackout", "on": on})
        if on == self.blackout:
            return
        self.blackout = on
        if on:
            self._blackout_start = len(self.blackout_errors)
        else:
            self._resolve_withheld(final=True)
            rows = self.blackout_errors[self._blackout_start:]
            self._emit({"type": "blackout_report", "reference": "phone_gnss", "label": LIVE_LABEL,
                        "rows": rows, "summary": _err_summary(rows)})
        self._emit({"type": "blackout", "on": on})

    def finish(self) -> None:
        self._process(self.rx.flush())
        self._handle_outputs(self.engine.finish())
        self._resolve_withheld(final=True)
        if self.recorder:
            self.recorder.close()

    # ------------------------------------------------------------------ processing
    def _process(self, events: list) -> None:
        for ev in events:
            if ev.kind == "imu":
                t, f, w = self.resampler.push(ev)
                if len(t):
                    self.engine.push_imu(t, f, w)
            else:
                self._gnss(ev)
        self._handle_outputs(self.engine.pop_outputs())
        self._resolve_withheld(final=False)

    def _gnss(self, ev: GnssEvent) -> None:
        withheld = self.blackout
        self._emit({"type": "gnss", "t": ev.t, "lat": ev.lat, "lon": ev.lon, "acc": ev.acc_h, "withheld": withheld})
        if withheld:
            self._withheld_pending.append(ev)
            return
        if self.engine.ltp is None and math.isfinite(ev.h):
            self._h_anchor = ev.h
        h = ev.h if math.isfinite(ev.h) else (self.engine.ltp.h0 if self.engine.ltp else self._h_anchor)
        self.engine.push_gnss_llh(ev.t, ev.lat, ev.lon, h, ev.acc_h, ev.acc_v,
                                  speed=np.nan if ev.speed is None else ev.speed,
                                  course_deg=np.nan if ev.heading is None else ev.heading)

    def _handle_outputs(self, outs: list[FusionOutput]) -> None:
        for o in outs:
            self._hist.append(o)
            self.n_outputs += 1
            self.last_output = o
            for d in o.last_gate_decisions:
                key = f"{d[0]}:{d[2]}"
                self.gate_counts[key] = self.gate_counts.get(key, 0) + 1
            msg = self.nav_payload(o)
            self._digest.update(json.dumps(msg, sort_keys=True, separators=(",", ":")).encode())
            self._emit(msg)

    def _resolve_withheld(self, final: bool) -> None:
        if not self._withheld_pending or not self._hist or self.engine.ltp is None:
            return
        keep = []
        for g in self._withheld_pending:
            if self._hist[-1].t < g.t and not final:
                keep.append(g)  # the estimate has not reached this epoch yet
                continue
            cands = [o for o in self._hist if o.t <= g.t + 1e-9]
            if not cands:
                continue
            o = cands[-1]
            pg = self.engine.ltp.to_enu(np.array([g.lat]), np.array([g.lon]), np.array([o.h]))[0]
            err = float(np.hypot(*(o.p_enu[:2] - pg[:2])))
            sig = float(math.sqrt(max(o.P_pos[0, 0] + o.P_pos[1, 1], 0.0)))
            self.blackout_errors.append({"t": round(g.t, 3), "t_est": round(o.t, 3), "err_h_m": round(err, 3),
                                         "gnss_acc_m": g.acc_h, "sigma_h_m": round(sig, 3),
                                         "reference": "phone_gnss"})
        self._withheld_pending = keep

    # ------------------------------------------------------------------ output
    def nav_payload(self, o: FusionOutput) -> dict:
        d = o.to_dict()
        d["label"] = self.label
        d["type"] = "nav"
        P2 = np.asarray(o.P_pos)[:2, :2]
        d["sigma_h_m"] = float(math.sqrt(max(P2[0, 0] + P2[1, 1], 0.0)))
        if self.engine.ltp is not None and math.isfinite(o.lat):
            for k, name in ((1.0, "ell_1s"), (2.0, "ell_2s")):
                poly = self.engine.ltp.ellipse_polygon(o.p_enu, P2, k, ELLIPSE_VERTICES)
                d[name] = poly.tolist()
        return _jsonable(d)

    def status(self) -> dict:
        lat = np.array(self.latency_ms) if self.latency_ms else np.zeros(0)
        o = self.last_output
        return _jsonable({
            "type": "status", "label": LIVE_LABEL, "source": self.label, "blackout": self.blackout,
            "imu_hz": round(self.rx.imu_rate.rate(), 1), "gnss_hz": round(self.rx.gnss_rate.rate(), 2),
            "counters": dict(self.rx.counters), "imu_gaps_bridged": self.resampler.gaps,
            "accel_sign": self.rx.accel_sign, "sign_checked": self.rx.sign_checked,
            "ml": self.ml_status, "gate": self.gate_counts,
            "latency_ms_p50": float(np.percentile(lat, 50)) if lat.size else None,
            "latency_ms_p95": float(np.percentile(lat, 95)) if lat.size else None,
            "mode": o.mode if o else "INIT", "n_outputs": self.n_outputs,
            "withheld_errors": _err_summary(self.blackout_errors)})

    def summary(self) -> dict:
        s = self.status()
        s["type"] = "summary"
        s["note"] = "latency is machine-specific, not a project claim"
        s["output_sha256"] = self.output_hash
        s["blackout_errors"] = self.blackout_errors
        s["late_fixes"] = [list(x) for x in self.engine.nav.late_log]
        s["events"] = list(self.rx.events_log)
        return s

    @property
    def output_hash(self) -> str:
        return self._digest.hexdigest()

    def _emit(self, msg: dict) -> None:
        for fn in list(self.listeners):
            fn(msg)


def _err_summary(rows: list[dict]) -> dict:
    if not rows:
        return {"n": 0, "reference": "phone_gnss"}
    e = np.array([r["err_h_m"] for r in rows])
    return {"n": len(rows), "reference": "phone_gnss", "median_m": round(float(np.median(e)), 2),
            "max_m": round(float(e.max()), 2), "final_m": round(float(e[-1]), 2)}


# ---------------------------------------------------------------------- replay
def iter_recording(path: str | Path, counters: dict | None = None):
    """Yield the records of a session JSONL file; corrupted lines are skipped and counted."""
    c = counters if counters is not None else {}
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                if not isinstance(rec, dict) or not ("pkt" in rec or "ctl" in rec):
                    raise ValueError("not a session record")
            except ValueError:
                c["corrupt_lines"] = c.get("corrupt_lines", 0) + 1
                continue
            yield rec


def apply_record(session: StreamSession, rec: dict) -> None:
    """Feed one recorded record through the same code path as a live packet."""
    if "ctl" in rec:
        if rec["ctl"] == "blackout":
            session.set_blackout(bool(rec.get("on")), record=False)
        return
    try:
        session.handle_obj(rec["pkt"], rec.get("src", "ws"), record=False)
    except PacketError:
        pass  # counted by the receiver


def replay(path: str | Path, session: StreamSession, speed: float | None = None,
           sleep: Callable[[float], None] = time.sleep) -> dict:
    """Replay a recording. ``speed=None`` is as fast as possible; otherwise paced by the recorded receive times."""
    counters: dict = {}
    prev_rx = None
    for rec in iter_recording(path, counters):
        if speed and prev_rx is not None and "rx" in rec:
            sleep(max(0.0, (rec["rx"] - prev_rx) / speed))
        prev_rx = rec.get("rx", prev_rx)
        apply_record(session, rec)
    session.finish()
    session.rx.counters.update(counters)
    return session.summary()
