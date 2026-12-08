"""Reproducible SYNTHETIC live-session fixture (Milestone 5.5).

``make_session_fixture`` turns a simulator run (scenario ``tunnel``, seed 42, no natural outage) into the
browser packet format the phone page sends, including one simulated-blackout control interval, and writes it
as a session JSONL file. The coordinates come from the simulator's synthetic route, not from a real person.

Format details mirror ``mobile.html``: IMU decimated to a phone-like 50 Hz and batched every 50 ms, GNSS at the
simulator rate, a ``ClockSync`` every 5 s and one flat-phone calibration packet at the start (computed from the
simulated specific force, so with the simulated mount it is typically "inconclusive", exactly as a phone in a
holder would be). Receive times are synthetic (packet time + 20 ms).
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from abraxas.config import default_config

EPOCH0_MS = 1_700_000_000_000.0  # synthetic epoch of the session start
DEFAULT_PATH = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "session_small.jsonl"


def session_records(scenario: str = "tunnel", seed: int = 42, duration_s: float = 120.0,
                    blackout: tuple[float, float] = (45.0, 75.0), imu_decimate: int = 2) -> list[dict]:
    from abraxas.sim.dataset import simulate

    cfg = default_config()
    ds, _ = simulate(scenario, seed, cfg, outage="none")
    t, f, w = ds["t_imu"], ds["f_d"], ds["w_d"]
    keep = (t < duration_s) & (np.arange(len(t)) % imu_decimate == 0)
    t, f, w = t[keep], f[keep], w[keep]
    deg = np.degrees(w)
    recs: list[tuple[float, int, dict]] = []  # (time [s], order, record)

    def add(ts: float, rec: dict, order: int = 1) -> None:
        recs.append((ts, order, rec))

    calib_n = int(np.sum(t < 1.0))
    add(0.0, {"pkt": {"type": "clock", "perf_now_ms": EPOCH0_MS, "epoch_ms": EPOCH0_MS}}, 0)
    add(0.0, {"pkt": {"type": "calib", "az_mean": round(float(f[:calib_n, 2].mean()), 4), "n": calib_n}}, 0)
    for tc in np.arange(5.0, duration_s, 5.0):
        ms = EPOCH0_MS + tc * 1000.0
        add(float(tc), {"pkt": {"type": "clock", "perf_now_ms": round(ms, 1), "epoch_ms": round(ms, 1)}}, 0)
    batch_s = 0.05
    edges = np.arange(0.0, duration_s + batch_s, batch_s)
    seq = 0
    for a, b in zip(edges[:-1], edges[1:], strict=False):
        idx = np.nonzero((t >= a - 1e-9) & (t < b - 1e-9))[0]
        if not len(idx):
            continue
        samples = []
        for i in idx:
            samples.append({"t_ms": round(EPOCH0_MS + t[i] * 1000.0, 1),
                            "ax": round(float(f[i, 0]), 4), "ay": round(float(f[i, 1]), 4),
                            "az": round(float(f[i, 2]), 4), "alpha": round(float(deg[i, 2]), 3),
                            "beta": round(float(deg[i, 0]), 3), "gamma": round(float(deg[i, 1]), 3), "seq": seq})
            seq += 1
        add(float(t[idx[-1]]), {"pkt": {"type": "imu_batch", "session": "synthetic", "samples": samples}})
    for j, tg in enumerate(ds["t_gnss"]):
        if tg >= duration_s or not np.isfinite(ds["lat"][j]):
            continue
        sp = float(ds["gnss_speed"][j])
        crs = float(ds["gnss_course"][j]) % 360.0
        add(float(tg), {"pkt": {
            "type": "gnss", "t_ms": round(EPOCH0_MS + tg * 1000.0, 1), "lat": round(float(ds["lat"][j]), 8),
            "lon": round(float(ds["lon"][j]), 8), "alt": round(float(ds["h"][j]), 2),
            "accuracy": round(float(ds["acc_h"][j]), 2),
            "altitude_accuracy": round(float(ds["acc_v"][j]), 2) if math.isfinite(ds["acc_v"][j]) else None,
            "speed": round(sp, 3) if math.isfinite(sp) and sp >= 0 else None,
            "heading": round(crs, 2) if math.isfinite(crs) and crs < 360.0 else None, "seq": j}})
    add(blackout[0], {"ctl": "blackout", "on": True}, 2)
    add(blackout[1], {"ctl": "blackout", "on": False}, 2)
    recs.sort(key=lambda r: (r[0], r[1]))
    out = []
    for ts, _, rec in recs:
        r = {"rx": round(EPOCH0_MS / 1000.0 + ts + 0.02, 3)}
        if "pkt" in rec:
            r["src"] = "ws"
        r.update(rec)
        out.append(r)
    return out


def write_session_fixture(path: str | Path = DEFAULT_PATH, **kw) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8", newline="\n") as fh:
        for r in session_records(**kw):
            fh.write(json.dumps(r, separators=(",", ":")) + "\n")
    return p
