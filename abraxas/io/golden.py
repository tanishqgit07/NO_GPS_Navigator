"""Golden files for the Python <-> C++ parity harness (PLAYBOOK 6.3/6.6, MATH.md §12). SIMULATION only.

A seeded urban-canyon run (seed 7, first 80 s, with a 30 s GNSS blackout cut into the fix stream) is pushed through
the Python ``FusionEngine`` (rung 2: ESKF + ZUPT/ZARU + NHC + online mount, Taylor discretization) one IMU sample at
a time, the way the phone and the C++ engine receive it. Every value is written as an exact hex float, so parity
failures can only come from the code, never from the file format.

* IMU values are rounded to float32 first. Phones deliver float32 samples, and the shorter hex strings keep the
  committed fixture under the 1 MB budget. Python and C++ both consume exactly these values.
* IMU time is implicit: ``t_k = k * dt`` (``numpy.arange`` gives the same doubles; asserted here).
* Files: ``imu.csv``, ``gnss.csv`` (inputs), ``records.csv`` (every 10 Hz record), ``states.csv`` (state + P diagonal
  every 10th record and the last), ``full_p.csv`` (the full 20x20 P every 20 s and at the end), ``updates.csv``
  (NIS and gate decision of every update), ``ins.csv`` (INS-only segment), ``hexfloat_edges.csv`` (PAR-05) and
  ``manifest.json`` (seed, config hash, reference-source hash, tolerances).
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np

from abraxas.config import config_hash, default_config

SCENARIO = "urban_canyon"
SEED = 7
T_END_S = 80.0
BLACKOUT_S = (40.0, 70.0)
RUNG = 2
STATE_EVERY = 10  # records (10 Hz) -> states.csv at 1 Hz
FULL_P_EVERY = 200  # records -> every 20 s
INS_START = 2000  # INS-only segment: samples [INS_START, INS_START + INS_STEPS]
INS_STEPS = 3000
INS_CHECK_EVERY = 100
TOLERANCES = {
    "ins_step_rel": 1e-12, "ins_run_rel": 1e-9, "state_rel": 1e-9, "P_rel": 1e-9, "atol": 1e-12,
    "gate_decisions": "identical", "modes": "identical",
}
FILES = ("imu.csv", "gnss.csv", "records.csv", "states.csv", "full_p.csv", "updates.csv", "ins.csv",
         "hexfloat_edges.csv", "manifest.json")
REFERENCE_SOURCES = ("abraxas/config.py", "abraxas/frames.py", "abraxas/fusion.py", "abraxas/nav/_so3.py",
                     "abraxas/nav/ins.py", "abraxas/nav/eskf.py", "abraxas/nav/constraints.py",
                     "abraxas/nav/mount.py", "abraxas/nav/navigator.py", "abraxas/io/golden.py")


def hx(x: float) -> str:
    """Exact hex float with trailing mantissa zeros removed (valid for float.fromhex, strtod and parseDouble)."""
    x = float(x)
    if math.isnan(x):
        return "nan"
    if math.isinf(x):
        return "inf" if x > 0 else "-inf"
    h = x.hex()
    mant, exp = h.split("p")
    if "." in mant:
        head, frac = mant.split(".")
        frac = frac.rstrip("0") or "0"
        mant = f"{head}.{frac}"
    return f"{mant}p{exp}"


def _row(vals) -> str:
    return ",".join(v if isinstance(v, str) else hx(v) for v in vals)


def build_inputs(cfg=None):
    from abraxas.nav.navigator import fixes_from_dataset
    from abraxas.sim.dataset import simulate

    cfg = cfg or default_config()
    ds, _ = simulate(SCENARIO, SEED, cfg, outage="none")
    dt = 1.0 / cfg.sim.imu_rate_hz
    n = int(np.sum(ds["t_imu"] < T_END_S))
    t = ds["t_imu"][:n]
    if not np.array_equal(t, np.arange(n) * dt):
        raise AssertionError("t_imu is not k*dt; the implicit IMU time column would be wrong")
    f = ds["f_d"][:n].astype(np.float32).astype(np.float64)
    w = ds["w_d"][:n].astype(np.float32).astype(np.float64)
    b0, b1 = BLACKOUT_S
    fixes = [fx for fx in fixes_from_dataset(ds) if fx.t < T_END_S and not (b0 <= fx.t < b1)]
    return ds, t, f, w, fixes, dt


def run_reference(cfg, t, f, w, fixes, ltp):
    """Push events in time order (fixes before the first IMU sample at or after them), one IMU sample per call."""
    from abraxas.fusion import FusionEngine, FusionFlags

    eng = FusionEngine(cfg, FusionFlags.rung(RUNG), ltp=ltp, fs=cfg.sim.imu_rate_hz)
    nav = eng.nav
    orig = nav.on_record
    records, states = [], []

    def hook(nv):
        n_before = len(eng._out)
        orig(nv)
        has_out = len(eng._out) > n_before
        tick = len(records)
        records.append((tick, nv.t, int(nv.mode), int(bool(nv.det.stationary)), int(bool(nv.nhc_applied)),
                        int(bool(nv.log.mount_ok[-1])), int(has_out)))
        o = eng._out[-1] if has_out else None
        e = nv.eskf
        states.append((tick, nv.t, o, None if e is None else (e.x.p.copy(), e.x.v.copy(), e.x.q.copy(),
                                                              e.x.ba.copy(), e.x.bg.copy(), e.gb.copy(),
                                                              np.diag(e.P).copy(), e.P.copy())))

    nav.on_record = hook
    i = 0
    for k in range(len(t)):
        while i < len(fixes) and fixes[i].t < t[k]:
            eng.push_gnss(fixes[i])
            i += 1
        eng.push_imu(t[k:k + 1], f[k:k + 1], w[k:k + 1])
        eng.pop_outputs()
    while i < len(fixes):
        eng.push_gnss(fixes[i])
        i += 1
    eng.finish()
    return eng, records, states


def _ins_rows(cfg, f, w, dt):
    from abraxas.frames import G_N
    from abraxas.nav._so3 import qexp
    from abraxas.nav.ins import NominalState, ins_step

    x = NominalState(p=np.array([10.0, -20.0, 1.5]), v=np.array([6.0, 8.0, 0.1]), q=qexp(np.array([0.02, -0.01, 0.7])),
                     ba=np.array([0.01, -0.02, 0.005]), bg=np.array([1e-4, -2e-4, 5e-5]), t=0.0)
    keep = {s for c in range(0, INS_STEPS + 1, INS_CHECK_EVERY) for s in (c, c + 1) if s <= INS_STEPS}
    rows = []
    C = None
    for s in range(INS_STEPS + 1):
        if s in keep:
            rows.append(_row([str(s), *x.p, *x.v, *x.q]))
        if s == INS_STEPS:
            break
        k = INS_START + s
        x, C = ins_step(x, f[k], w[k], f[k + 1], w[k + 1], dt, G_N, C)
    head = ("# INS-only segment (ins_step chained). x0: p v q ba bg t on the next line; rows: step,p,v,q\n"
            f"# start_sample={INS_START}\n")
    x0 = NominalState(p=np.array([10.0, -20.0, 1.5]), v=np.array([6.0, 8.0, 0.1]),
                      q=qexp(np.array([0.02, -0.01, 0.7])), ba=np.array([0.01, -0.02, 0.005]),
                      bg=np.array([1e-4, -2e-4, 5e-5]))
    head += "x0," + _row([*x0.p, *x0.v, *x0.q, *x0.ba, *x0.bg]) + "\n"
    return head + "\n".join(rows) + "\n"


def _edges() -> str:
    vals = [0.0, -0.0, 1.0, -1.0, math.pi, 5e-324, 2.2250738585072009e-308, 2.2250738585072014e-308, 1e308,
            1.7976931348623157e308, -2.5e-300, 0.1, 1.0 / 3.0, 123456789.123456789]
    out = ["# hex,bits (IEEE-754 binary64 pattern) for the PAR-05 round trip"]
    for v in vals:
        out.append(f"{hx(v)},{np.float64(v).view(np.uint64):016x}")
    return "\n".join(out) + "\n"


def source_hash(root: Path | None = None) -> str:
    root = root or Path(__file__).resolve().parents[2]
    h = hashlib.sha256()
    for rel in REFERENCE_SOURCES:
        h.update(rel.encode())
        h.update((root / rel).read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()


def generate() -> dict[str, str]:
    cfg = default_config()
    ds, t, f, w, fixes, dt = build_inputs(cfg)
    eng, records, states = run_reference(cfg, t, f, w, fixes, ds.ltp)
    files: dict[str, str] = {}
    files["imu.csv"] = ("# SIMULATION IMU (device frame, float32-representable). t_k = k*dt. f_x,f_y,f_z,w_x,w_y,w_z\n"
                        + "\n".join(_row(np.r_[f[k], w[k]]) for k in range(len(t))) + "\n")
    files["gnss.csv"] = ("# SIMULATION GNSS fixes in ENU (anchor in manifest). t,e,n,u,acc_h,acc_v,speed,course_deg\n"
                         + "\n".join(_row([fx.t, *fx.p, fx.acc_h, fx.acc_v, fx.speed, fx.course_deg])
                                     for fx in fixes) + "\n")
    files["records.csv"] = ("# every 10 Hz record: tick,t,mode,stationary,nhc_on,mount_ok,has_output\n"
                            + "\n".join(f"{r[0]},{hx(r[1])},{r[2]},{r[3]},{r[4]},{r[5]},{r[6]}" for r in records)
                            + "\n")
    st_rows, p_rows = [], []
    last = len(states) - 1
    for tick, tt, o, ex in states:
        if tick % STATE_EVERY == 0 or tick == last:
            if o is None:
                outv = [math.nan] * 10 + [math.nan] * 3
            else:
                P = o.P_pos
                outv = [o.lat, o.lon, o.h, *o.p_enu, *o.v_enu, o.heading_deg, P[0, 1], P[0, 2], P[1, 2]]
            if ex is None:
                exv = [math.nan] * (3 + 3 + 4 + 3 + 3 + 3 + 20)
            else:
                exv = [*ex[0], *ex[1], *ex[2], *ex[3], *ex[4], *ex[5], *ex[6]]
            st_rows.append(_row([str(tick), tt, *outv, *exv]))
        if ex is not None and (tick % FULL_P_EVERY == 0 or tick == last):
            p_rows.append(_row([str(tick), *ex[7].ravel()]))
    files["states.csv"] = ("# tick,t,lat,lon,h,pE,pN,pU,vE,vN,vU,heading,Ppos01,Ppos02,Ppos12 (FusionOutput) | "
                           "p3,v3,q4,ba3,bg3,gb3,Pdiag20 (filter)\n" + "\n".join(st_rows) + "\n")
    files["full_p.csv"] = "# tick,P (20x20 row-major)\n" + "\n".join(p_rows) + "\n"
    files["updates.csv"] = ("# t,name,nis,m,accepted (every update and reset, in order)\n"
                            + "\n".join(f"{hx(u[0])},{u[1]},{hx(u[2])},{u[3]},{int(bool(u[4]))}"
                                        for u in eng.nav.log.updates) + "\n")
    files["ins.csv"] = _ins_rows(cfg, f, w, dt)
    files["hexfloat_edges.csv"] = _edges()
    a = ds["anchor"]
    manifest = {
        "label": "SIMULATION", "scenario": SCENARIO, "seed": SEED, "t_end_s": T_END_S, "blackout_s": list(BLACKOUT_S),
        "rung": RUNG, "dt": hx(dt), "imu_rate_hz": cfg.sim.imu_rate_hz, "n_imu": len(t), "n_gnss": len(fixes),
        "n_records": len(records), "anchor_lat_lon_h": [hx(a[0]), hx(a[1]), hx(a[2])],
        "imu_precision": "float32", "discretization": cfg.eskf.discretization,
        "state_every_records": STATE_EVERY, "full_p_every_records": FULL_P_EVERY,
        "ins_segment": {"start_sample": INS_START, "steps": INS_STEPS, "check_every": INS_CHECK_EVERY},
        "config_hash": config_hash(cfg), "reference_source_sha256": source_hash(), "tolerances": TOLERANCES,
        "push_order": "fixes with t_fix < t_k are pushed before IMU sample k; one IMU sample per push",
        "measured": "printed by cpp test_parity and recorded in docs/MATH.md §12 (per compiler / ABI)",
    }
    files["manifest.json"] = json.dumps(manifest, indent=1, sort_keys=True) + "\n"
    return files


CROSS_PLATFORM_REL = 1e-6  # libm / BLAS last-bit differences between OSes, amplified through 80 s of filtering
CROSS_PLATFORM_ATOL = 1e-9


def _num(cell: str) -> float | None:
    try:
        return float.fromhex(cell) if "0x" in cell else float(cell)
    except ValueError:
        return None


def numeric_mismatches(out: Path, rel: float = CROSS_PLATFORM_REL, atol: float = CROSS_PLATFORM_ATOL) -> list[str]:
    """Compare committed golden files with a fresh export cell by cell: numbers within ``rel``/``atol``, everything
    else (modes, gate decisions, counts, names) exactly. Used when bytes differ on another OS."""
    return compare_numeric(generate(), out, rel, atol)


def compare_numeric(files: dict[str, str], out: Path, rel: float = CROSS_PLATFORM_REL,
                    atol: float = CROSS_PLATFORM_ATOL, ignore_keys: tuple[str, ...] = ()) -> list[str]:
    """Cell-by-cell comparison of freshly generated text files (CSV or JSON) with the committed ones in ``out``.
    JSON keys whose dotted path ends with one of ``ignore_keys`` are skipped (byte hashes of other files)."""
    import json
    import math

    bad: list[str] = []

    def cmp(name: str, where: str, a: str, b: str) -> None:
        x, y = _num(a), _num(b)
        if x is None or y is None:
            if a != b:
                bad.append(f"{name}:{where}: {a!r} != {b!r}")
            return
        if math.isnan(x) or math.isnan(y):
            if not (math.isnan(x) and math.isnan(y)):
                bad.append(f"{name}:{where}: {a} vs {b}")
            return
        if abs(x - y) > atol + rel * max(abs(x), abs(y)):
            bad.append(f"{name}:{where}: {x!r} vs {y!r}")

    def walk(name: str, where: str, a, b) -> None:
        if ignore_keys and where.endswith(ignore_keys):
            return
        if isinstance(a, dict) and isinstance(b, dict):
            if sorted(a) != sorted(b):
                bad.append(f"{name}:{where}: keys differ")
                return
            for k in sorted(a):
                walk(name, f"{where}.{k}", a[k], b[k])
        elif isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
            for i, (u, v) in enumerate(zip(a, b, strict=True)):
                walk(name, f"{where}[{i}]", u, v)
        else:
            cmp(name, where, str(a), str(b))

    for name, text in files.items():
        p = Path(out) / name
        if not p.exists():
            bad.append(f"{name}: missing")
            continue
        old = p.read_text(encoding="utf-8")
        if name.endswith(".json"):
            walk(name, "", json.loads(old), json.loads(text))
            continue
        la, lb = old.splitlines(), text.splitlines()
        if len(la) != len(lb):
            bad.append(f"{name}: {len(la)} vs {len(lb)} lines")
            continue
        for i, (ra, rb) in enumerate(zip(la, lb, strict=True)):
            ca, cb = ra.split(","), rb.split(",")
            if len(ca) != len(cb):
                bad.append(f"{name}:{i + 1}: column count")
                continue
            for j, (u, v) in enumerate(zip(ca, cb, strict=True)):
                cmp(name, f"{i + 1}:{j + 1}", u, v)
    return bad


def export_golden(out: Path, check: bool = False) -> list[str]:
    """Write the golden files (or, with ``check``, return the names that differ from a fresh export)."""
    files = generate()
    out = Path(out)
    if check:
        diff = []
        for name, text in files.items():
            p = out / name
            if not p.exists() or p.read_bytes() != text.encode("utf-8"):
                diff.append(name)
        return diff
    out.mkdir(parents=True, exist_ok=True)
    for name, text in files.items():
        (out / name).write_bytes(text.encode("utf-8"))
    return list(files)
