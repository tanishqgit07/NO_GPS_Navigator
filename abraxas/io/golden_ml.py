"""Golden files for the ML speed stage (rung 3) of the Python <-> C++ parity harness. SIMULATION only.

Same stream as ``abraxas.io.golden`` (urban canyon, seed 7, 80 s, 30 s GNSS blackout; IMU rounded to float32).
The production model (``models/speed_q.npz``) is never used here: it is not committed and nothing derived from it
may be. Instead a small *golden model* is fitted on this stream alone (25 trees of depth 3 per quantile, seeded).
It is a test fixture with no accuracy claim; it only has to exercise every code path of the C++ port.

Files in ``tests/golden/ml``:

* ``model.abxm``: the golden model as an ABXM asset (``abraxas.ml.asset``), the same format the app ships.
* ``features.csv``: feature rows (1 Hz on the uniform stream, plus a short stream with jittered timestamps that takes
  the resampling path), each with its context, the raw quantile outputs and the calibrated interval.
* ``records.csv``, ``states.csv``, ``updates.csv``: a full rung-3 ``FusionEngine`` run (formats as in
  ``tests/golden``), ``ml.csv``: every ML prediction with its gate decision.
* ``manifest.json``: hashes, counts and tolerances.

The dt_jitter_ms feature is zeroed in the golden training rows, so no tree can split on the ~1e-13 ms timestamp
rounding noise of the uniform stream (the production model never splits on it either).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from abraxas.config import config_hash, default_config, make_rng
from abraxas.io.golden import REFERENCE_SOURCES as RUNG2_SOURCES
from abraxas.io.golden import SEED, STATE_EVERY, _row, build_inputs, hx

RUNG = 3
FEATURE_ROW_EVERY = 10  # extract rows (10 Hz) -> features.csv at 1 Hz
JITTER_SAMPLES = 1500
JITTER_MAX_S = 0.002
JITTER_STRIDE = 100
GOLDEN_MODEL = dict(n_estimators=25, learning_rate=0.1, max_depth=3, subsample=0.8, min_samples_leaf=10)
GOLDEN_CQR_Q = 0.15  # fixture value (no calibration split exists for a golden model)
SIZE_BUDGET = 400_000
TOLERANCES = {
    "feature_rel": 1e-9, "feature_atol": 1e-12, "prediction": "identical (given the Python feature row)",
    "state_rel": 1e-9, "P_rel": 1e-9, "atol": 1e-12, "ml_q_rel": 1e-9, "ml_decisions": "identical",
    "gate_decisions": "identical", "modes": "identical",
}
FILES = ("model.abxm", "features.csv", "records.csv", "states.csv", "updates.csv", "ml.csv", "manifest.json")
REFERENCE_SOURCES = RUNG2_SOURCES + ("abraxas/ml/features.py", "abraxas/ml/model.py", "abraxas/ml/gate.py",
                                     "abraxas/ml/asset.py", "abraxas/io/golden_ml.py")


def _context(k: int, ds, C_db: np.ndarray):
    """Deterministic, varied contexts for the standalone feature rows (mount usable 3/4 of the time)."""
    from abraxas.ml.features import Context

    v = ds["truth_v_fwd"]
    return Context(t_since_gnss_loss_s=(k % 3000) * 0.01, last_gnss_speed_mps=float(v[(k // 100) * 100]) if k >= 500
                   else np.nan, zupt_active=bool(abs(float(v[k])) < 0.1), C_db=C_db,
                   mount_ok=(k // 1000) % 4 != 3)


def _ctx_cols(c) -> list:
    C = c.C_db if c.C_db is not None else np.full((3, 3), np.nan)
    return [float(c.mount_ok), float(c.zupt_active), c.t_since_gnss_loss_s, c.last_gnss_speed_mps, *C.ravel()]


def golden_model(ds, t, f, w, fixed: bytes | None = None):
    """Fit the golden quantile model on this stream; returns (NumpyQuantileModel, feature rows, contexts).
    With ``fixed`` (ABXM bytes) that model is used instead of a new fit (cross-platform check)."""
    from abraxas.ml.features import IDX, extract_batch
    from abraxas.ml.model import NumpyQuantileModel, QuantileSpeedModel

    C_db = np.asarray(ds["C_db"], dtype=float)
    ctx = {}

    def contexts(k):
        ctx[k] = _context(k, ds, C_db)
        return ctx[k]

    ks, X = extract_batch(t, f, w, stride=10, contexts=contexts)
    if fixed is not None:
        from abraxas.ml.asset import from_bytes

        return from_bytes(fixed), ks, X, [ctx[k] for k in ks]
    Xt = X.copy()
    Xt[:, IDX["dt_jitter_ms"]] = 0.0
    qm = QuantileSpeedModel(seed=SEED, **GOLDEN_MODEL).fit(Xt, ds["truth_v_fwd"][ks].astype(float))
    arrays = qm.tree_arrays()
    from abraxas.ml.features import FEATURE_NAMES, FEATURE_VERSION

    arrays.update(quantiles=np.array(qm.quantiles, dtype=float), impute=np.asarray(qm.impute, dtype=float),
                  feature_version=np.array(FEATURE_VERSION), feature_names=np.array(FEATURE_NAMES),
                  manifest_hash=np.array("golden-fixture"), cqr_q=np.array(GOLDEN_CQR_Q),
                  n_models=np.array(len(qm.models)))
    return NumpyQuantileModel(arrays), ks, X, [ctx[k] for k in ks]


def _feature_rows(model, seg: int, ks, X, ctxs, every: int) -> list[str]:
    raw = model.predict_raw(X)
    q = model.interval(X)
    return [_row([str(seg), str(int(ks[i])), *_ctx_cols(ctxs[i]), *X[i], *raw[i], *q[i]])
            for i in range(0, len(ks), every)]


def _jitter_rows(model, ds, t, f, w) -> list[str]:
    from abraxas.ml.features import extract_batch

    rng = make_rng(SEED)
    n = JITTER_SAMPLES
    tj = t[:n] + rng.uniform(-JITTER_MAX_S, JITTER_MAX_S, n)
    if not np.all(np.diff(tj) > 0):
        raise AssertionError("jittered timestamps must stay increasing")
    C_db = np.asarray(ds["C_db"], dtype=float)
    ctx = {}

    def contexts(k):
        ctx[k] = _context(k, ds, C_db)
        return ctx[k]

    ks, X = extract_batch(tj, f[:n], w[:n], stride=JITTER_STRIDE, contexts=contexts)
    return tj, _feature_rows(model, 1, ks, X, [ctx[k] for k in ks], 1)


def run_rung3(cfg, model, t, f, w, fixes, ltp):
    """``golden.run_reference`` for rung 3 (same push order), plus the ML log."""
    from abraxas.fusion import FusionEngine, FusionFlags

    eng = FusionEngine(cfg, FusionFlags.rung(RUNG), model=model, ltp=ltp, fs=cfg.sim.imu_rate_hz)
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
                                                              np.diag(e.P).copy())))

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
    if not eng.ml.enabled:
        raise AssertionError(f"golden rung 3 ran without ML: {eng.ml.log.events}")
    return eng, records, states


def source_hash(root: Path | None = None) -> str:
    root = root or Path(__file__).resolve().parents[2]
    h = hashlib.sha256()
    for rel in REFERENCE_SOURCES:
        h.update(rel.encode())
        h.update((root / rel).read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()


def generate(fixed_model: bytes | None = None) -> dict[str, bytes]:
    from abraxas.ml.asset import fnv1a64, to_bytes
    from abraxas.ml.features import FEATURE_VERSION, N_FEATURES

    cfg = default_config()
    ds, t, f, w, fixes, dt = build_inputs(cfg)
    model, ks, X, ctxs = golden_model(ds, t, f, w, fixed=fixed_model)
    asset = to_bytes(model)
    files: dict[str, bytes] = {"model.abxm": asset}

    feat = _feature_rows(model, 0, ks, X, ctxs, FEATURE_ROW_EVERY)
    tj, jit = _jitter_rows(model, ds, t, f, w)
    head = ("# segment (0 golden imu.csv at t_k = k*dt, 1 the first jitter_samples of it at the jitter_t times "
            "on the next line), k (row ends at sample k), mount_ok, zupt_active, t_since_gnss_loss_s, "
            f"last_gnss_speed_mps, C_db (9, row-major), features ({N_FEATURES}, FEATURE_NAMES order), raw q (3, model "
            "order), interval (3: q10-Q, q50, q90+Q)\n")
    jt = "jitter_t," + ",".join(hx(v) for v in tj) + "\n"
    files["features.csv"] = (head + jt + "\n".join(feat + jit) + "\n").encode()

    eng, records, states = run_rung3(cfg, model, t, f, w, fixes, ds.ltp)
    files["records.csv"] = ("# every 10 Hz record: tick,t,mode,stationary,nhc_on,mount_ok,has_output\n"
                            + "\n".join(f"{r[0]},{hx(r[1])},{r[2]},{r[3]},{r[4]},{r[5]},{r[6]}" for r in records)
                            + "\n").encode()
    st_rows = []
    last = len(states) - 1
    for tick, tt, o, ex in states:
        if tick % STATE_EVERY == 0 or tick == last:
            if o is None:
                outv = [np.nan] * 13
            else:
                P = o.P_pos
                outv = [o.lat, o.lon, o.h, *o.p_enu, *o.v_enu, o.heading_deg, P[0, 1], P[0, 2], P[1, 2]]
            exv = [np.nan] * 39 if ex is None else [*ex[0], *ex[1], *ex[2], *ex[3], *ex[4], *ex[5], *ex[6]]
            st_rows.append(_row([str(tick), tt, *outv, *exv]))
    files["states.csv"] = ("# tick,t,lat,lon,h,pE,pN,pU,vE,vN,vU,heading,Ppos01,Ppos02,Ppos12 (FusionOutput) | "
                           "p3,v3,q4,ba3,bg3,gb3,Pdiag20 (filter)\n" + "\n".join(st_rows) + "\n").encode()
    files["updates.csv"] = ("# t,name,nis,m,accepted (every update and reset, in order)\n"
                            + "\n".join(f"{hx(u[0])},{u[1]},{hx(u[2])},{u[3]},{int(bool(u[4]))}"
                                        for u in eng.nav.log.updates) + "\n").encode()
    rows = eng.ml.log.rows
    files["ml.csv"] = ("# every ML prediction: t,q10,q50,q90,sigma,nis,decision,reason\n"
                       + "\n".join(_row([*r[:6], r[6], r[7]]) for r in rows) + "\n").encode()
    dec = {d: sum(1 for r in rows if r[6] == d) for d in ("accept", "downweight", "reject")}
    a = ds["anchor"]
    manifest = {
        "label": "SIMULATION", "rung": RUNG, "seed": SEED, "dt": hx(dt), "imu_rate_hz": cfg.sim.imu_rate_hz,
        "n_imu": len(t), "n_gnss": len(fixes), "n_records": len(records), "anchor_lat_lon_h": [hx(v) for v in a],
        "inputs": "../imu.csv and ../gnss.csv (the rung-2 golden stream)",
        "feature_version": FEATURE_VERSION, "n_feature_rows": len(feat), "n_jitter_rows": len(jit),
        "jitter_samples": JITTER_SAMPLES, "jitter_stride": JITTER_STRIDE,
        "model": {"what": "golden test fixture fitted on this stream only; not the production model",
                  "params": GOLDEN_MODEL, "cqr_q": GOLDEN_CQR_Q, "abxm_fnv1a64": f"{fnv1a64(asset):016x}",
                  "abxm_bytes": len(asset), "n_nodes": int(sum(len(tr["left"]) for tr in model.trees))},
        "n_ml": len(rows), "ml_decisions": dec, "config_hash": config_hash(cfg),
        "reference_source_sha256": source_hash(), "tolerances": TOLERANCES, "state_every_records": STATE_EVERY,
        "push_order": "fixes with t_fix < t_k are pushed before IMU sample k; one IMU sample per push",
    }
    files["manifest.json"] = (json.dumps(manifest, indent=1, sort_keys=True) + "\n").encode()
    return files


def numeric_mismatches(out: Path) -> list[str]:
    """Cross-platform check of tests/golden/ml when bytes differ. Fitting the fixture model (scikit-learn trees) can
    differ in the last bits between operating systems, so the trace is regenerated with the *committed* model; every
    feature, prediction, state, update and gate decision is then compared like the rung-2 golden files."""
    from abraxas.io.golden import compare_numeric

    out = Path(out)
    files = {n: b.decode("utf-8") for n, b in generate(fixed_model=(out / "model.abxm").read_bytes()).items()
             if n != "model.abxm"}
    return [f"ml/{m}" for m in compare_numeric(files, out)]


def export_golden_ml(out: Path, check: bool = False) -> list[str]:
    """Write the ML golden files (or, with ``check``, return the names that differ from a fresh export)."""
    files = generate()
    out = Path(out)
    if check:
        return [n for n, b in files.items() if not (out / n).exists() or (out / n).read_bytes() != b]
    out.mkdir(parents=True, exist_ok=True)
    for name, b in files.items():
        (out / name).write_bytes(b)
    return list(files)
