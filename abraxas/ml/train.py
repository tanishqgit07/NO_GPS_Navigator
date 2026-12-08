"""Speed-model dataset building, training, interval calibration and evaluation (MATH.md §10).

Split rule (P-11): per scenario, seeds 0-29 train, 30-39 validation, 40-49 test. ``split_of`` is the only split
function in the code base; every row carries its route id, so leakage is checked by construction and by tests.
"""

from __future__ import annotations

import hashlib
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from abraxas.config import SCENARIOS, AbraxasConfig, config_hash, default_config, from_dict
from abraxas.ml.features import FEATURE_NAMES, FEATURE_VERSION

SPLITS = ("train", "val", "test")
ARRAY_KEYS = ("X", "y", "route_id", "seed", "scenario", "t", "nav_speed", "t_since_loss")


class LeakageError(RuntimeError):
    """A route or seed appears in more than one split."""


def route_id(scenario: str, seed: int) -> str:
    return f"{scenario}-{int(seed):05d}"


def parse_route_id(rid: str) -> tuple[str, int]:
    scenario, seed = rid.rsplit("-", 1)
    if scenario not in SCENARIOS:
        raise ValueError(f"unknown scenario in route id {rid!r}")
    return scenario, int(seed)


def split_of(rid: str, cfg: AbraxasConfig | None = None) -> str:
    """The split a route belongs to (the only split function in the code base)."""
    ev = (cfg or default_config()).eval
    _, seed = parse_route_id(rid)
    for name, (a, b) in zip(SPLITS, (ev.train_seeds, ev.val_seeds, ev.test_seeds), strict=True):
        if a <= seed < b:
            return name
    raise ValueError(f"seed {seed} of {rid!r} is in no split")


def routes_of(split: str, cfg: AbraxasConfig | None = None) -> list[str]:
    ev = (cfg or default_config()).eval
    a, b = dict(zip(SPLITS, (ev.train_seeds, ev.val_seeds, ev.test_seeds), strict=True))[split]
    return [route_id(sc, s) for sc in ev.scenarios for s in range(a, b)]


def check_disjoint(route_sets: dict[str, list[str] | np.ndarray], cfg: AbraxasConfig | None = None) -> None:
    """Raise LeakageError unless routes and seeds are pairwise disjoint and every route maps to its split."""
    sets = {k: set(map(str, v)) for k, v in route_sets.items()}
    names = list(sets)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            if sets[a] & sets[b]:
                raise LeakageError(f"routes in both {a} and {b}: {sorted(sets[a] & sets[b])[:5]}")
            sa = {parse_route_id(r)[1] for r in sets[a]}
            sb = {parse_route_id(r)[1] for r in sets[b]}
            if sa & sb:
                raise LeakageError(f"seeds in both {a} and {b}: {sorted(sa & sb)[:5]}")
    for name, rs in sets.items():
        bad = [r for r in rs if split_of(r, cfg) != name]
        if bad:
            raise LeakageError(f"{len(bad)} routes stored under {name} belong elsewhere, e.g. {bad[0]}")


# ---------------------------------------------------------------------------------------------- rows of one route
def route_rows(scenario: str, seed: int, cfg_dict: dict | None = None) -> dict[str, np.ndarray]:
    """Run the R1 navigator (no ML) over a training-outage simulation; one row per 10 Hz tick in GNSS denial."""
    from abraxas.nav.navigator import NavOptions, run_dataset
    from abraxas.sim.dataset import simulate

    cfg = from_dict(cfg_dict) if cfg_dict is not None else default_config()
    ds, _ = simulate(scenario, seed, cfg, outage="training")
    t_aid = cfg.fusion.t_aid_s
    X, k_rows, nav_v, since = [], [], [], []

    def hook(nav, k):
        if nav.eskf is None or not nav.features.ready or nav.t - nav._last_gnss_accept_t <= t_aid:
            return
        ctx = nav.context()
        X.append(nav.features.compute(ctx))
        k_rows.append(k)
        nav_v.append(nav.forward_speed())
        since.append(ctx.t_since_gnss_loss_s)

    run_dataset(ds, cfg, NavOptions(features=True), hooks=[hook])
    k = np.asarray(k_rows, dtype=int)
    n = len(k)
    return {
        "X": np.asarray(X, dtype=float).reshape(n, len(FEATURE_NAMES)),
        "y": ds["truth_v_fwd"][k].astype(float),
        "route_id": np.array([route_id(scenario, seed)] * n),
        "seed": np.full(n, seed, dtype=int),
        "scenario": np.array([scenario] * n),
        "t": ds["t_imu"][k].astype(float),
        "nav_speed": np.asarray(nav_v, dtype=float),
        "t_since_loss": np.asarray(since, dtype=float),
    }


def _route_worker(args):
    return route_rows(*args)


def _hash_arrays(d: dict[str, np.ndarray]) -> str:
    h = hashlib.sha256()
    for k in ARRAY_KEYS:
        a = np.ascontiguousarray(d[k])
        h.update(k.encode())
        h.update(a.tobytes() if a.dtype.kind != "U" else "\x00".join(a.tolist()).encode())
    return h.hexdigest()


def build_split(split: str, cfg: AbraxasConfig | None = None, routes: list[str] | None = None,
                workers: int | None = None) -> dict[str, Any]:
    """Feature table of one split. ``routes`` restricts it to a subset (tests); they must belong to the split."""
    cfg = cfg or default_config()
    routes = routes if routes is not None else routes_of(split, cfg)
    bad = [r for r in routes if split_of(r, cfg) != split]
    if bad:
        raise LeakageError(f"{bad[0]} requested for split {split!r} but belongs to {split_of(bad[0], cfg)!r}")
    jobs = [(*parse_route_id(r), cfg.to_dict()) for r in routes]
    workers = workers or int(os.environ.get("ABRAXAS_WORKERS", "0")) or max(1, (os.cpu_count() or 2) - 1)
    if workers == 1 or len(jobs) == 1:
        parts = [_route_worker(j) for j in jobs]
    else:
        with ProcessPoolExecutor(max_workers=min(workers, len(jobs))) as ex:
            parts = list(ex.map(_route_worker, jobs))
    out = {k: np.concatenate([p[k] for p in parts]) for k in ARRAY_KEYS}
    out["split"] = split
    out["routes"] = list(routes)
    out["feature_version"] = FEATURE_VERSION
    out["hash"] = _hash_arrays(out)
    return out


def verify_rows(data: dict[str, Any], cfg: AbraxasConfig | None = None) -> None:
    """Every row's route maps to the table's split (ML-07)."""
    split = data["split"]
    bad = {r for r in np.unique(data["route_id"]) if split_of(str(r), cfg) != split}
    if bad:
        raise LeakageError(f"rows of {sorted(bad)[:3]} found in split {split!r}")


def save_split(data: dict[str, Any], out_dir: str | Path, cfg: AbraxasConfig | None = None) -> Path:
    cfg = cfg or default_config()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{data['split']}.npz"
    np.savez_compressed(path, **{k: data[k] for k in ARRAY_KEYS})
    manifest = {"split": data["split"], "routes": data["routes"], "n_rows": int(len(data["y"])),
                "feature_version": data["feature_version"], "feature_names": list(FEATURE_NAMES),
                "hash": data["hash"], "config_hash": config_hash(cfg), "label": "SIMULATION"}
    (out / f"{data['split']}.manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    return path


def load_split(split: str, data_dir: str | Path, cfg: AbraxasConfig | None = None) -> dict[str, Any]:
    d = Path(data_dir)
    path = d / f"{split}.npz"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: build the datasets first with `abraxas train --build-only`")
    man = json.loads((d / f"{split}.manifest.json").read_text(encoding="utf-8"))
    with np.load(path, allow_pickle=False) as z:
        data: dict[str, Any] = {k: z[k] for k in ARRAY_KEYS}
    data.update(split=split, routes=man["routes"], feature_version=man["feature_version"], hash=man["hash"])
    if man["feature_version"] != FEATURE_VERSION:
        raise ValueError(f"{path} has features v{man['feature_version']}, code has v{FEATURE_VERSION}: rebuild")
    if _hash_arrays(data) != man["hash"]:
        raise ValueError(f"{path} does not match its manifest hash")
    verify_rows(data, cfg)
    return data


def build_all(out_dir: str | Path, cfg: AbraxasConfig | None = None, splits=SPLITS) -> dict[str, dict]:
    cfg = cfg or default_config()
    check_disjoint({s: routes_of(s, cfg) for s in SPLITS}, cfg)
    res = {}
    for s in splits:
        res[s] = build_split(s, cfg)
        verify_rows(res[s], cfg)
        save_split(res[s], out_dir, cfg)
    return res


# ---------------------------------------------------------------------------------------------- training (part B)
GRID_LR = (0.05, 0.1)
GRID_DEPTH = (3, 4)
GRID_N = (100, 200, 300)
CQR_ALPHA = 0.2
TIME_BINS_S = (0.0, 10.0, 30.0, 60.0, 120.0, np.inf)
MIN_ROUTES_WARN = 10


def pinball(y: np.ndarray, q: np.ndarray, a: float) -> float:
    d = y - q
    return float(np.mean(np.maximum(a * d, (a - 1) * d)))


def conformal_quantile(E: np.ndarray, alpha: float = CQR_ALPHA) -> float:
    """The ceil((n+1)(1-alpha))/n empirical quantile of the conformity scores E."""
    E = np.sort(np.asarray(E, dtype=float))
    n = len(E)
    k = int(np.ceil((n + 1) * (1 - alpha)))
    return float(E[min(k, n) - 1])


def cqr_correction(y: np.ndarray, lo: np.ndarray, hi: np.ndarray, alpha: float = CQR_ALPHA) -> float:
    """Split-conformal (CQR) correction from the scores max(lo-y, y-hi)."""
    return conformal_quantile(np.maximum(lo - y, y - hi), alpha)


def _fit_worker(args):
    from sklearn.ensemble import GradientBoostingRegressor

    Xi, y, alpha, params, rs = args
    m = GradientBoostingRegressor(loss="quantile", alpha=alpha, random_state=rs, **params)
    return m.fit(Xi, y)


def _truncate(m, n: int):
    import copy

    m = copy.deepcopy(m)
    m.estimators_ = m.estimators_[:n]
    m.train_score_ = m.train_score_[:n]
    m.n_estimators_ = n
    m.n_estimators = n
    return m


def _git_commit() -> str:
    import subprocess

    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True,
                              cwd=Path(__file__).resolve().parents[2]).stdout.strip()
    except Exception:  # not a checkout (e.g. an installed wheel)
        return "unknown"


def _subset(d: dict[str, Any], m: np.ndarray) -> dict[str, Any]:
    return {k: (d[k][m] if isinstance(d[k], np.ndarray) and len(d[k]) == len(m) else d[k]) for k in d}


def _bootstrap_paired(err_a: np.ndarray, err_b: np.ndarray, groups: np.ndarray, n_boot: int, seed: int):
    """Route-blocked paired bootstrap of mean(err_a) - mean(err_b): (estimate, lo, hi)."""
    from abraxas.config import make_rng

    ug, inv = np.unique(groups, return_inverse=True)
    sa = np.bincount(inv, err_a)
    sb = np.bincount(inv, err_b)
    cnt = np.bincount(inv)
    rng = make_rng(seed)
    idx = rng.integers(0, len(ug), size=(n_boot, len(ug)))
    diff = (sa[idx].sum(1) - sb[idx].sum(1)) / cnt[idx].sum(1)
    est = float(err_a.mean() - err_b.mean())
    return est, float(np.percentile(diff, 2.5)), float(np.percentile(diff, 97.5))


def evaluate(model, d: dict[str, Any], cqr_q: float, cfg: AbraxasConfig, seed: int = 0) -> dict[str, Any]:
    """Pinball, interval coverage, q50 error per time-since-loss bin, and the two baselines (MATH.md §10)."""
    q = model.predict(d["X"])
    y = d["y"]
    lo, hi = q[:, 0] - cqr_q, q[:, 2] + cqr_q
    cover = (y >= lo) & (y <= hi)
    cover_raw = (y >= q[:, 0]) & (y <= q[:, 2])
    ae = np.abs(q[:, 1] - y)
    b1 = np.abs(np.nan_to_num(d["X"][:, FEATURE_NAMES.index("last_gnss_speed_mps")], nan=0.0) - y)
    b2 = np.abs(np.nan_to_num(d["nav_speed"], nan=0.0) - y)
    res: dict[str, Any] = {
        "n_rows": int(len(y)), "n_routes": int(len(np.unique(d["route_id"]))),
        "pinball": {str(a): pinball(y, q[:, i], a) for i, a in enumerate(QUANTILES_DEFAULT)},
        "coverage_cqr": float(cover.mean()), "coverage_raw": float(cover_raw.mean()),
        "q50_median_abs_err": float(np.median(ae)), "q50_mae": float(ae.mean()),
        "mean_interval_width": float(np.mean(hi - lo)),
        "baseline_mae": {"B1_last_gnss_speed": float(b1.mean()), "B2_eskf_speed": float(b2.mean())},
    }
    nb = cfg.eval.bootstrap_n
    res["model_minus_B1"] = _bootstrap_paired(ae, b1, d["route_id"], nb, seed)
    res["model_minus_B2"] = _bootstrap_paired(ae, b2, d["route_id"], nb, seed + 1)
    bins = []
    for a, b in zip(TIME_BINS_S[:-1], TIME_BINS_S[1:], strict=True):
        m = (d["t_since_loss"] >= a) & (d["t_since_loss"] < b)
        if m.any():
            bins.append({"t_since_loss_s": [a, b if np.isfinite(b) else None], "n": int(m.sum()),
                         "coverage_cqr": float(cover[m].mean()), "q50_mae": float(ae[m].mean()),
                         "B1_mae": float(b1[m].mean()), "B2_mae": float(b2[m].mean())})
    res["by_time_since_loss"] = bins
    return res


QUANTILES_DEFAULT = (0.1, 0.5, 0.9)


def train_and_select(data_dir: str | Path, out_dir: str | Path, cfg: AbraxasConfig | None = None, seed: int = 0,
                     final: bool = False, grid=None, workers: int | None = None,
                     grid_n: tuple[int, ...] | None = None) -> dict[str, Any]:
    """Grid selection on val-A (val seeds, first half), CQR on val-B (second half); test only with ``final``."""
    import warnings

    from abraxas.config import make_rng, sklearn_random_state
    from abraxas.ml.model import QuantileSpeedModel, apply_impute, impute_constants

    cfg = cfg or default_config()
    mc = cfg.ml
    out = Path(out_dir)
    tr = load_split("train", data_dir, cfg)
    va = load_split("val", data_dir, cfg)
    check_disjoint({"train": tr["routes"], "val": va["routes"]}, cfg)
    n_routes = len(np.unique(tr["route_id"]))
    if n_routes < MIN_ROUTES_WARN:
        warnings.warn(f"only {n_routes} training routes: results are a smoke test, not a model", stacklevel=2)

    rng = make_rng(seed)
    n_take = min(mc.max_train_rows, len(tr["y"]))
    idx = np.sort(rng.choice(len(tr["y"]), size=n_take, replace=False))
    Xtr, ytr = tr["X"][idx], tr["y"][idx]
    impute = impute_constants(Xtr)
    Xi = apply_impute(Xtr, impute)

    vseeds = np.unique(va["seed"])
    half = vseeds[: max(1, len(vseeds) // 2)]
    in_a = np.isin(va["seed"], half)
    va_a, va_b = _subset(va, in_a), _subset(va, ~in_a)
    if not (~in_a).any():  # tiny data: calibrate on the same routes (warned above)
        va_b = va_a

    grid = grid or [(lr, d) for lr in GRID_LR for d in GRID_DEPTH]
    grid_n = tuple(grid_n or GRID_N)
    n_max = max(grid_n)
    rs = [sklearn_random_state(rng) for _ in QUANTILES_DEFAULT]  # one random_state per quantile, shared by the grid
    jobs = [(Xi, ytr, a, dict(n_estimators=n_max, learning_rate=lr, max_depth=dp, subsample=mc.subsample,
                                min_samples_leaf=mc.min_samples_leaf), rs[i])
            for (lr, dp) in grid for i, a in enumerate(QUANTILES_DEFAULT)]
    workers = workers or int(os.environ.get("ABRAXAS_WORKERS", "0")) or max(1, (os.cpu_count() or 2) - 1)
    if workers == 1:
        fitted = [_fit_worker(j) for j in jobs]
    else:
        with ProcessPoolExecutor(max_workers=min(workers, len(jobs))) as ex:
            fitted = list(ex.map(_fit_worker, jobs))

    XA = apply_impute(va_a["X"], impute)
    results = []
    for g, (lr, dp) in enumerate(grid):
        ms = fitted[3 * g: 3 * g + 3]
        staged = [{i + 1: p for i, p in enumerate(m.staged_predict(XA)) if i + 1 in grid_n} for m in ms]
        for n in grid_n:
            q = np.sort(np.column_stack([s[n] for s in staged]), axis=1)
            loss = float(np.mean([pinball(va_a["y"], q[:, i], a) for i, a in enumerate(QUANTILES_DEFAULT)]))
            results.append({"learning_rate": lr, "max_depth": dp, "n_estimators": n, "val_pinball": loss})
    best = min(results, key=lambda r: (r["val_pinball"], r["n_estimators"]))
    g = grid.index((best["learning_rate"], best["max_depth"]))
    model = QuantileSpeedModel(QUANTILES_DEFAULT, n_estimators=best["n_estimators"],
                               learning_rate=best["learning_rate"], max_depth=best["max_depth"],
                               subsample=mc.subsample, min_samples_leaf=mc.min_samples_leaf, seed=seed)
    model.models = [_truncate(m, best["n_estimators"]) for m in fitted[3 * g: 3 * g + 3]]
    model.impute = impute

    qb = model.predict(va_b["X"])
    cqr_q = cqr_correction(va_b["y"], qb[:, 0], qb[:, 2])
    E = np.maximum(qb[:, 0] - va_b["y"], va_b["y"] - qb[:, 2])
    route_max = np.array([E[va_b["route_id"] == r].max() for r in np.unique(va_b["route_id"])])
    cqr_route = conformal_quantile(route_max)  # one score per route: whole-route 80 % coverage (recorded only)

    out.mkdir(parents=True, exist_ok=True)
    model_path = model.export_numpy(out / "speed_q.npz", manifest_hash=tr["hash"], cqr_q=cqr_q)
    from abraxas.ml.model import NumpyQuantileModel

    nm = NumpyQuantileModel.load(model_path)
    meta: dict[str, Any] = {
        "label": "SIMULATION", "git_commit": _git_commit(), "config_hash": config_hash(cfg), "seed": seed,
        "feature_version": FEATURE_VERSION, "quantiles": list(QUANTILES_DEFAULT),
        "manifests": {s: {"hash": d["hash"], "n_routes": len(d["routes"]), "n_rows": int(len(d["y"])),
                          "routes": list(d["routes"])} for s, d in (("train", tr), ("val", va))},
        "train_rows_used": int(n_take), "val_selection_seeds": [int(s) for s in half],
        "val_calibration_seeds": [int(s) for s in np.unique(va_b["seed"])],
        "grid": results, "selected": best, "crossing_rate_val": float(np.mean(np.any(np.diff(
            model.predict_raw(va_b["X"]), axis=1) < 0, axis=1))),
        "cqr": {"alpha": CQR_ALPHA, "q_rows": cqr_q, "q_route_blocked": float(cqr_route),
                "note": "rows are autocorrelated within a route; the row-level guarantee is approximate"},
        "val_selection": evaluate(nm, va_a, cqr_q, cfg, seed),
        "val_calibration": evaluate(nm, va_b, cqr_q, cfg, seed),
        "test_evaluated": False,
    }
    if final:
        te = load_split("test", data_dir, cfg)
        check_disjoint({"train": tr["routes"], "val": va["routes"], "test": te["routes"]}, cfg)
        meta["test"] = evaluate(nm, te, cqr_q, cfg, seed)
        meta["manifests"]["test"] = {"hash": te["hash"], "n_routes": len(te["routes"]), "n_rows": int(len(te["y"]))}
        meta["test_evaluated"] = True
    meta["summary"] = _summary(meta)
    (out / "speed_q.meta.json").write_text(json.dumps(meta, indent=1, default=float), encoding="utf-8")
    return meta


def _span(seeds) -> str:
    s = sorted(int(x) for x in seeds)
    return f"{s[0]}–{s[-1]}" if s == list(range(s[0], s[-1] + 1)) else ", ".join(map(str, s))


def export_eval(meta: dict[str, Any], path: str | Path, cfg: AbraxasConfig | None = None) -> Path:
    """Write the committed, report-ready test evaluation (no timestamps, sorted keys)."""
    cfg = cfg or default_config()
    if not meta.get("test_evaluated"):
        raise ValueError("model has not been evaluated on test (run with --final)")
    a, b = cfg.eval.test_seeds
    keep = ("n_rows", "n_routes", "q50_mae", "q50_median_abs_err", "coverage_raw", "coverage_cqr",
            "mean_interval_width", "baseline_mae", "model_minus_B1", "model_minus_B2", "by_time_since_loss", "pinball")
    out = {"label": "SIMULATION", "selected": meta["selected"], "cqr_q": meta["cqr"]["q_rows"],
           "val_selection_seeds": _span(meta["val_selection_seeds"]),
           "val_calibration_seeds": _span(meta["val_calibration_seeds"]), "test_seeds": _span(range(a, b)),
           "feature_version": meta.get("feature_version"), "git_commit": meta.get("git_commit"),
           "test": {k: meta["test"][k] for k in keep if k in meta["test"]}}
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes((json.dumps(out, indent=1, sort_keys=True) + "\n").encode())
    return p


def _summary(meta: dict[str, Any]) -> dict[str, Any]:
    s = {"label": meta["label"], "selected": meta["selected"], "cqr_q": meta["cqr"]["q_rows"],
         "val_cal_coverage": meta["val_calibration"]["coverage_cqr"],
         "val_sel_coverage": meta["val_selection"]["coverage_cqr"]}
    if meta.get("test_evaluated"):
        t = meta["test"]
        s.update(test_coverage=t["coverage_cqr"], test_q50_mae=t["q50_mae"], test_B1_mae=t["baseline_mae"][
            "B1_last_gnss_speed"], test_B2_mae=t["baseline_mae"]["B2_eskf_speed"],
                 test_model_minus_B1=t["model_minus_B1"], test_model_minus_B2=t["model_minus_B2"])
    return s
