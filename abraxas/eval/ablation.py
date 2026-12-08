"""Five-rung ablation ladder over the test split (MATH.md §11). SIMULATION results only.

A job is ``(world, scenario, outage_s, seed)``. It simulates the stream once and runs every requested rung on that
same stream (fairness), giving one metrics row per rung. Rows are sorted before writing, so the CSV does not
depend on the worker count. Claims rule: a rung "improves" a metric only if the paired bootstrap CI of the
difference to the previous rung excludes 0.
"""

from __future__ import annotations

import csv
import io
import json
import math
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from abraxas.config import SCENARIOS, AbraxasConfig, config_hash, default_config, from_dict
from abraxas.eval import metrics as M

RUNGS = (0, 1, 2, 3, 4)
RUNG_NAMES = {0: "R0 INS only", 1: "R1 ESKF", 2: "R2 +ZUPT/NHC/mount", 3: "R3 +ML speed", 4: "R4 +map"}
WORLDS = ("matched", "mismatch")
OUTAGES_S = (30.0, 60.0, 120.0)
ID_COLS = ["world", "rung", "scenario", "outage_s", "seed", "route_id"]
METRIC_COLS = ["e_end_m", "drift_pct", "cep50_outage_m", "cep95_outage_m", "rmse2d_outage_m", "ate_route_m",
               "course_rmse_outage_deg", "ttr_s", "nis_gnss_mean", "nis_gnss_in95", "cov_k1_outage",
               "cov_k2_outage", "cov_95_outage", "dist_outage_m"]
COUNT_COLS = ["n_ml_accept", "n_ml_downweight", "n_ml_reject", "n_map_update", "n_map_ambiguous",
              "n_map_offroad", "n_zupt", "n_nhc"]
META_COLS = ["stream_hash", "config_hash", "git_commit", "label"]
COLUMNS = ID_COLS + METRIC_COLS + COUNT_COLS + META_COLS
SUMMARY_METRICS = ("e_end_m", "drift_pct", "cep50_outage_m", "cep95_outage_m", "ate_route_m",
                   "course_rmse_outage_deg", "ttr_s", "cov_95_outage")


class AblationError(RuntimeError):
    pass


# ---------------------------------------------------------------------------------------------- one job
def _rung_metrics(ds, outs, eng, rung: int) -> dict[str, Any]:
    o0, o1 = ds.meta["outage"]
    t = np.array([o.t for o in outs])
    k = np.clip(np.round(t * 100.0).astype(int), 0, len(ds["t_imu"]) - 1)
    p = np.array([o.p_enu for o in outs])
    v = np.array([o.v_enu for o in outs])
    P = np.array([o.P_pos for o in outs])
    mode = np.array([o.mode for o in outs])
    tp = ds["truth_p"][k]
    e_h = M.horizontal_error(p, tp)
    started = mode != "INIT"
    win = (t >= o0) & (t <= o1)
    tv = ds["truth_v"][k]
    moving = win & (np.hypot(tv[:, 0], tv[:, 1]) > 2.0) & started
    c_est = np.degrees(np.arctan2(v[moving, 0], v[moving, 1]))
    c_true = np.degrees(np.arctan2(tv[moving, 0], tv[moving, 1]))
    later_fixes = ds["t_gnss"][ds["t_gnss"] > o1]
    t_first = float(later_fixes[0]) if later_fixes.size else np.inf
    upd = eng.nav.log.arrays()
    g = upd["upd_name"] == "gnss_pos"
    nis = M.nis_stats(upd["upd_nis"][g], 3)
    cov = M.cone_coverage(p[win] - tp[win], P[win]) if win.any() else {"cov_k1": np.nan, "cov_k2": np.nan,
                                                                        "cov_95": np.nan}
    dist = M.path_length(ds["truth_p"][int(o0 * 100):int(o1 * 100) + 1])
    e_end = float(e_h[win][-1]) if win.any() else np.nan
    row = {
        "e_end_m": e_end, "drift_pct": M.drift_pct(e_end, dist), "cep50_outage_m": M.cep(e_h[win], 50),
        "cep95_outage_m": M.cep(e_h[win], 95), "rmse2d_outage_m": M.rmse_2d(e_h[win]),
        "ate_route_m": M.ate(M.error_3d(p[started], tp[started])),
        "course_rmse_outage_deg": M.heading_rmse_deg(c_est, c_true) if moving.any() else np.nan,
        "ttr_s": M.ttr_s(t, e_h, mode == "GNSS-AIDED", t_first), "nis_gnss_mean": nis["nis_mean"],
        "nis_gnss_in95": nis["nis_in95"], "cov_k1_outage": cov["cov_k1"], "cov_k2_outage": cov["cov_k2"],
        "cov_95_outage": cov["cov_95"], "dist_outage_m": dist,
    }
    names = upd["upd_name"]
    row["n_zupt"] = int(np.sum(names == "zupt"))
    row["n_nhc"] = int(np.sum(names == "nhc"))
    ml = eng.ml.log.arrays() if eng.ml is not None else {"ml_decision": np.zeros(0)}
    for d in ("accept", "downweight", "reject"):
        row[f"n_ml_{d}"] = int(np.sum(ml["ml_decision"] == d))
    mm = eng.mm.log.arrays() if eng.mm is not None else {"mm_status": np.zeros(0)}
    row["n_map_update"] = int(np.sum(mm["mm_status"] == "update"))
    row["n_map_ambiguous"] = int(np.sum(mm["mm_status"] == "ambiguous"))
    row["n_map_offroad"] = int(np.sum(mm["mm_status"] == "off_road"))
    return row


def run_job(args) -> list[dict[str, Any]]:
    world, scenario, outage_s, seed, rungs, model, cfg_dict, git = args
    from abraxas.fusion import FusionFlags, run_fusion_dataset
    from abraxas.ml.gate import MlAider
    from abraxas.sim.dataset import simulate

    cfg = from_dict(cfg_dict)
    ds, _ = simulate(scenario, seed, cfg, outage="controlled", outage_len=outage_s, mismatch=(world == "mismatch"))
    stream_hash = ds.content_hash()[:16]
    network = ds.network
    rows = []
    for r in rungs:
        flags = FusionFlags.rung(r)
        mdl = None
        if flags.use_ml:
            mdl = MlAider.from_path(model, cfg.ml, cfg.fusion.t_aid_s)
            if not mdl.enabled:
                raise AblationError(f"rung {r} needs the speed model: {mdl.log.events}")
        eng, outs = run_fusion_dataset(ds, cfg, flags, model=mdl, network=network if flags.use_map else None)
        row = {"world": world, "rung": r, "scenario": scenario, "outage_s": outage_s, "seed": seed,
               "route_id": ds.meta["route_id"]}
        row.update(_rung_metrics(ds, outs, eng, r))
        row.update(stream_hash=stream_hash, config_hash=config_hash(cfg), git_commit=git, label="SIMULATION")
        rows.append(row)
    return rows


# ---------------------------------------------------------------------------------------------- grid
def model_guard(model: str | Path, test_routes: list[str], data_dir: str | Path = "data/ml",
                cfg: AbraxasConfig | None = None) -> None:
    """Refuse a model whose training or validation routes overlap the evaluation routes (ABL-04)."""
    from abraxas.ml.train import LeakageError, check_disjoint, routes_of

    meta_path = Path(model).with_suffix(".meta.json")
    if not meta_path.exists():
        raise AblationError(f"{meta_path} missing: train the model with `abraxas train`")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    used: dict[str, list[str]] = {}
    for split in ("train", "val"):
        m = meta.get("manifests", {}).get(split, {})
        routes = m.get("routes")
        if routes is None:  # older meta: take the route list from the matching dataset manifest
            man = Path(data_dir) / f"{split}.manifest.json"
            if man.exists():
                dm = json.loads(man.read_text(encoding="utf-8"))
                routes = dm["routes"] if dm.get("hash") == m.get("hash") else None
        used[split] = list(routes) if routes is not None else routes_of(split, cfg)
    overlap = (set(used["train"]) | set(used["val"])) & set(test_routes)
    if overlap:
        raise LeakageError(f"model was trained/selected on evaluation routes: {sorted(overlap)[:5]}")
    check_disjoint({"train": used["train"], "val": used["val"]}, cfg)


def run_ablation(out_dir: str | Path = "experiments", model: str | Path = "models/speed_q.npz",
                 rungs=RUNGS, worlds=WORLDS, scenarios=SCENARIOS, outages=OUTAGES_S, seeds=None,
                 workers: int | None = None, cfg: AbraxasConfig | None = None, quick: bool = False,
                 git_commit: str | None = None) -> tuple[Path, Path]:
    from abraxas.ml.train import _git_commit, route_id

    cfg = cfg or default_config()
    if quick:
        worlds, scenarios, outages, seeds = ("matched",), ("tunnel",), (60.0,), (40, 41)
    seeds = tuple(seeds) if seeds is not None else tuple(range(*cfg.eval.test_seeds))
    test_routes = [route_id(sc, s) for sc in scenarios for s in seeds]
    if any(r >= 3 for r in rungs):
        if not Path(model).exists():
            raise AblationError(f"rungs 3-4 need {model}: run `abraxas train`, or pass --rungs 0,1,2")
        model_guard(model, test_routes, cfg=cfg)
    git = git_commit if git_commit is not None else _git_commit()
    jobs = [(w, sc, float(o), int(s), tuple(rungs), str(model), cfg.to_dict(), git)
            for w in worlds for sc in scenarios for o in outages for s in seeds]
    workers = workers or int(os.environ.get("ABRAXAS_WORKERS", "0")) or max(1, (os.cpu_count() or 2) - 1)
    if workers == 1 or len(jobs) == 1:
        parts = [run_job(j) for j in jobs]
    else:
        with ProcessPoolExecutor(max_workers=min(workers, len(jobs))) as ex:
            parts = list(ex.map(run_job, jobs))
    rows = [r for p in parts for r in p]
    rows.sort(key=lambda r: (WORLDS.index(r["world"]), r["rung"], SCENARIOS.index(r["scenario"]), r["outage_s"],
                             r["seed"]))
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    p_rows = out / ("ablation_quick.csv" if quick else "ablation.csv")
    p_rows.write_text(to_csv(rows, COLUMNS), encoding="utf-8", newline="")
    p_sum = out / ("ablation_quick_summary.csv" if quick else "ablation_summary.csv")
    p_sum.write_text(to_csv(summarize(rows), SUMMARY_COLUMNS), encoding="utf-8", newline="")
    return p_rows, p_sum


# ---------------------------------------------------------------------------------------------- csv
def _fmt(v) -> str:
    if isinstance(v, float | np.floating):
        return "nan" if not math.isfinite(v) else f"{float(v):.6g}"
    return str(v)


def to_csv(rows: list[dict], columns: list[str]) -> str:
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(columns)
    for r in rows:
        w.writerow([_fmt(r.get(c, "")) for c in columns])
    return buf.getvalue()


def read_csv(path: str | Path) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        for k, v in r.items():
            if v == "" and (k in ("rung", "seed") or k.startswith("n_") or k in METRIC_COLS):
                r[k] = 0 if k.startswith("n_") else float("nan")
            elif k in ("rung", "seed") or k.startswith("n_"):
                r[k] = int(v)
            elif k in METRIC_COLS or k in ("outage_s",) or k in SUMMARY_NUMERIC:
                r[k] = float(v)
    return rows


# ---------------------------------------------------------------------------------------------- summary
SUMMARY_COLUMNS = ["world", "rung", "scenario", "outage_s", "metric", "n", "median", "mean", "ci_lo", "ci_hi",
                   "diff_prev_mean", "diff_prev_lo", "diff_prev_hi", "verdict_vs_prev"]
SUMMARY_NUMERIC = {"n", "median", "mean", "ci_lo", "ci_hi", "diff_prev_mean", "diff_prev_lo", "diff_prev_hi"}
LOWER_IS_BETTER = {"e_end_m", "drift_pct", "cep50_outage_m", "cep95_outage_m", "ate_route_m",
                   "course_rmse_outage_deg", "ttr_s"}


def verdict(lo: float, hi: float, metric: str) -> str:
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return "n/a"
    if lo <= 0.0 <= hi:
        return "no significant difference measured"
    better = hi < 0 if metric in LOWER_IS_BETTER else lo > 0
    if metric == "cov_95_outage":
        return "coverage higher" if lo > 0 else "coverage lower"
    return "improves" if better else "worsens"


def summarize(rows: list[dict[str, Any]], seed: int = 0, n_boot: int = 2000) -> list[dict[str, Any]]:
    """Per world x rung x scenario x outage and metric: median, mean [95 % CI], paired difference to rung-1."""
    key = {}
    for r in rows:
        key[(r["world"], r["rung"], r["scenario"], r["outage_s"], r["seed"])] = r
    groups = sorted({(r["world"], r["rung"], r["scenario"], r["outage_s"]) for r in rows},
                    key=lambda g: (WORLDS.index(g[0]), g[1], SCENARIOS.index(g[2]), g[3]))
    out = []
    for g in groups:
        w, rung, sc, o = g
        seeds = sorted(s for (w2, r2, sc2, o2, s) in key if (w2, r2, sc2, o2) == g)
        for m in SUMMARY_METRICS:
            v = np.array([key[(w, rung, sc, o, s)][m] for s in seeds], dtype=float)
            fin = v[np.isfinite(v)]
            est, lo, hi = M.bootstrap_ci(fin, seed=seed, n=n_boot) if fin.size else (np.nan,) * 3
            row = {"world": w, "rung": rung, "scenario": sc, "outage_s": o, "metric": m, "n": int(fin.size),
                   "median": float(np.median(fin)) if fin.size else np.nan, "mean": est, "ci_lo": lo, "ci_hi": hi,
                   "diff_prev_mean": np.nan, "diff_prev_lo": np.nan, "diff_prev_hi": np.nan, "verdict_vs_prev": ""}
            prev = [(w, rung - 1, sc, o, s) for s in seeds]
            if rung > 0 and all(p in key for p in prev):
                u = np.array([key[p][m] for p in prev], dtype=float)
                ok = np.isfinite(v) & np.isfinite(u)
                if ok.sum() >= 2:
                    d, dl, dh = M.bootstrap_ci(v[ok], seed=seed, n=n_boot, paired_with=u[ok])
                    row.update(diff_prev_mean=d, diff_prev_lo=dl, diff_prev_hi=dh, verdict_vs_prev=verdict(dl, dh, m))
            out.append(row)
    return out
