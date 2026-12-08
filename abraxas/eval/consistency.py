"""Monte-Carlo filter consistency: NEES, NIS and confidence-cone coverage (MATH.md §11)."""

from __future__ import annotations

import numpy as np
from scipy.stats import chi2

K1_2D = 1.0 - np.exp(-0.5)  # 39.35 %
K2_2D = 1.0 - np.exp(-2.0)  # 86.47 %
C95_2D = chi2.ppf(0.95, 2)


def nees_bounds(dof: int, n_runs: int, p: float = 0.95) -> tuple[float, float]:
    a = (1 - p) / 2
    return chi2.ppf(a, dof * n_runs) / n_runs, chi2.ppf(1 - a, dof * n_runs) / n_runs


def _nees(e: np.ndarray, P: np.ndarray) -> float:
    return float(e @ np.linalg.solve(P, e))


def epoch_table(results: list[dict], rel_grid: np.ndarray) -> dict[str, np.ndarray]:
    """Per run and per epoch (seconds relative to outage start), NEES (pos 3, nav 15) and 2-D Mahalanobis^2."""
    R, E = len(results), len(rel_grid)
    pos = np.full((R, E), np.nan)
    nav = np.full((R, E), np.nan)
    m2 = np.full((R, E), np.nan)
    for i, r in enumerate(results):
        o0 = r["outage"][0]
        tf = r["t_full"] - o0
        for j, g in enumerate(rel_grid):
            k = int(np.argmin(np.abs(tf - g)))
            if abs(tf[k] - g) > 0.51:  # nearest 1 Hz full-covariance epoch
                continue
            e, P = r["e_full"][k], r["P_full"][k]
            pos[i, j] = _nees(e[:3], P[:3, :3])
            nav[i, j] = _nees(e[:15], P[:15, :15])
            m2[i, j] = _nees(e[:2], P[:2, :2])
    return {"pos": pos, "nav": nav, "m2": m2}


def summarize(results: list[dict], aided_s: float = 60.0, outage_s: float | None = None) -> dict:
    """Aggregate consistency statistics; aided window = the ``aided_s`` before the outage."""
    out_len = outage_s or min(r["outage"][1] - r["outage"][0] for r in results)
    grid = np.arange(-aided_s, out_len + 1e-9, 1.0)
    tab = epoch_table(results, grid)
    n = len(results)
    aided = grid < 0
    dr = grid > 0
    res: dict = {"n_runs": n, "grid": grid}
    for name, dof in (("pos", 3), ("nav", 15)):
        avg = np.nanmean(tab[name], axis=0)
        lo, hi = nees_bounds(dof, n)
        res[f"{name}_bounds"] = (lo, hi)
        res[f"{name}_anees_aided"] = float(np.nanmean(avg[aided]) / dof)
        res[f"{name}_anees_dr"] = float(np.nanmean(avg[dr]) / dof)
        res[f"{name}_frac_in_bounds_aided"] = float(np.mean((avg[aided] >= lo) & (avg[aided] <= hi)))
        res[f"{name}_frac_in_bounds_dr"] = float(np.mean((avg[dr] >= lo) & (avg[dr] <= hi)))
        res[f"{name}_avg_curve"] = avg
    m2 = tab["m2"]
    for nm, sel in (("aided", aided), ("dr", dr), ("all", np.ones_like(aided))):
        v = m2[:, sel]
        v = v[np.isfinite(v)]
        res[f"cov_k1_{nm}"] = float(np.mean(v <= 1.0))
        res[f"cov_k2_{nm}"] = float(np.mean(v <= 4.0))
        res[f"cov_95_{nm}"] = float(np.mean(v <= C95_2D))
        res[f"cov_n_{nm}"] = int(v.size)
    nis = np.concatenate([r["upd"]["upd_nis"][(r["upd"]["upd_name"] == "gnss_pos")] for r in results])
    res["gnss_nis_mean"] = float(np.nanmean(nis))
    res["gnss_nis_n"] = int(np.isfinite(nis).sum())
    vel = np.concatenate([r["upd"]["upd_nis"][(r["upd"]["upd_name"] == "gnss_vel")] for r in results])
    res["gnss_vel_nis_mean"] = float(np.nanmean(vel)) if vel.size else np.nan
    for nm in ("zupt", "nhc"):
        v = np.concatenate([r["upd"]["upd_nis"][(r["upd"]["upd_name"] == nm)] for r in results])
        res[f"{nm}_nis_mean"] = float(np.nanmean(v)) if v.size else np.nan
    res["end_err_mean"] = float(np.mean([_end_err(r) for r in results]))
    return res


def _end_err(r) -> float:
    o0, o1 = r["outage"]
    m = (r["t"] >= o0) & (r["t"] <= o1)
    return float(r["err_h"][m][-1])


def binomial_ci(p: float, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson interval (the samples are serially correlated, so this understates the true width)."""
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def route_blocked_coverage(results: list[dict], thr_m2: float, aided_s: float = 60.0, seed: int = 0,
                           n_boot: int = 4000) -> tuple[float, float, float]:
    """DR cone coverage with a route-blocked bootstrap CI (routes resampled whole: epochs within a route are
    strongly correlated, so a per-epoch binomial interval is far too narrow)."""
    from abraxas.config import make_rng

    out_len = min(r["outage"][1] - r["outage"][0] for r in results)
    grid = np.arange(-aided_s, out_len + 1e-9, 1.0)
    m2 = epoch_table(results, grid)["m2"][:, grid > 0]
    fin = np.isfinite(m2)
    num = np.sum(fin & (np.nan_to_num(m2, nan=np.inf) <= thr_m2), axis=1).astype(float)
    den = fin.sum(axis=1).astype(float)
    idx = make_rng(seed).integers(0, len(num), size=(n_boot, len(num)))
    b = num[idx].sum(axis=1) / den[idx].sum(axis=1)
    return float(num.sum() / den.sum()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def format_summary(s: dict) -> str:
    lo, hi = s["pos_bounds"]
    lines = [
        f"runs={s['n_runs']}  pos NEES bounds per-dof [{lo / 3:.3f}, {hi / 3:.3f}]",
        f"pos ANEES/dof aided {s['pos_anees_aided']:.3f} (in-bounds {s['pos_frac_in_bounds_aided']:.2f})  "
        f"DR {s['pos_anees_dr']:.3f} (in-bounds {s['pos_frac_in_bounds_dr']:.2f})",
        f"nav15 ANEES/dof aided {s['nav_anees_aided']:.3f}  DR {s['nav_anees_dr']:.3f}",
        f"GNSS NIS mean {s['gnss_nis_mean']:.3f} (n={s['gnss_nis_n']}, expect 3)  vel {s['gnss_vel_nis_mean']:.3f} "
        f"(expect 2)  zupt {s['zupt_nis_mean']:.2f}  nhc {s['nhc_nis_mean']:.2f}",
        f"coverage aided k1 {s['cov_k1_aided']:.3f} k2 {s['cov_k2_aided']:.3f} 95% {s['cov_95_aided']:.3f} | "
        f"DR k1 {s['cov_k1_dr']:.3f} k2 {s['cov_k2_dr']:.3f} 95% {s['cov_95_dr']:.3f} "
        f"(expect {K1_2D:.4f} {K2_2D:.4f} 0.95)",
        f"mean end-of-outage horizontal error {s['end_err_mean']:.2f} m",
    ]
    return "\n".join(lines)
