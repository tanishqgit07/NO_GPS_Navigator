"""Evaluation metrics (MATH.md §11). Every reported number is computed here.

Estimate and truth share the same local ENU frame (the simulator's tangent plane), so errors are plain
differences: no trajectory alignment is applied, and none would be honest for a navigation claim.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import chi2

from abraxas.config import make_rng

K1, K2 = 1.0, 2.0
C95_2D = float(chi2.ppf(0.95, 2))


def _pair(a, b) -> tuple[np.ndarray, np.ndarray]:
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if a.shape != b.shape:
        raise ValueError(f"estimate and truth shapes differ: {a.shape} vs {b.shape}")
    return a, b


def horizontal_error(p_est, p_true) -> np.ndarray:
    a, b = _pair(p_est, p_true)
    return np.linalg.norm(a[..., :2] - b[..., :2], axis=-1)


def error_3d(p_est, p_true) -> np.ndarray:
    a, b = _pair(p_est, p_true)
    return np.linalg.norm(a - b, axis=-1)


def rms(x) -> float:
    x = np.asarray(x, dtype=float)
    return float(np.sqrt(np.mean(x * x))) if x.size else np.nan


def ate(e3d) -> float:
    """Absolute trajectory error: RMS of the 3-D error over the evaluation window."""
    return rms(e3d)


def rmse_2d(e_h) -> float:
    return rms(e_h)


def rmse_3d(e3d) -> float:
    return rms(e3d)


def cep(e_h, q: float) -> float:
    """Circular error probable at percentile q (linear interpolation)."""
    e = np.asarray(e_h, dtype=float)
    return float(np.percentile(e, q, method="linear")) if e.size else np.nan


def drift_pct(e_h_end: float, distance_m: float, min_distance_m: float = 1.0) -> float:
    """End-of-outage horizontal error per distance travelled in the outage [%]; NaN for a (nearly) stopped car."""
    if not np.isfinite(distance_m) or distance_m < min_distance_m:
        return np.nan
    return float(e_h_end / distance_m * 100.0)


def path_length(p_true) -> float:
    p = np.asarray(p_true, dtype=float)
    return float(np.sum(np.linalg.norm(np.diff(p[:, :2], axis=0), axis=1))) if len(p) > 1 else 0.0


def wrap_deg(d):
    return (np.asarray(d, dtype=float) + 180.0) % 360.0 - 180.0


def heading_rmse_deg(h_est_deg, h_true_deg) -> float:
    a, b = _pair(h_est_deg, h_true_deg)
    return rms(wrap_deg(a - b))


def ttr_s(t, e_h, aided, t_first_fix: float, threshold_m: float = 5.0, hold_s: float = 5.0) -> float:
    """Time to recover: from the first fix after the outage until e_h <= threshold and AIDED both hold for
    ``hold_s``. NaN if never reached."""
    t, e = _pair(t, e_h)
    ok = (e <= threshold_m) & np.asarray(aided, dtype=bool)
    if ok.shape != t.shape:
        raise ValueError("mode and time shapes differ")
    start = None
    for ti, oi in zip(t, ok, strict=True):
        if ti < t_first_fix:
            continue
        if oi:
            if start is None:
                start = ti
            if ti - start >= hold_s - 1e-9:
                return float(start - t_first_fix)
        else:
            start = None
    return np.nan


def nis_stats(nis, dof: int) -> dict[str, float]:
    x = np.asarray(nis, dtype=float)
    x = x[np.isfinite(x)]
    lo, hi = chi2.ppf(0.025, dof), chi2.ppf(0.975, dof)
    if not x.size:
        return {"nis_mean": np.nan, "nis_in95": np.nan, "n": 0}
    return {"nis_mean": float(x.mean()), "nis_in95": float(np.mean((x >= lo) & (x <= hi))), "n": int(x.size)}


def cone_coverage(e_en, P_en) -> dict[str, float]:
    """Fraction of epochs with e^T P^-1 e <= 1, <= 4 and <= chi2_2(0.95) (2-D horizontal)."""
    e = np.asarray(e_en, dtype=float)[..., :2]
    P = np.asarray(P_en, dtype=float)[..., :2, :2]
    if e.shape[:-1] != P.shape[:-2]:
        raise ValueError("error and covariance counts differ")
    m2 = np.einsum("...i,...i->...", e, np.linalg.solve(P, e[..., None])[..., 0])
    return {"cov_k1": float(np.mean(m2 <= K1 ** 2)), "cov_k2": float(np.mean(m2 <= K2 ** 2)),
            "cov_95": float(np.mean(m2 <= C95_2D)), "n": int(m2.size)}


def bootstrap_ci(values, seed: int = 0, n: int = 2000, paired_with=None, stat=np.mean,
                 level: float = 0.95) -> tuple[float, float, float]:
    """Seeded percentile bootstrap of ``stat``; with ``paired_with`` the statistic of the paired differences."""
    v = np.asarray(values, dtype=float)
    if paired_with is not None:
        w = np.asarray(paired_with, dtype=float)
        if w.shape != v.shape:
            raise ValueError("paired samples must have the same shape")
        v = v - w
    v = v[np.isfinite(v)]
    if v.size == 0:
        return np.nan, np.nan, np.nan
    rng = make_rng(seed)
    idx = rng.integers(0, v.size, size=(n, v.size))
    boots = np.apply_along_axis(stat, 1, v[idx]) if stat is not np.mean else v[idx].mean(axis=1)
    a = (1 - level) / 2
    return float(stat(v)), float(np.percentile(boots, 100 * a)), float(np.percentile(boots, 100 * (1 - a)))
