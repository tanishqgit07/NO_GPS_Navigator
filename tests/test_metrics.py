"""Milestone 4.3: metric definitions (MET-01..11)."""

import numpy as np
import pytest

from abraxas.config import make_rng
from abraxas.eval import metrics as M


def test_met01_ate_known_error():
    p = np.zeros((50, 3))
    assert M.ate(M.error_3d(p + [3.0, 4.0, 0.0], p)) == 5.0


def test_met02_cep_percentiles():
    e = np.arange(1, 101, dtype=float)
    assert M.cep(e, 50) == pytest.approx(50.5) and M.cep(e, 95) == pytest.approx(95.05)


def test_met03_drift():
    assert M.drift_pct(12.0, 1000.0) == pytest.approx(1.2)


def test_met04_drift_zero_distance():
    assert np.isnan(M.drift_pct(3.0, 0.0)) and np.isnan(M.drift_pct(3.0, 0.4))


def test_met05_heading_wrap():
    assert M.heading_rmse_deg([179.0], [-179.0]) == pytest.approx(2.0)


def test_met06_ttr():
    t = np.arange(0, 30, 0.1)
    e = np.where(t < 7.0, 20.0 - 2.0 * t, 4.0)
    assert M.ttr_s(t, e, np.ones_like(t, bool), 0.0) == pytest.approx(7.0, abs=0.11)
    aided = t >= 10.0  # mode must also be AIDED
    assert M.ttr_s(t, e, aided, 0.0) == pytest.approx(10.0, abs=0.11)


def test_met07_ttr_never():
    t = np.arange(0, 30, 0.1)
    assert np.isnan(M.ttr_s(t, np.full_like(t, 20.0), np.ones_like(t, bool), 0.0))


def test_met08_cone_coverage_gaussian():
    rng = make_rng(8)
    P = np.array([[4.0, 1.5], [1.5, 2.0]])
    e = rng.multivariate_normal([0, 0], P, size=100000)
    c = M.cone_coverage(e, np.broadcast_to(P, (len(e), 2, 2)))
    assert abs(c["cov_k1"] - 0.3935) < 0.005 and abs(c["cov_k2"] - 0.8647) < 0.005 and abs(c["cov_95"] - 0.95) < 0.005


def test_met09_nis_stats():
    x = make_rng(9).chisquare(3, size=200000)
    s = M.nis_stats(x, 3)
    assert abs(s["nis_mean"] - 3) < 0.05 and abs(s["nis_in95"] - 0.95) < 0.005


def test_met10_bootstrap_determinism():
    v = make_rng(10).normal(size=300)
    a = M.bootstrap_ci(v, seed=4)
    assert a == M.bootstrap_ci(v, seed=4) and a[1] < a[0] < a[2]
    w = v + 1.0
    est, lo, hi = M.bootstrap_ci(w, seed=4, paired_with=v)
    assert est == pytest.approx(1.0) and lo == pytest.approx(1.0) and hi == pytest.approx(1.0)


def test_met11_shape_mismatch():
    with pytest.raises(ValueError):
        M.horizontal_error(np.zeros((5, 3)), np.zeros((4, 3)))
    with pytest.raises(ValueError):
        M.heading_rmse_deg([1.0, 2.0], [1.0])
    with pytest.raises(ValueError):
        M.bootstrap_ci([1.0, 2.0], paired_with=[1.0])
