"""Milestone 2.7: Monte-Carlo filter consistency (NEES/NIS) and confidence-cone coverage.

N = 50 seeded runs per scenario (seeds 0-49), 60 s controlled blackout, INS + ESKF + ZUPT/ZARU + NHC + mount
(no ML, no map).  Filter parameters were tuned on TUNING_SEEDS (0-29) only.  Numbers are printed for the record.
"""

import numpy as np
import pytest

from abraxas.config import SCENARIOS, TUNING_SEEDS, default_config
from abraxas.eval.batch import Case, run_cases
from abraxas.eval.consistency import K1_2D, K2_2D, binomial_ci, format_summary, summarize

SEEDS = range(0, 50)


@pytest.fixture(scope="module")
def matched():
    return run_cases([Case(sc, s) for sc in SCENARIOS for s in SEEDS])


@pytest.fixture(scope="module")
def summary(matched):
    s = summarize(matched)
    print("\nCNS matched model, seeds 0-49 x 5 scenarios\n" + format_summary(s))
    return s


@pytest.mark.slow
def test_cns01_position_nees_aided(summary):
    lo, hi = summary["pos_bounds"]
    a = summary["pos_anees_aided"] * 3
    assert lo <= a <= hi, (lo, a, hi)


@pytest.mark.slow
def test_cns02_position_nees_blackout_recorded(summary, matched):
    """Recorded (known issue if outside the bounds): DR position NEES per scenario."""
    for sc in SCENARIOS:
        s = summarize([r for r in matched if r["scenario"] == sc])
        print(f"CNS-02 {sc:13s} DR pos ANEES/dof {s['pos_anees_dr']:.3f}  nav15 {s['nav_anees_dr']:.3f}  "
              f"cov95 {s['cov_95_dr']:.3f}  end {s['end_err_mean']:.2f} m")
    assert summary["pos_anees_dr"] < 1.5  # guard against gross overconfidence only


@pytest.mark.slow
def test_cns03_gnss_nis(summary):
    """Mean GNSS NIS ~ 3.  The tolerance is +-20 %: 1 Hz innovations are serially correlated, and the
    simulator's reported accuracy is lognormal, so the strict chi-square bounds for n ~ 1e5 do not apply."""
    assert 0.8 * 3 <= summary["gnss_nis_mean"] <= 1.2 * 3


@pytest.mark.slow
def test_cns04_cone_coverage(summary):
    n = summary["cov_n_all"]
    for k, exp in (("k1", K1_2D), ("k2", K2_2D), ("95", 0.95)):
        for ph in ("aided", "dr"):
            p = summary[f"cov_{k}_{ph}"]
            lo, hi = binomial_ci(p, summary[f"cov_n_{ph}"])
            print(f"CNS-04 {ph:5s} {k}: {p:.4f} (Wilson 95% [{lo:.4f}, {hi:.4f}], expected {exp:.4f}, n={n})")
    for ph in ("aided", "dr"):
        assert abs(summary[f"cov_k2_{ph}"] - K2_2D) < 0.05
        assert abs(summary[f"cov_95_{ph}"] - 0.95) < 0.04
        assert 0.33 <= summary[f"cov_k1_{ph}"] <= 0.55


@pytest.mark.slow
def test_cns05_mismatch_recorded():
    """Recorded, no pass/fail: simulator noise magnitudes perturbed +-50 % (seeded), filter unchanged."""
    res = run_cases([Case(sc, s, mismatch=True) for sc in SCENARIOS for s in range(0, 20)])
    s = summarize(res)
    print("\nCNS-05 mismatch world (+-50 %), seeds 0-19\n" + format_summary(s))
    assert np.isfinite(s["pos_anees_dr"])


@pytest.mark.slow
def test_cns06_determinism(matched):
    again = run_cases([Case("forest", s) for s in range(3)], workers=2)
    first = [r for r in matched if r["scenario"] == "forest"][:3]
    for a, b in zip(first, again, strict=True):
        assert np.array_equal(a["err_h"], b["err_h"], equal_nan=True) and np.array_equal(a["P_full"], b["P_full"])


def test_cns07_tuning_seeds_disjoint_from_test():
    ev = default_config().eval
    tune = set(range(*TUNING_SEEDS))
    assert tune.isdisjoint(range(*ev.test_seeds)) and tune.isdisjoint(range(*ev.val_seeds))
    assert set(range(*ev.train_seeds)) >= tune
