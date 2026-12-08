"""Milestone 3.5: uncertainty/chi-square gate and ESKF speed pseudo-measurement (GT-01..07, 09, 10)."""

import copy

import numpy as np
import pytest

from abraxas.config import MlConfig, default_config, make_rng
from abraxas.frames import C_D2B_NOMINAL, dcm_from_hpr, dcm_to_quat
from abraxas.ml.gate import MlAider, MlGate, interval_sigma
from abraxas.ml.model import QuantileSpeedModel
from abraxas.ml.train import build_split
from abraxas.nav._so3 import qexp
from abraxas.nav.constraints import body_velocity_jacobian
from abraxas.nav.eskf import Eskf
from abraxas.nav.ins import NominalState
from abraxas.nav.navigator import NavOptions, run_dataset
from abraxas.sim.dataset import simulate

MC = MlConfig()


@pytest.fixture(scope="module")
def model_path(tmp_path_factory):
    d = build_split("train", routes=["tunnel-00008", "forest-00009"], workers=2)
    m = QuantileSpeedModel(n_estimators=30, learning_rate=0.1, seed=1).fit(d["X"], d["y"])
    return m.export_numpy(tmp_path_factory.mktemp("gm") / "speed_q.npz", cqr_q=0.2)


def test_gt01_wide_interval_rejected():
    assert MlGate(MC).decide(np.array([0.0, 5.0, MC.spread_reject_mps + 0.1]), 0.5) == ("reject", "spread")


def test_gt02_inconsistent_rejected():
    assert MlGate(MC).decide(np.array([9.0, 10.0, 11.0]), 20.0) == ("reject", "nis")


def test_gt03_borderline_downweighted():
    assert MlGate(MC).decide(np.array([9.0, 10.0, 11.0]), 5.0) == ("downweight", "nis")
    assert MlGate(MC).decide(np.array([5.0, 10.0, 5.0 + MC.spread_downweight_mps + 0.1]), 0.5) == \
        ("downweight", "spread")
    assert MlGate(MC).decide(np.array([9.0, 10.0, 11.0]), 0.5, mount_ok=False) == ("downweight", "mount")


def test_gt04_good_prediction_accepted():
    g = MlGate(MC)
    assert g.decide(np.array([9.0, 10.0, 11.0]), 0.5) == ("accept", "ok")
    assert g.decide(np.array([9.0, np.nan, 11.0]), 0.5) == ("reject", "nan")
    assert g.decide(np.array([9.0, 10.0, 11.0]), 0.5, feature_version="0") == ("reject", "version")
    assert interval_sigma(np.array([9.0, 10.0, 11.0])) == pytest.approx(2.0 / (2 * 1.2815515655446004))


def test_gt05_jacobian_finite_difference():
    cfg = default_config().eskf
    rng = make_rng(5)
    for _ in range(5):
        C_bn = dcm_from_hpr(*rng.uniform(-0.3, 0.3, 3))
        C_db = dcm_from_hpr(*rng.uniform(-0.2, 0.2, 3)) @ C_D2B_NOMINAL
        x = NominalState(rng.normal(size=3), C_bn @ np.array([12.0, 0.3, -0.1]), dcm_to_quat(C_bn @ C_db))
        e = Eskf(cfg, x, Eskf.default_P0(cfg))
        e.set_mount(C_db, 0.02)
        _, H = body_velocity_jacobian(e, C_db)
        J = np.zeros_like(H)
        for i in range(e.n):
            vals = []
            for sgn in (1, -1):
                f = copy.deepcopy(e)
                d = np.zeros(e.n)
                d[i] = sgn * 1e-6
                f.inject(d)
                vals.append(body_velocity_jacobian(f, C_db)[0])
            J[:, i] = (vals[0] - vals[1]) / 2e-6
        assert np.abs(J - H).max() < 1e-7, np.abs(J - H).max()
    assert qexp is not None


def _run(ds, path, cfg=None):
    cfg = cfg or default_config()
    aider = MlAider.from_path(path, cfg.ml, cfg.fusion.t_aid_s)
    nav = run_dataset(ds, cfg, NavOptions(features=True), hooks=[aider])
    return nav, aider


def test_gt06_only_in_denied_mode(model_path):
    ds, _ = simulate("urban_canyon", 12, outage="none")
    nav, aider = _run(ds, model_path)
    assert len(aider.log.rows) == 0
    assert not any(u[1] == "ml_speed" for u in nav.log.updates)


def test_gt07_rate_limit(model_path):
    ds, _ = simulate("tunnel", 13, outage="controlled", outage_len=60)
    nav, aider = _run(ds, model_path)
    t = np.array([r[0] for r in aider.log.rows])
    tg = ds["t_gnss"][np.isfinite(ds["lat"])]
    gaps = np.diff(tg)
    t_dr = gaps.max()  # longest span without a fix (blackout + reacquisition delay)
    print(f"GT-07: {len(t)} ML predictions over a {t_dr:.1f} s span without fixes; "
          f"min spacing {np.diff(t).min():.2f} s")
    assert 0 < len(t) <= int(t_dr) + 1
    assert np.diff(t).min() >= 1.0 - 1e-6


def test_gt09_every_prediction_logged(model_path, monkeypatch):
    ds, _ = simulate("parking", 14, outage="controlled", outage_len=60)
    cfg = default_config()
    aider = MlAider.from_path(model_path, cfg.ml, cfg.fusion.t_aid_s)
    calls = []
    orig = aider.model.interval

    def counted(X, *a, **k):
        calls.append(1)
        return orig(X, *a, **k)

    monkeypatch.setattr(aider.model, "interval", counted)
    nav = run_dataset(ds, cfg, NavOptions(features=True), hooks=[aider])
    rows = aider.log.rows
    assert len(calls) == len(rows) > 0
    assert {r[6] for r in rows} <= {"accept", "downweight", "reject"}
    n_upd = sum(u[1] == "ml_speed" for u in nav.log.updates)
    assert n_upd == sum(r[6] != "reject" for r in rows)


def test_gt10_corrupted_model_disables_ml(model_path, tmp_path):
    bad = tmp_path / "broken.npz"
    bad.write_bytes(model_path.read_bytes()[:300])
    ds, _ = simulate("tunnel", 15, outage="controlled", outage_len=30)
    nav, aider = _run(ds, bad)
    assert not aider.enabled and aider.log.events and "ml_disabled" in aider.log.events[0][1]
    ref = run_dataset(ds, default_config(), NavOptions(features=True))
    assert np.array_equal(nav.log.arrays()["p"], ref.log.arrays()["p"], equal_nan=True)
