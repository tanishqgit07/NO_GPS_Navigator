"""Milestone 4.2: event-driven fusion engine and navigation mode machine (FU-01..10)."""

import dataclasses

import numpy as np
import pytest

from abraxas.config import default_config
from abraxas.frames import C_D2B_NOMINAL
from abraxas.fusion import FusionEngine, FusionFlags, FusionOutput, run_fusion_dataset
from abraxas.nav.navigator import GnssFix, Navigator, fixes_from_dataset
from abraxas.sim.dataset import simulate


@pytest.fixture(scope="module")
def tunnel60():
    ds, _ = simulate("tunnel", 21, outage="controlled", outage_len=60)
    return ds


@pytest.fixture(scope="module")
def outs60(tunnel60):
    return run_fusion_dataset(tunnel60, flags=FusionFlags.rung(2))[1]


def test_fu01_mode_transitions(tunnel60, outs60):
    o0, _ = tunnel60.meta["outage"]
    t = np.array([o.t for o in outs60])
    m = np.array([o.mode for o in outs60])
    after = t > o0
    first_denied = t[after & (m == "GNSS-DENIED")][0]
    last_fix = tunnel60["t_gnss"][tunnel60["t_gnss"] < o0][-1]
    assert last_fix + 2.0 < first_denied <= last_fix + 2.11  # T_aid after the last accepted fix, 10 Hz output
    i = np.flatnonzero(after & (m == "RECOVERING"))[0]
    fix_back = tunnel60["t_gnss"][tunnel60["t_gnss"] > o0 + 30][0]
    assert t[i] - fix_back < 0.11
    j = i + np.flatnonzero(m[i:] == "GNSS-AIDED")[0]
    assert 3.9 <= t[j] - t[i] <= 15.0  # five good fixes at 1 Hz
    assert set(m[i:j]) == {"RECOVERING"}


def test_fu02_covariance_always_present(outs60):
    for o in outs60:
        assert o.P_pos.shape == (3, 3) and np.linalg.eigvalsh(o.P_pos).min() >= -1e-9
        assert o.ellipse_95[0] >= o.ellipse_2s[0] >= o.ellipse_1s[0] > 0


def test_fu03_missing_covariance_rejected(outs60):
    o = outs60[-1]
    with pytest.raises(ValueError):
        dataclasses.replace(o, P_pos=None)
    with pytest.raises(ValueError):
        dataclasses.replace(o, P_pos=-np.eye(3))


def test_fu04_batch_equals_streaming(tunnel60, outs60):
    _, one = run_fusion_dataset(tunnel60, flags=FusionFlags.rung(2), chunk=1)
    _, odd = run_fusion_dataset(tunnel60, flags=FusionFlags.rung(2), chunk=333)
    for other in (one, odd):
        assert len(other) == len(outs60)
        for a, b in zip(outs60, other, strict=True):
            assert a.t == b.t and a.mode == b.mode
            assert np.array_equal(a.p_enu, b.p_enu) and np.array_equal(a.P_pos, b.P_pos)


def test_fu05_fix_time_alignment(tunnel60):
    """A fix 7 ms before the filter sample is moved along the velocity: smaller innovation than unaligned."""
    nav = Navigator(default_config(), fs=100.0, C_db_true=tunnel60["C_db"])
    nav.run(tunnel60["t_imu"][:20000], tunnel60["f_d"][:20000], tunnel60["w_d"][:20000],
            [f for f in fixes_from_dataset(tunnel60) if f.t < 199.0])
    e = nav.eskf
    k = 19990
    t_k = tunnel60["t_imu"][k]
    dt = 0.007
    p_true_fix = tunnel60["truth_p"][k] - tunnel60["truth_v"][k] * dt
    aligned = p_true_fix + e.x.v * dt - tunnel60["truth_p"][k]
    unaligned = p_true_fix - tunnel60["truth_p"][k]
    assert np.linalg.norm(aligned) < 0.1 * np.linalg.norm(unaligned)
    assert np.linalg.norm(tunnel60["truth_v"][k]) > 5 and t_k > 0


def test_fu06_late_gnss_policy(tunnel60):
    cfg = default_config()
    eng = FusionEngine(cfg, FusionFlags.rung(2), ltp=tunnel60.ltp, C_db_true=tunnel60["C_db"])
    t, f, w = tunnel60["t_imu"], tunnel60["f_d"], tunnel60["w_d"]
    fixes = [fx for fx in fixes_from_dataset(tunnel60) if fx.t < 99.0]
    for fx in fixes[:-2]:
        eng.push_gnss(fx)
    eng.push_imu(t[:10000], f[:10000], w[:10000])  # IMU now at ~100 s
    late_ok = dataclasses.replace(fixes[-1], t=float(t[9999] - 0.1))
    late_bad = dataclasses.replace(fixes[-1], t=float(t[9999] - 1.0))
    eng.push_gnss(late_ok)
    eng.push_gnss(late_bad)
    eng.push_imu(t[10000:10200], f[10000:10200], w[10000:10200])
    log = eng.nav.late_log
    assert [a for _, _, a in log] == ["applied", "dropped"]
    # applied at the next processed boundary (sample 10000), extrapolated by v * 0.11 s with R inflated
    assert any(u[1] == "gnss_pos" and abs(u[0] - t[10000]) < 1e-9 for u in eng.nav.log.updates)
    assert log[0][1] == pytest.approx(0.1, abs=0.011) and log[1][1] == pytest.approx(1.0, abs=0.011)


def test_fu07_recovery_is_smooth():
    ds, _ = simulate("urban_canyon", 22, outage="controlled", outage_len=120)
    o1 = ds.meta["outage"][1]
    jumps = {}
    for rec in (True, False):
        cfg = default_config().replace(fusion__recovery=rec)
        _, outs = run_fusion_dataset(ds, cfg, FusionFlags.rung(2))
        t = np.array([o.t for o in outs])
        p = np.array([o.p_enu for o in outs])
        m = (t > o1) & (t < o1 + 15.0)
        jumps[rec] = float(np.max(np.linalg.norm(np.diff(p[m, :2], axis=0), axis=1)))
    print(f"FU-07 max 0.1 s position step after a 120 s blackout: recovery {jumps[True]:.2f} m, "
          f"without {jumps[False]:.2f} m")
    assert jumps[True] <= jumps[False]


def test_fu08_flags_disable_modules(tunnel60, tmp_path):
    from abraxas.ml.model import QuantileSpeedModel
    from abraxas.ml.train import build_split

    d = build_split("train", routes=["forest-00011"], workers=1)
    model = QuantileSpeedModel(n_estimators=10, seed=1).fit(d["X"], d["y"]).export_numpy(tmp_path / "m.npz")
    names = {}
    for k in range(5):
        eng, _ = run_fusion_dataset(tunnel60, flags=FusionFlags.rung(k), model=str(model),
                                    network=tunnel60.network)
        names[k] = {u[1] for u in eng.nav.log.updates}
    for k in (0, 1):
        assert not names[k] & {"zupt", "zaru", "nhc", "ml_speed", "map"}
    assert "nhc" in names[2] and not names[2] & {"ml_speed", "map"}
    assert "ml_speed" in names[3] and "map" not in names[3]
    assert {"ml_speed", "map"} <= names[4]


def test_fu09_equal_timestamps_deterministic(tunnel60):
    t, f, w = tunnel60["t_imu"][:6000], tunnel60["f_d"][:6000], tunnel60["w_d"][:6000]
    fixes = [dataclasses.replace(fx, t=float(t[np.searchsorted(t, fx.t)]))
             for fx in fixes_from_dataset(tunnel60) if fx.t < 59.0]  # every fix exactly on a sample time
    runs = []
    for fix_first in (True, False):
        eng = FusionEngine(default_config(), FusionFlags.rung(2), ltp=tunnel60.ltp, C_db_true=tunnel60["C_db"])
        i = 0
        for k in range(len(t)):
            if fix_first:
                while i < len(fixes) and fixes[i].t <= t[k]:
                    eng.push_gnss(fixes[i])
                    i += 1
            eng.push_imu(t[k:k + 1], f[k:k + 1], w[k:k + 1])
            if not fix_first:
                while i < len(fixes) and fixes[i].t <= t[k]:
                    eng.push_gnss(fixes[i])
                    i += 1
        runs.append(eng.finish())
    a, b = runs
    assert len(a) == len(b) > 0 and all(np.array_equal(x.p_enu, y.p_enu) for x, y in zip(a, b, strict=True))


def test_fu10_offline(no_network, tunnel60):
    _, outs = run_fusion_dataset(tunnel60, flags=FusionFlags.rung(2))
    assert outs and outs[-1].to_dict()["label"] == "SIMULATION"


def test_output_dict_is_json_ready(outs60):
    import json

    json.dumps(outs60[-1].to_dict())
    assert isinstance(FusionOutput, type) and GnssFix and C_D2B_NOMINAL is not None
