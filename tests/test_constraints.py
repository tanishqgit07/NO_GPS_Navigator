"""Milestone 2.4: stationary detector, ZUPT and ZARU.  Thresholds were set on train seeds only (0-29)."""

import dataclasses

import numpy as np
import pytest

from abraxas.config import ConstraintConfig, EskfConfig, ImuNoiseConfig, default_config, make_rng
from abraxas.frames import C_D2B_NOMINAL
from abraxas.nav._so3 import qexp, qmul
from abraxas.nav.constraints import StationaryDetector, zaru, zupt
from abraxas.nav.eskf import Eskf
from abraxas.nav.ins import NominalState
from abraxas.sim.dataset import simulate
from abraxas.sim.sensor_model import generate_imu
from abraxas.sim.trajectory import RouteBuilder

CC = ConstraintConfig()
FS = 100.0


def run_detector(f, w, tick=10, cfg=CC):
    det = StationaryDetector(cfg, FS)
    out = []
    for k in range(0, len(f) - tick + 1, tick):
        out.append(det.update(f[k:k + tick], w[k:k + tick]))
    return np.repeat(np.array(out), tick), det


def _stop_route(T_stop=60.0, creep=None, T_creep=40.0):
    rb = RouteBuilder(v0=0.0)
    rb.stop(T_stop)
    if creep is not None:
        rb.change(creep, T=4.0)
        rb.cruise(creep * T_creep)
    return rb.build()


def _imu(traj, seed=0, cfg=None):
    t = np.arange(0, traj.duration, 1 / FS)
    x = traj.truth(t)
    s = generate_imu(t, x, C_D2B_NOMINAL, cfg or ImuNoiseConfig(), make_rng(seed))
    return t, x, s


@pytest.mark.slow
def test_zu01_detects_true_stops():
    """20 train routes (parking + urban_canyon, seeds 0-9). Recorded: per-stop recall and per-tick precision."""
    hit = n_stops = 0
    tp = fp = 0
    for sc in ("parking", "urban_canyon"):
        for seed in range(10):
            ds, route = simulate(sc, seed)
            stat, _ = run_detector(ds["f_d"], ds["w_d"])
            sp = ds["truth_speed"][: len(stat)]
            t = ds["t_imu"][: len(stat)]
            for a, b in route.stops:
                if b - a < 2.0:
                    continue
                n_stops += 1
                hit += bool(np.any(stat[(t >= a) & (t <= b)]))
            tp += np.sum(stat & (sp < 0.05))
            fp += np.sum(stat & (sp >= 0.05))
    recall, precision = hit / n_stops, tp / (tp + fp)
    print(f"ZU-01 stops={n_stops} recall={recall:.3f} tick-precision={precision:.4f}")
    assert recall >= 0.95 and precision >= 0.97


def test_zu02_no_chatter():
    t, x, s = _imu(_stop_route(20.0, creep=8.0, T_creep=20.0), seed=2)
    stat, det = run_detector(s.f_d, s.w_d)
    assert det.n_transitions == 2  # one enter, one exit


@pytest.mark.parametrize("v,max_fp", [(1.0, 0.05), (0.5, 1.0), (0.3, 1.0)])
def test_zu03_creep_false_positive_rate(v, max_fp):
    """Creep FP rate is recorded; only >= 1 m/s carries a hard bound (documented limitation below ~0.5 m/s)."""
    tr = _stop_route(10.0, creep=v, T_creep=40.0)
    t, x, s = _imu(tr, seed=3)
    stat, _ = run_detector(s.f_d, s.w_d)
    creep = (t[: len(stat)] > 16.0) & (np.abs(x.speed[: len(stat)] - v) < 1e-6)
    fp = float(stat[creep].mean())
    print(f"ZU-03 creep {v} m/s: stationary fraction {fp:.3f}")
    assert fp <= max_fp


def _static_filter(v0, bg_true=None, seed=0, T=60.0):
    bg_true = np.zeros(3) if bg_true is None else bg_true
    tr = _stop_route(T)
    cfg = dataclasses.replace(ImuNoiseConfig(), enable_bias=False, enable_scale=False)
    t, x, s = _imu(tr, seed, cfg)
    w = s.w_d + bg_true
    from abraxas.frames import dcm_to_quat

    ecfg = EskfConfig(gnss_bias_states=False)
    P0 = Eskf.default_P0(ecfg)
    P0[12:15, 12:15] = np.eye(3) * 0.02 ** 2
    x0 = NominalState(x.p[0], np.array(v0, float), dcm_to_quat(x.C_bn[0] @ C_D2B_NOMINAL))
    e = Eskf(ecfg, x0, P0)
    det = StationaryDetector(CC, FS)
    pvv0 = np.trace(e.P[3:6, 3:6])
    pbg0 = np.trace(e.P[12:15, 12:15])
    for k in range(0, len(t) - 11, 10):
        e.predict_block(s.f_d[k:k + 11], w[k:k + 11], 0.01)
        if det.update(s.f_d[k + 1:k + 11], w[k + 1:k + 11]):
            zupt(e, CC.sigma_zupt_mps, force=True)
            zaru(e, w[k + 1:k + 11].mean(axis=0), max(CC.sigma_zaru_floor_rps, 2e-4 / np.sqrt(0.1)))
    return e, pvv0, pbg0


def test_zu04_zupt_bounds_velocity():
    e, pvv0, _ = _static_filter([0.5, -0.3, 0.1])
    assert np.linalg.norm(e.x.v) < 3 * CC.sigma_zupt_mps
    assert np.trace(e.P[3:6, 3:6]) < pvv0


def test_zu05_zaru_observes_gyro_bias():
    bg = np.array([0.01, -0.004, 0.006])
    e, _, pbg0 = _static_filter([0, 0, 0], bg_true=bg, T=30.0)
    sd = np.sqrt(np.diag(e.P)[12:15])
    assert np.all(np.abs(e.x.bg - bg) < 3 * sd + 1e-4)
    assert np.trace(e.P[12:15, 12:15]) < pbg0


def _fd_check(h, H, x, n=15, eps=1e-6):
    from abraxas.nav.ins import NominalState  # noqa: F401

    def plus(d):
        y = x.copy()
        y.p, y.v = y.p + d[:3], y.v + d[3:6]
        y.q = qmul(y.q, qexp(d[6:9]))
        y.ba, y.bg = y.ba + d[9:12], y.bg + d[12:15]
        return y

    J = np.zeros((len(h(x)), n))
    for i in range(n):
        d = np.zeros(n)
        d[i] = eps
        J[:, i] = (h(plus(d)) - h(plus(-d))) / (2 * eps)
    return np.abs(J - H).max()


def test_zu06_jacobians_finite_difference():
    rng = make_rng(6)
    for _ in range(5):
        x = NominalState(rng.normal(size=3), rng.normal(size=3) * 5, qexp(rng.normal(size=3)),
                         rng.normal(size=3) * 0.05, rng.normal(size=3) * 0.01)
        Hz = np.zeros((3, 15))
        Hz[:, 3:6] = np.eye(3)
        Hr = np.zeros((3, 15))
        Hr[:, 12:15] = np.eye(3)
        assert _fd_check(lambda y: y.v, Hz, x) < 1e-7
        assert _fd_check(lambda y: y.bg, Hr, x) < 1e-7


def test_zu07_detector_causal():
    ds, _ = simulate("urban_canyon", 7)
    f, w = ds["f_d"].copy(), ds["w_d"].copy()
    a, _ = run_detector(f, w)
    K = 20000
    f[K:] += make_rng(1).normal(size=f[K:].shape)
    b, _ = run_detector(f, w)
    assert np.array_equal(a[:K], b[:K])


def test_detector_config_provenance():
    """CNS-07-style guard: thresholds must stay those derived from train seeds (documented in config)."""
    c = default_config().constraints
    assert (c.s_on_mps2, c.s_off_mps2, c.t_on_s) == (0.065, 0.09, 0.6)
