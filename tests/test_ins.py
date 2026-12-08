import numpy as np
import pytest
from _navhelpers import ideal_device_stream, state_from_truth

from abraxas.frames import G_N, quat_angle
from abraxas.nav.ins import DtError, NominalState, ins_step


def _run(f, w, x0, dt, g=G_N):
    x, C = x0.copy(), None
    for k in range(len(f) - 1):
        x, C = ins_step(x, f[k], w[k], f[k + 1], w[k + 1], dt, g, C)
    return x


def test_ins01_stationary_hold():
    f = np.tile([0.0, 0.0, 9.80665], (60001, 1))
    w = np.zeros((60001, 3))
    x = _run(f, w, NominalState(), 0.01)
    assert np.linalg.norm(x.p) < 1e-9


def test_ins02_constant_rate_rotation_exact():
    w = np.tile([0.01, -0.02, 0.3], (1001, 1))
    x0 = NominalState()
    # specific force consistent with zero acceleration: f = C^T (-g) changes with attitude -> test attitude only
    x, C = x0.copy(), None
    for _ in range(1000):
        x, C = ins_step(x, np.zeros(3), w[0], np.zeros(3), w[0], 0.01, np.zeros(3), C)
    from abraxas.frames import quat_exp
    assert quat_angle(x.q, quat_exp(w[0] * 10.0)) < 1e-12


@pytest.mark.parametrize("scenario", ["forest", "urban_canyon", "parking"])
def test_ins03_second_order_convergence(scenario):
    """Log-log slope of the 30 s error (position + 30 s x velocity) over five step sizes."""
    dts = (0.04, 0.02, 0.01, 0.005, 0.0025)
    errs = []
    for dt in dts:
        r, t, xt, f, w, C_dn = ideal_device_stream(scenario, 0, T=30.0, dt=dt)
        x = _run(f, w, state_from_truth(xt, 0, C_dn), dt)
        errs.append(np.linalg.norm(x.p - xt.p[-1]) + 30.0 * np.linalg.norm(x.v - xt.v[-1]))
    slope = np.polyfit(np.log(dts), np.log(errs), 1)[0]
    print(f"INS-03 {scenario}: slope {slope:.2f}, errors {errs}")
    assert 1.8 <= slope <= 2.3


@pytest.mark.parametrize("scenario", ["tunnel", "urban_canyon", "parking"])
def test_ins04_noise_free_drift_100hz(scenario):
    r, t, xt, f, w, C_dn = ideal_device_stream(scenario, 0, T=60.0, dt=0.01)
    x = _run(f, w, state_from_truth(xt, 0, C_dn), 0.01)
    err = np.linalg.norm(x.p - xt.p[-1])
    print(f"INS-04 {scenario} 60 s noise-free 100 Hz drift = {err:.3e} m")
    assert err < 0.5  # loose regression bound; measured values are recorded in the commit body


def test_ins05_bias_compensation():
    r, t, xt, f, w, C_dn = ideal_device_stream("tunnel", 0, T=20.0, dt=0.01)
    ba, bg = np.array([0.05, -0.03, 0.02]), np.array([0.003, -0.002, 0.001])
    x0 = state_from_truth(xt, 0, C_dn)
    ref = _run(f, w, x0, 0.01)
    x0b = x0.copy()
    x0b.ba, x0b.bg = ba.copy(), bg.copy()
    biased = _run(f + ba, w + bg, x0b, 0.01)
    assert np.linalg.norm(ref.p - biased.p) < 1e-9


def test_ins06_wrong_gravity_sign():
    f = np.tile([0.0, 0.0, 9.80665], (1001, 1))
    x = _run(f, np.zeros((1001, 3)), NominalState(), 0.01, g=-G_N)
    assert abs(x.p[2] - 0.5 * 2 * 9.80665 * 100) < 1e-6


@pytest.mark.parametrize("dt", [0.0, -0.01])
def test_ins07_bad_dt(dt):
    with pytest.raises(DtError):
        ins_step(NominalState(), np.zeros(3), np.zeros(3), np.zeros(3), np.zeros(3), dt)


def test_ins08_quaternion_unit():
    rng = np.random.default_rng(8)
    x, C = NominalState(), None
    for _ in range(20000):
        w = rng.normal(0, 0.5, 3)
        x, C = ins_step(x, np.zeros(3), w, np.zeros(3), w, 0.01, np.zeros(3), C)
        assert abs(np.linalg.norm(x.q) - 1) < 1e-14


def test_ins09_block_equals_steps():
    from abraxas.nav.ins import propagate_block

    r, t, xt, f, w, C_dn = ideal_device_stream("forest", 0, T=30.0, dt=0.01)
    x0 = state_from_truth(xt, 0, C_dn)
    x0.ba, x0.bg = np.array([0.01, 0.02, -0.01]), np.array([1e-3, 0.0, -1e-3])
    ref = _run(f, w, x0, 0.01)
    xb = x0.copy()
    for k0 in range(0, len(f) - 1, 10):
        xb, _, _ = propagate_block(xb, f[k0:k0 + 11], w[k0:k0 + 11], 0.01)
    assert np.abs(xb.p - ref.p).max() < 1e-9 and np.abs(xb.q - ref.q).max() < 1e-12
