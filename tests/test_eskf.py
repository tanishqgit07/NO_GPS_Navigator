import dataclasses

import numpy as np
import pytest
from _navhelpers import ideal_device_stream, state_from_truth

from abraxas.config import EskfConfig, make_rng
from abraxas.nav._so3 import qconj, qexp, qlog, qmul, skew3
from abraxas.nav.eskf import Eskf, discretize_taylor, discretize_van_loan, noise_G, process_noise_Qc
from abraxas.nav.ins import NominalState, ins_step

CFG = EskfConfig(gnss_bias_states=False, mount_states=False)  # core 15-state filter; augmented tests below


def _inject(x, dx):
    y = x.copy()
    y.p, y.v = y.p + dx[:3], y.v + dx[3:6]
    y.q = qmul(y.q, qexp(dx[6:9]))
    y.ba, y.bg = y.ba + dx[9:12], y.bg + dx[12:]
    return y


def _diff(a, b):
    return np.r_[a.p - b.p, a.v - b.v, qlog(qmul(qconj(b.q), a.q)), a.ba - b.ba, a.bg - b.bg]


@pytest.fixture(scope="module")
def stream():
    return ideal_device_stream("parking", 0, T=12.0, dt=0.01)


def test_ekf01_jacobian_matches_finite_difference(stream):
    _, _, xt, f, w, C_dn = stream
    k, dt = 50, 0.01
    x0 = state_from_truth(xt, k, C_dn)
    x0.ba, x0.bg = np.array([0.02, -0.01, 0.03]), np.array([1e-3, -2e-3, 5e-4])
    e = Eskf(CFG, x0, np.eye(15))
    Fdt = e.F_matrix(f[k], w[k], f[k + 1], w[k + 1]) * dt
    Phi = np.eye(15) + Fdt + 0.5 * Fdt @ Fdt
    base, _ = ins_step(x0, f[k], w[k], f[k + 1], w[k + 1], dt)
    J = np.zeros((15, 15))
    for i in range(15):
        d = np.zeros(15)
        d[i] = 1e-6
        xp, _ = ins_step(_inject(x0, d), f[k], w[k], f[k + 1], w[k + 1], dt)
        xm, _ = ins_step(_inject(x0, -d), f[k], w[k], f[k + 1], w[k + 1], dt)
        J[:, i] = (_diff(xp, base) - _diff(xm, base)) / 2e-6
    assert np.abs(J - Phi).max() < 1e-5


def test_ekf02_van_loan_vs_taylor(stream):
    _, _, xt, f, w, C_dn = stream
    e = Eskf(CFG, state_from_truth(xt, 100, C_dn), np.eye(15))
    F = e.F_matrix(f[100], w[100], f[101], w[101])
    G, Qc = noise_G(e.C), process_noise_Qc(CFG)
    P1, Q1 = discretize_van_loan(F, G, Qc, 0.01)
    P2, Q2 = discretize_taylor(F, G, Qc, 0.01)
    assert np.abs(P1 - P2).max() < 1e-5
    nz = np.abs(Q1) > 1e-3 * np.abs(Q1).max()
    assert np.all(np.abs(Q1[nz] - Q2[nz]) / np.abs(Q1[nz]) < 2e-3)


def test_ekf03_joseph_keeps_spd():
    rng = make_rng(3)
    e = Eskf(CFG, NominalState(), Eskf.default_P0(CFG))
    for i in range(3000):
        H = rng.normal(size=(2, 15))
        e.update("rand", rng.normal(size=2) * 0.1, H, np.eye(2) * 1e-4, force=True,
                 mode="consider_biases" if i % 2 else "normal")
        assert np.allclose(e.P, e.P.T)
    assert np.linalg.eigvalsh(e.P).min() > 0


def test_ekf04_gate_rejects_outlier():
    e = Eskf(CFG, NominalState(), Eskf.default_P0(CFG))
    for _ in range(3):
        r = e.gnss_position(np.array([500.0, 0, 0]), 2.0, 3.0)
        assert not r.accepted and r.nis > r.threshold
    assert e.consecutive_rejects["gnss_pos"] == 3
    assert np.allclose(e.x.p, 0)
    r = e.gnss_position(np.array([1.0, -1.0, 0.5]), 2.0, 3.0)
    assert r.accepted and e.consecutive_rejects["gnss_pos"] == 0


def test_ekf05_consider_mode_freezes_biases():
    e = Eskf(CFG, NominalState(), Eskf.default_P0(CFG))
    e.P[3:6, 9:12] = e.P[9:12, 3:6] = 1e-4 * np.eye(3)
    H = np.zeros((3, 15))
    H[:, 3:6] = np.eye(3)
    e.update("v", np.array([0.3, -0.2, 0.1]), H, np.eye(3) * 0.01, mode="consider_biases")
    assert np.all(e.x.ba == 0) and np.all(e.x.bg == 0)
    assert np.linalg.norm(e.x.v) > 0


def test_ekf06_reset_jacobian_applied():
    e = Eskf(CFG, NominalState(), Eskf.default_P0(CFG))
    P_before = e.P.copy()
    dth = np.array([0.02, -0.01, 0.03])
    dx = np.zeros(15)
    dx[6:9] = dth
    e.inject(dx)
    Gm = np.eye(3) - 0.5 * skew3(dth)
    assert np.allclose(e.P[6:9, 6:9], Gm @ P_before[6:9, 6:9] @ Gm.T)


def test_ekf07_non_spd_innovation_raises():
    e = Eskf(CFG, NominalState(), np.zeros((15, 15)))
    with pytest.raises(np.linalg.LinAlgError, match="not SPD"):
        e.update("bad", np.zeros(1), np.zeros((1, 15)), np.array([[-1.0]]))


def test_ekf08_measurement_reduces_uncertainty():
    e = Eskf(CFG, NominalState(), Eskf.default_P0(CFG))
    tr0 = np.trace(e.P[:3, :3])
    e.gnss_position(np.array([1.0, 2.0, 0.0]), 1.0, 1.5)
    assert np.trace(e.P[:3, :3]) < tr0


@pytest.mark.slow
def test_ekf09_monte_carlo_propagation_matches_P(stream):
    """Propagated covariance equals the empirical spread of truly noisy free-inertial runs (MATH.md §7)."""
    _, _, xt, f, w, C_dn = stream
    cfg = dataclasses.replace(CFG, q_accel_inflation=1.0, q_gyro_inflation=1.0, init_yaw_sigma_deg=1.0)
    P0 = Eskf.default_P0(cfg)
    P0[9:15, 9:15] = np.diag(np.r_[np.full(3, 0.01 ** 2), np.full(3, 5e-4 ** 2)])
    L0 = np.linalg.cholesky(P0)
    dt, n = 0.01, 600
    x_truth0 = state_from_truth(xt, 0, C_dn)
    e = Eskf(cfg, x_truth0, P0)
    for k in range(n):
        e.predict(f[k], w[k], f[k + 1], w[k + 1], dt)
    rng = make_rng(9)
    errs = []
    sa, sg = cfg.accel_vrw_mps2_per_rthz / np.sqrt(dt), cfg.gyro_arw_rps_per_rthz / np.sqrt(dt)
    for _ in range(300):
        dx0 = L0 @ rng.standard_normal(15)
        x = _inject(x_truth0, -dx0)  # estimate = truth with an initial error; error = truth - estimate
        na, ng = rng.standard_normal((n + 1, 3)) * sa, rng.standard_normal((n + 1, 3)) * sg
        bat, bgt = dx0[9:12], dx0[12:15]  # true biases relative to the zero estimate
        x.ba, x.bg = np.zeros(3), np.zeros(3)
        C = None
        for k in range(n):
            x, C = ins_step(x, f[k] + bat + na[k], w[k] + bgt + ng[k], f[k + 1] + bat + na[k + 1],
                            w[k + 1] + bgt + ng[k + 1], dt, C0=C)
        truth_n = state_from_truth(xt, n, C_dn)
        truth_n.ba, truth_n.bg = bat, bgt
        errs.append(_diff(truth_n, x))
    emp = np.cov(np.array(errs).T)
    for blk in (slice(0, 2), slice(3, 5), slice(6, 9)):
        ratio = np.diag(emp)[blk] / np.diag(e.P)[blk]
        assert np.all((ratio > 0.7) & (ratio < 1.4)), (blk, ratio)


# ---------------------------------------------------------------- GNSS-error states (indices 15:18)
CFG18 = EskfConfig(mount_states=False)


def test_ekf10_augmented_dimensions_and_decay():
    e = Eskf(CFG18, NominalState(), Eskf.default_P0(CFG18))
    assert e.n == 18 and e.P.shape == (18, 18)
    e.gb = np.array([2.0, -1.0, 3.0])
    e.set_gnss_bias_sigma(2.0, 3.0)
    f = np.tile([0.0, 0.0, 9.80665], (11, 1))
    e.predict_block(f, np.zeros((11, 3)), 0.01)
    phi = np.exp(-0.1 / CFG18.gnss_bias_tau_s)
    assert np.allclose(e.gb, np.array([2.0, -1.0, 3.0]) * phi)


def test_ekf11_gnss_bias_stationary_variance():
    """Long free propagation drives the bias-state variance to sigma_b^2 (exact GM discretisation)."""
    e = Eskf(CFG18, NominalState(), Eskf.default_P0(CFG18))
    e.set_gnss_bias_sigma(2.0, 3.0)
    f = np.tile([0.0, 0.0, 9.80665], (11, 1))
    for _ in range(4000):
        e.predict_block(f, np.zeros((11, 3)), 0.01)
    assert np.allclose(np.diag(e.P)[15:18], [4.0, 4.0, 9.0], rtol=1e-3)


def test_ekf12_position_and_bias_split():
    """One fix cannot separate position from GNSS bias; their sum is what gets corrected."""
    P0 = Eskf.default_P0(CFG18)
    e = Eskf(CFG18, NominalState(), P0)
    e.set_gnss_bias_sigma(2.0, 3.0)
    r = e.gnss_position(np.array([3.0, 0.0, 0.0]), 0.5, 0.5)
    assert r.accepted
    moved = e.x.p[0] + e.gb[0]
    assert 2.5 < moved < 3.0 and e.x.p[0] > 0 and e.gb[0] > 0
    assert np.linalg.eigvalsh(e.P).min() > 0


def test_ekf13_reset_restores_bias_block():
    e = Eskf(CFG18, NominalState(), Eskf.default_P0(CFG18))
    e.set_gnss_bias_sigma(2.0, 3.0)
    e.gb = np.array([1.0, 1.0, 1.0])
    e.reset_position(np.array([10.0, 0, 0]), 0.5, 0.8)
    assert np.all(e.gb == 0)
    assert np.allclose(np.diag(e.P)[15:18], [4.0, 4.0, 9.0])
    assert np.allclose(np.diag(e.P)[0:3], [0.25 + 4, 0.25 + 4, 0.64 + 9])
    assert np.linalg.eigvalsh(e.P).min() > 0
