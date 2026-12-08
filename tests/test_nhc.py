"""Milestone 2.5: adaptive non-holonomic constraint. Integration numbers use train seeds 0-9."""

import numpy as np
import pytest
from test_constraints import _fd_check

from abraxas.config import ConstraintConfig, EskfConfig, default_config, make_rng
from abraxas.frames import C_D2B_NOMINAL, dcm_from_hpr, dcm_to_quat
from abraxas.nav._so3 import qexp
from abraxas.nav.constraints import nhc, nhc_jacobian, nhc_sigma_lat
from abraxas.nav.eskf import Eskf
from abraxas.nav.ins import NominalState
from abraxas.nav.navigator import Navigator, NavOptions

CC = ConstraintConfig()
E15 = EskfConfig(gnss_bias_states=False)


def test_nhc01_jacobian_finite_difference():
    rng = make_rng(1)
    for _ in range(5):
        C_db = dcm_from_hpr(*rng.uniform(-0.3, 0.3, 3)) @ C_D2B_NOMINAL
        x = NominalState(rng.normal(size=3), rng.normal(size=3) * 8, qexp(rng.normal(size=3)))
        h0, H = nhc_jacobian(x.C, x.v, C_db)
        err = _fd_check(lambda y, C=C_db: nhc_jacobian(y.C, y.v, C)[0], H, x)
        assert err < 1e-7, err


def _end_errors(cases):
    from abraxas.eval.batch import run_cases

    out = []
    for r in run_cases(cases):
        o0, o1 = r["outage"]
        m = (r["t"] >= o0) & (r["t"] <= o1)
        j = np.searchsorted(r["t_full"], o1) - 1
        out.append((r["err_h"][m][-1], abs(np.degrees(r["e_full"][j, 8])), np.linalg.norm(r["e_full"][j, 12:15])))
    return np.array(out)


@pytest.mark.slow
def test_nhc02_reduces_straight_road_outage_drift():
    from abraxas.eval.batch import Case

    on = _end_errors([Case("tunnel", s) for s in range(10)])
    off = _end_errors([Case("tunnel", s, nav_opts={"nhc": False}) for s in range(10)])
    print(f"NHC-02 tunnel 60 s, seeds 0-9: mean end error NHC {on[:, 0].mean():.2f} m "
          f"vs no-NHC {off[:, 0].mean():.2f} m")
    assert on[:, 0].mean() <= off[:, 0].mean()


@pytest.mark.slow
def test_nhc03_adaptive_vs_fixed_in_turns():
    from abraxas.eval.batch import Case

    ad = _end_errors([Case("forest", s) for s in range(10)])
    fx = _end_errors([Case("forest", s, cfg_overrides={"constraints__nhc_adaptive": False}) for s in range(10)])
    print(f"NHC-03 forest seeds 0-9: gyro-bias err adaptive {ad[:, 2].mean() * 1e3:.3f} vs fixed "
          f"{fx[:, 2].mean() * 1e3:.3f} mrad/s; end err {ad[:, 0].mean():.2f} vs {fx[:, 0].mean():.2f} m")
    assert ad[:, 2].mean() <= fx[:, 2].mean() * 1.05


def test_nhc04_bias_protection_exact():
    C_bn = dcm_from_hpr(0.7, 0.02, -0.01)
    x = NominalState(np.zeros(3), C_bn @ np.array([10.0, 0.08, 0.05]), dcm_to_quat(C_bn @ C_D2B_NOMINAL),
                     np.array([0.01, 0.02, -0.03]), np.array([1e-3, -1e-3, 2e-3]))
    e = Eskf(E15, x, Eskf.default_P0(E15))
    e.P[3:6, 9:15] = 1e-5
    e.P[9:15, 3:6] = 1e-5
    ba, bg = e.x.ba.copy(), e.x.bg.copy()
    r = nhc(e, C_D2B_NOMINAL, omega_z=CC.nhc_omega_protect_rps * 2, cfg=CC)
    assert r.accepted
    assert np.array_equal(e.x.ba, ba) and np.array_equal(e.x.bg, bg)
    assert np.linalg.eigvalsh(e.P).min() > 0


def _nav_with_state(v_n, opts=None):
    nav = Navigator(default_config(), opts or NavOptions(mount="nominal"))
    C_dn = dcm_from_hpr(0.3, 0.0, 0.0) @ C_D2B_NOMINAL
    nav.eskf = Eskf(default_config().eskf, NominalState(np.zeros(3), v_n, dcm_to_quat(C_dn)),
                    Eskf.default_P0(default_config().eskf))
    nav._last_gnss_accept_t = -100.0  # DR mode
    nav.t = 0.0
    return nav


def test_nhc05_skipped_low_speed_or_no_mount():
    nav = _nav_with_state(np.array([0.2, 0.0, 0.0]))
    nav.constraints_tick(np.zeros((10, 3)))
    assert not any(u[1] == "nhc" for u in nav.log.updates)
    nav = _nav_with_state(np.array([8.0, 3.0, 0.0]), NavOptions(mount="estimate"))  # estimator unconverged
    nav.constraints_tick(np.zeros((10, 3)))
    assert not any(u[1] == "nhc" for u in nav.log.updates)
    nav = _nav_with_state(np.array([8.0, 3.0, 0.0]))
    nav.constraints_tick(np.zeros((10, 3)))
    assert any(u[1] == "nhc" for u in nav.log.updates)


def test_nhc06_reverse_driving():
    C_bn = dcm_from_hpr(0.5, 0.0, 0.0)
    v_n = C_bn @ np.array([-3.0, 0.0, 0.0])
    x = NominalState(np.zeros(3), v_n, dcm_to_quat(C_bn @ C_D2B_NOMINAL))
    e = Eskf(E15, x, Eskf.default_P0(E15))
    q0 = e.x.q.copy()
    nis = [nhc(e, C_D2B_NOMINAL, 0.0, CC).nis for _ in range(50)]
    assert max(nis) < 1e-12
    assert np.allclose(e.x.q, q0, atol=1e-12)


def test_nhc07_sigma_monotone():
    w = np.linspace(0, 1.0, 200)
    s = np.array([nhc_sigma_lat(CC, x) for x in w])
    assert np.all(np.diff(s) >= 0)
