import numpy as np
import pytest

from abraxas.config import make_rng
from abraxas.frames import so3_log
from abraxas.sim.trajectory import HorizontalPath, RouteBuilder


def _complex_route(sideslip=0.002):
    rb = RouteBuilder(psi0=0.3, v0=0.0)
    rb.stop(5.0)
    rb.change(12.0)
    rb.cruise(100.0)
    rb.grade(0.06, 40.0)
    rb.turn(np.pi / 2, 60.0)
    rb.cruise(80.0)
    rb.grade(0.0, 40.0)
    rb.turn(-np.pi / 3, 80.0)
    rb.change(6.0)
    rb.turn(np.pi, 20.0)
    rb.change(0.0)
    rb.stop(5.0)
    rb.change(8.0)
    rb.cruise(50.0)
    return rb.build(sideslip_gain=sideslip)


def test_trj01_straight_constant_speed():
    rb = RouteBuilder(psi0=0.0, v0=20.0)
    rb.cruise(1000.0)
    tr = rb.build()
    t = np.linspace(0, 49, 50)
    x = tr.truth(t)
    assert np.allclose(x.a, 0, atol=1e-12) and np.allclose(x.omega_b, 0, atol=1e-12)
    assert np.allclose(x.p[:, 1], 20 * t, atol=1e-9) and np.allclose(x.p[:, 0], 0, atol=1e-9)


def test_trj02_constant_radius_arc():
    rb = RouteBuilder(psi0=0.0, v0=10.0)
    rb.cruise(10.0)
    rb.turn(np.pi, 100.0, L_clothoid=1e-3)
    tr = rb.build(sideslip_gain=0.0)
    x = tr.truth(np.array([1.0 + 100 * np.pi / 20]))  # mid-arc
    assert np.isclose(np.linalg.norm(x.a[0]), 1.0, atol=1e-6)
    assert np.isclose(x.omega_b[0, 2], 0.1, atol=1e-6)


def test_trj03_clothoid_closed_form_vs_quadrature():
    rng = make_rng(0)
    p = HorizontalPath(psi0=0.7)
    k = 0.0
    for _ in range(30):
        k1 = rng.uniform(-0.05, 0.05)
        p.add(rng.uniform(5, 120), k, k1)
        k = k1
    p.finalize()
    s = np.linspace(0, p.length, 3000)
    assert np.max(np.abs(p.pos(s) - p.pos_quadrature(s))) < 1e-9


def test_trj04_continuity_at_joints():
    tr = _complex_route()
    joints = tr.speed._t0[1:-1]
    for tj in joints:
        a, b = tr.truth(np.array([tj - 1e-9])), tr.truth(np.array([tj + 1e-9]))
        for name in ("p", "v", "a", "omega_b"):
            assert np.max(np.abs(getattr(a, name) - getattr(b, name))) < 1e-6, (name, tj)
        assert np.max(np.abs(a.C_bn - b.C_bn)) < 1e-6


def test_trj05_06_07_derivatives():
    tr = _complex_route()
    t = np.linspace(1.0, tr.duration - 1.0, 400)
    h = 1e-4
    xm, x0, xp = tr.truth(t - h), tr.truth(t), tr.truth(t + h)
    assert np.max(np.abs((xp.p - xm.p) / (2 * h) - x0.v)) < 1e-6
    assert np.max(np.abs((xp.v - xm.v) / (2 * h) - x0.a)) < 1e-5
    rel = np.einsum("nji,njk->nik", xm.C_bn, xp.C_bn)
    assert np.max(np.abs(so3_log(rel) / (2 * h) - x0.omega_b)) < 1e-6


def test_trj08_stop_dwell():
    tr = _complex_route()
    x = tr.truth(np.linspace(0.1, 4.9, 20))
    assert np.allclose(x.v, 0) and np.allclose(x.a, 0) and np.allclose(x.omega_b, 0)
    assert np.allclose(x.heading, 0.3)


def test_trj09_comfort_violation():
    rb = RouteBuilder(v0=25.0)
    with pytest.raises(ValueError, match="lateral"):
        rb.turn(np.pi / 2, 20.0)


def test_trj10_ramp_grade():
    rb = RouteBuilder(v0=5.0)
    rb.cruise(10)
    rb.grade(0.12, 10.0)
    rb.cruise(200)
    tr = rb.build()
    x = tr.truth(np.array([30.0]))
    assert abs(x.pitch[0] - np.arctan(0.12)) < 1e-12


def test_trj11_vectorised_equals_scalar():
    tr = _complex_route()
    t = np.linspace(0, tr.duration, 200)
    xb = tr.truth(t)
    for i in range(0, 200, 37):
        xs = tr.truth(np.array([t[i]]))
        assert np.array_equal(xs.p[0], xb.p[i]) and np.array_equal(xs.C_bn[0], xb.C_bn[i])
