import numpy as np
from scipy import stats

from abraxas.config import MountConfig, default_config, make_rng
from abraxas.frames import C_D2B_NOMINAL, LocalTangentPlane, rotation_angle
from abraxas.sim.dataset import simulate
from abraxas.sim.sensor_model import IdealImu, sample_mount
from abraxas.sim.trajectory import RouteBuilder


def _turn_route():
    rb = RouteBuilder(psi0=0.0, v0=0.0)
    rb.stop(5.0)
    rb.change(10.0)
    rb.cruise(20.0)
    rb.turn(np.pi, 100.0, L_clothoid=1e-3)
    return rb.build(sideslip_gain=0.0)


def test_si01_gravity_at_rest():
    imu = IdealImu(_turn_route(), C_D2B_NOMINAL)
    f_d, w_d = imu.at(np.array([1.0, 2.0]))
    assert np.allclose(f_d, [0, 9.80665, 0], atol=1e-12) and np.allclose(w_d, 0)


def test_si02_level_turn_specific_force():
    tr = _turn_route()
    imu = IdealImu(tr, C_D2B_NOMINAL)
    t_mid = 5.0 + 2 * 10 / 3 + 2.0 + 0.5 * 100 * np.pi / 10  # inside the arc
    f_b, _ = imu.body(np.array([t_mid]))
    assert np.allclose(f_b[0], [0, 1.0, -9.80665], atol=1e-6)


def test_si03_norm_invariance():
    tr = _turn_route()
    t = np.linspace(0, tr.duration, 300)
    a = IdealImu(tr, C_D2B_NOMINAL)
    b = IdealImu(tr, sample_mount(make_rng(3), MountConfig(mode="random_full")))
    fa, wa = a.at(t)
    fb, wb = b.at(t)
    assert np.allclose(np.linalg.norm(fa, axis=1), np.linalg.norm(fb, axis=1), atol=1e-12)
    assert np.allclose(np.linalg.norm(wa, axis=1), np.linalg.norm(wb, axis=1), atol=1e-12)


def test_si04_uniform_random_mount():
    rng = make_rng(4)
    ang = np.array([rotation_angle(np.eye(3), sample_mount(rng, MountConfig(mode="random_full")))
                    for _ in range(4000)])
    cdf = lambda x: (x - np.sin(x)) / np.pi  # Haar measure angle distribution on SO(3)
    assert stats.kstest(ang, cdf).pvalue > 0.01


def test_si05_gnss_geodetic_roundtrip():
    ds, route = simulate("tunnel", 1, default_config().replace(gnss__enable=False))
    ltp = LocalTangentPlane(*route.anchor)
    enu = ltp.to_enu(ds["lat"], ds["lon"], ds["h"])
    t = ds["t_gnss"]
    assert np.max(np.abs(enu - route.trajectory.truth(t).p)) < 1e-6


def test_si06_course_nan_at_rest():
    ds, _ = simulate("urban_canyon", 2)
    slow = ds["gnss_speed"] < 0.5
    assert np.all(np.isnan(ds["gnss_course"][slow]))


def test_si07_perturbation_bound():
    rng = make_rng(7)
    cfg = MountConfig(mode="nominal_perturbed", perturb_deg=15.0)
    for _ in range(500):
        C = sample_mount(rng, cfg)
        assert rotation_angle(C_D2B_NOMINAL, C) <= np.radians(15.0) * np.sqrt(3) + 1e-9


def test_si08_continuous_equals_sampled():
    tr = _turn_route()
    imu = IdealImu(tr, C_D2B_NOMINAL)
    grid = np.arange(0, 20, 0.01)
    f_all, _ = imu.sample(grid)
    for k in (0, 517, 1999):
        assert np.array_equal(imu.at(np.array([grid[k]]))[0][0], f_all[k])
