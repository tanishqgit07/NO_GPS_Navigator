import numpy as np
import pytest

from abraxas.config import make_rng
from abraxas.frames import (
    C_D2B_NOMINAL,
    G_N,
    WGS84_B,
    LocalTangentPlane,
    cov_enu_to_ellipse,
    dcm_from_hpr,
    dcm_to_quat,
    ecef_to_geodetic,
    ellipse_points,
    geodetic_to_ecef,
    hpr_from_dcm,
    quat_angle,
    quat_exp,
    quat_log,
    quat_mul,
    quat_normalize,
    quat_to_dcm,
    rotation_angle,
    skew,
    so3_exp,
    so3_log,
    vee,
)


def _rand_quats(n, seed=0):
    return quat_normalize(make_rng(seed).standard_normal((n, 4)))


def test_fr01_vee_skew():
    v = make_rng(1).standard_normal((1000, 3))
    assert np.array_equal(vee(skew(v)), v)


def test_fr02_dcm_orthonormal():
    C = quat_to_dcm(_rand_quats(1000))
    eye = np.einsum("nij,nkj->nik", C, C)
    assert np.max(np.abs(eye - np.eye(3))) < 1e-12
    assert np.max(np.abs(np.linalg.det(C) - 1)) < 1e-12


def test_fr03_quat_dcm_roundtrip_incl_180():
    q = _rand_quats(1000)
    q = np.vstack([q, [0, 1, 0, 0], [0, 0, 0, 1], quat_exp(np.array([np.pi - 1e-9, 0, 0]))])
    q2 = dcm_to_quat(quat_to_dcm(q))
    assert np.max(quat_angle(q, q2)) < 1e-7  # angle via log is ill-conditioned at 1e-8 level near 0
    assert np.max(np.abs(quat_to_dcm(q2) - quat_to_dcm(q))) < 1e-12


@pytest.mark.parametrize("mag", [0.0, 1e-12, 1e-8, 1e-3, 1.0, np.pi - 1e-6])
def test_fr04_exp_log_inverse(mag):
    d = make_rng(2).standard_normal(3)
    phi = d / np.linalg.norm(d) * mag
    back = quat_log(quat_exp(phi))
    assert np.linalg.norm(back - phi) <= 1e-12 * max(1.0, mag)
    assert np.linalg.norm(so3_log(so3_exp(phi)) - phi) <= 1e-9 * max(1.0, mag)


def test_fr05_product_matches_dcm_product():
    p, q = _rand_quats(500, 3), _rand_quats(500, 4)
    assert np.max(np.abs(quat_to_dcm(quat_mul(p, q)) - quat_to_dcm(p) @ quat_to_dcm(q))) < 1e-12


def test_fr06_composition_order():
    C_bn = dcm_from_hpr(np.pi / 2, 0.0, 0.0)
    ez = np.array([0.0, 0.0, 1.0])
    good = C_bn @ (C_D2B_NOMINAL @ ez)
    assert np.allclose((C_bn @ C_D2B_NOMINAL) @ ez, good)
    assert not np.allclose((C_D2B_NOMINAL @ C_bn) @ ez, good)
    # screen normal points backwards (driver): heading East -> device z points West
    assert np.allclose(good, [-1, 0, 0], atol=1e-12)


def test_fr07_heading_convention():
    C = dcm_from_hpr(np.pi / 2, 0.0, 0.0)
    assert np.allclose(C @ [1, 0, 0], [1, 0, 0], atol=1e-15)
    C0 = dcm_from_hpr(0.0, 0.0, 0.0)
    assert np.allclose(C0, [[0, 1, 0], [1, 0, 0], [0, 0, -1]])
    assert np.isclose(np.linalg.det(C0), 1.0)


def test_fr08_gravity_reading_at_rest():
    C_bn = dcm_from_hpr(0.3, 0.0, 0.0)
    f_b = C_bn.T @ (np.zeros(3) - G_N)
    f_d = C_D2B_NOMINAL.T @ f_b
    assert np.allclose(f_b, [0, 0, -9.80665], atol=1e-12)
    assert np.allclose(f_d, [0, 9.80665, 0], atol=1e-12)


def test_fr09_strict_nonunit():
    with pytest.raises(ValueError):
        quat_to_dcm(np.array([2.0, 0, 0, 0]), strict=True)


def test_fr10_batch_equals_scalar():
    q = _rand_quats(50, 5)
    batch = quat_to_dcm(q)
    for i in range(50):
        assert np.array_equal(batch[i], quat_to_dcm(q[i]))


def test_hpr_roundtrip():
    rng = make_rng(9)
    psi = rng.uniform(-np.pi, np.pi, 200)
    th = rng.uniform(-0.5, 0.5, 200)
    ph = rng.uniform(-0.5, 0.5, 200)
    C = dcm_from_hpr(psi, th, ph)
    p2, t2, r2 = hpr_from_dcm(C)
    assert np.allclose(np.cos(p2 - psi), 1) and np.allclose(t2, th) and np.allclose(r2, ph)
    assert np.max(rotation_angle(C, dcm_from_hpr(p2, t2, r2))) < 1e-12


# ------------------------------------------------------------------ geodesy


def test_geo01_roundtrip():
    rng = make_rng(11)
    lat = np.radians(rng.uniform(-89.9, 89.9, 10000))
    lon = np.radians(rng.uniform(-180, 180, 10000))
    h = rng.uniform(-500, 9000, 10000)
    la, lo, hh = ecef_to_geodetic(geodetic_to_ecef(lat, lon, h))
    assert np.max(np.abs(la - lat)) < 1e-12
    assert np.max(np.abs(np.angle(np.exp(1j * (lo - lon))))) < 1e-12
    assert np.max(np.abs(hh - h)) < 1e-6


@pytest.mark.parametrize("lat,lon", [(90, 0), (-90, 0), (0, 0), (0, 180)])
def test_geo02_pole_equator(lat, lon):
    la, lo, hh = ecef_to_geodetic(geodetic_to_ecef(np.radians(lat), np.radians(lon), 100.0))
    assert np.isfinite(la) and abs(hh - 100.0) < 1e-6 and abs(np.degrees(la) - lat) < 1e-9


def test_geo03_04_reference_points():
    assert np.allclose(geodetic_to_ecef(0.0, 0.0, 0.0), [6378137.0, 0, 0], atol=0)
    assert abs(geodetic_to_ecef(np.pi / 2, 0.0, 0.0)[2] - WGS84_B) < 1e-6


def test_geo05_06_enu_axes():
    ltp = LocalTangentPlane(28.6, 77.2, 200.0)
    assert np.max(np.abs(ltp.to_enu(28.6, 77.2, 200.0))) < 1e-9
    n = ltp.to_enu(28.6001, 77.2, 200.0)
    e = ltp.to_enu(28.6, 77.2001, 200.0)
    u = ltp.to_enu(28.6, 77.2, 210.0)
    assert n[1] > 10 and abs(n[0]) < 1e-6
    assert e[0] > 9 and abs(e[1]) < 1e-3
    assert abs(u[2] - 10) < 1e-6


def test_geo07_enu_roundtrip():
    ltp = LocalTangentPlane(12.97, 77.59, 900.0)
    enu = make_rng(4).uniform(-50000, 50000, (500, 3))
    enu[:, 2] /= 100
    lat, lon, h = ltp.to_geodetic(enu)
    back = ltp.to_enu(lat, lon, h)
    assert np.max(np.abs(back - enu)) < 1e-6


def test_geo08_09_ellipse():
    a, b, ang = cov_enu_to_ellipse(np.diag([4.0, 1.0]), 1.0)
    assert np.isclose(a, 2) and np.isclose(b, 1) and np.isclose(np.sin(ang), 0, atol=1e-12)
    R = np.array([[np.cos(np.pi / 6), -np.sin(np.pi / 6)], [np.sin(np.pi / 6), np.cos(np.pi / 6)]])
    a, b, ang = cov_enu_to_ellipse(R @ np.diag([4.0, 1.0]) @ R.T, 2.0)
    assert np.isclose(a, 4) and np.isclose(b, 2) and np.isclose(np.sin(2 * (ang - np.pi / 6)), 0, atol=1e-9)


def test_geo10_nonpsd():
    with pytest.raises(ValueError):
        cov_enu_to_ellipse(np.array([[1.0, 2.0], [2.0, 1.0]]))


def test_geo11_probability_content():
    P = np.array([[9.0, 2.0], [2.0, 4.0]])
    x = make_rng(5).multivariate_normal([0, 0], P, size=200000)
    m = np.einsum("ni,ij,nj->n", x, np.linalg.inv(P), x)
    assert abs(np.mean(m <= 1) - 0.3935) < 0.003
    assert abs(np.mean(m <= 4) - 0.8647) < 0.003
    pts = ellipse_points(P, 1.0, 16)
    mm = np.einsum("ni,ij,nj->n", pts, np.linalg.inv(P), pts)
    assert np.allclose(mm, 1.0)
