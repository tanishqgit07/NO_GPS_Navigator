"""Frames, rotations and geodesy (see docs/MATH.md §1-§3).

Conventions (fixed for the whole project):

* ``n``  navigation frame: local ENU tangent plane (+x East, +y North, +z Up), ``G_N = [0, 0, -9.80665]``.
* ``b``  vehicle body frame: ISO/FRD (+x forward, +y right, +z down).
* ``d``  phone device frame: Android (+x right, +y up, +z out of the screen).
* Quaternions are Hamilton, scalar first ``[qw, qx, qy, qz]``; ``q_b^n`` maps body to nav:
  ``v_n = C(q) v_b``.  Rotations compose right-to-left: ``C_d^n = C_b^n @ C_d^b``.
* Heading ``psi`` is measured from North, clockwise; pitch ``theta`` nose-up positive; roll ``phi``
  right-side-down positive.
"""

from __future__ import annotations

import numpy as np

G_N = np.array([0.0, 0.0, -9.80665])
GRAVITY = 9.80665

# Nominal dash-cradle mount: phone upright, screen facing the driver.
# Columns are the device axes expressed in the body frame: x_d = +y_b, y_d = -z_b, z_d = -x_b.
C_D2B_NOMINAL = np.array([[0.0, 0.0, -1.0],
                          [1.0, 0.0, 0.0],
                          [0.0, -1.0, 0.0]])

_SMALL = 1e-8

# ----------------------------------------------------------------------------- SO(3) basics


def skew(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=float)
    z = np.zeros(v.shape[:-1])
    return np.stack([
        np.stack([z, -v[..., 2], v[..., 1]], axis=-1),
        np.stack([v[..., 2], z, -v[..., 0]], axis=-1),
        np.stack([-v[..., 1], v[..., 0], z], axis=-1),
    ], axis=-2)


def vee(S: np.ndarray) -> np.ndarray:
    S = np.asarray(S, dtype=float)
    return np.stack([S[..., 2, 1], S[..., 0, 2], S[..., 1, 0]], axis=-1)


def quat_mul(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Hamilton product ``p ⊗ q`` (broadcasts over leading axes)."""
    p = np.asarray(p, dtype=float)
    q = np.asarray(q, dtype=float)
    pw, px, py, pz = p[..., 0], p[..., 1], p[..., 2], p[..., 3]
    qw, qx, qy, qz = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.stack([
        pw * qw - px * qx - py * qy - pz * qz,
        pw * qx + px * qw + py * qz - pz * qy,
        pw * qy - px * qz + py * qw + pz * qx,
        pw * qz + px * qy - py * qx + pz * qw,
    ], axis=-1)


def quat_conj(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=float)
    return q * np.array([1.0, -1.0, -1.0, -1.0])


def quat_normalize(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=float)
    return q / np.linalg.norm(q, axis=-1, keepdims=True)


def quat_to_dcm(q: np.ndarray, strict: bool = False) -> np.ndarray:
    q = np.asarray(q, dtype=float)
    if strict and np.any(np.abs(np.linalg.norm(q, axis=-1) - 1.0) > 1e-9):
        raise ValueError("quaternion is not unit norm")
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], axis=-1),
        np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], axis=-1),
        np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], axis=-1),
    ], axis=-2)


def _dcm_to_quat_single(C: np.ndarray) -> np.ndarray:
    tr = C[0, 0] + C[1, 1] + C[2, 2]
    cands = np.array([tr, C[0, 0], C[1, 1], C[2, 2]])
    i = int(np.argmax(cands))
    if i == 0:
        w = 0.5 * np.sqrt(1.0 + tr)
        q = [w, (C[2, 1] - C[1, 2]) / (4 * w), (C[0, 2] - C[2, 0]) / (4 * w), (C[1, 0] - C[0, 1]) / (4 * w)]
    elif i == 1:
        x = 0.5 * np.sqrt(1.0 + 2 * C[0, 0] - tr)
        q = [(C[2, 1] - C[1, 2]) / (4 * x), x, (C[0, 1] + C[1, 0]) / (4 * x), (C[0, 2] + C[2, 0]) / (4 * x)]
    elif i == 2:
        y = 0.5 * np.sqrt(1.0 + 2 * C[1, 1] - tr)
        q = [(C[0, 2] - C[2, 0]) / (4 * y), (C[0, 1] + C[1, 0]) / (4 * y), y, (C[1, 2] + C[2, 1]) / (4 * y)]
    else:
        z = 0.5 * np.sqrt(1.0 + 2 * C[2, 2] - tr)
        q = [(C[1, 0] - C[0, 1]) / (4 * z), (C[0, 2] + C[2, 0]) / (4 * z), (C[1, 2] + C[2, 1]) / (4 * z), z]
    q = np.array(q)
    return q if q[0] >= 0 else -q


def dcm_to_quat(C: np.ndarray) -> np.ndarray:
    """Shepperd's method; returns the canonical quaternion with ``qw >= 0``."""
    C = np.asarray(C, dtype=float)
    if C.ndim == 2:
        return _dcm_to_quat_single(C)
    flat = C.reshape(-1, 3, 3)
    return np.array([_dcm_to_quat_single(c) for c in flat]).reshape(C.shape[:-2] + (4,))


def quat_exp(phi: np.ndarray) -> np.ndarray:
    """Rotation vector -> unit quaternion: ``[cos(|phi|/2), sin(|phi|/2) phi/|phi|]``."""
    phi = np.asarray(phi, dtype=float)
    th = np.linalg.norm(phi, axis=-1)
    small = th < _SMALL
    th_safe = np.where(small, 1.0, th)
    w = np.where(small, 1.0 - th * th / 8.0, np.cos(th_safe / 2.0))
    k = np.where(small, 0.5 - th * th / 48.0, np.sin(th_safe / 2.0) / th_safe)
    return np.concatenate([w[..., None], k[..., None] * phi], axis=-1)


def quat_log(q: np.ndarray) -> np.ndarray:
    """Unit quaternion -> rotation vector (shortest rotation)."""
    q = np.asarray(q, dtype=float)
    q = np.where(q[..., :1] < 0, -q, q)
    v = q[..., 1:]
    s = np.linalg.norm(v, axis=-1)
    th = 2.0 * np.arctan2(s, q[..., 0])
    small = s < _SMALL
    w = np.where(small, q[..., 0], 1.0)
    k = np.where(small, 2.0 / w * (1.0 - s * s / (3.0 * w * w)), th / np.where(small, 1.0, s))
    return k[..., None] * v


def quat_rotate(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    return np.einsum("...ij,...j->...i", quat_to_dcm(q), v)


def so3_exp(phi: np.ndarray) -> np.ndarray:
    """Rodrigues: ``I + sin(t)/t [phi]x + (1-cos t)/t^2 [phi]x^2`` with small-angle series."""
    phi = np.asarray(phi, dtype=float)
    th = np.linalg.norm(phi, axis=-1)
    small = th < 1e-6
    ts = np.where(small, 1.0, th)
    a = np.where(small, 1.0 - th**2 / 6.0, np.sin(ts) / ts)
    b = np.where(small, 0.5 - th**2 / 24.0, (1.0 - np.cos(ts)) / ts**2)
    K = skew(phi)
    eye = np.broadcast_to(np.eye(3), K.shape)
    return eye + a[..., None, None] * K + b[..., None, None] * (K @ K)


def so3_log(C: np.ndarray) -> np.ndarray:
    return quat_log(dcm_to_quat(C))


def rotation_angle(C1: np.ndarray, C2: np.ndarray) -> np.ndarray:
    """Angle [rad] of the relative rotation ``C1^T C2`` (robust near 0 and pi)."""
    R = np.swapaxes(np.asarray(C1), -1, -2) @ np.asarray(C2)
    return np.linalg.norm(so3_log(R), axis=-1)


def quat_angle(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    return np.linalg.norm(quat_log(quat_mul(quat_conj(q1), q2)), axis=-1)


# ----------------------------------------------------------------------------- heading/pitch/roll


def dcm_from_hpr(psi, theta, phi=0.0) -> np.ndarray:
    """``C_b^n`` for ENU nav / FRD body from heading (from North, clockwise), pitch, roll."""
    psi, theta, phi = np.broadcast_arrays(np.asarray(psi, float), np.asarray(theta, float),
                                          np.asarray(phi, float))
    sp, cp = np.sin(psi), np.cos(psi)
    st, ct = np.sin(theta), np.cos(theta)
    t = np.stack([sp * ct, cp * ct, st], axis=-1)
    r = np.stack([cp, -sp, np.zeros_like(sp)], axis=-1)
    d = np.cross(t, r)
    sr, cr = np.sin(phi)[..., None], np.cos(phi)[..., None]
    r2 = cr * r + sr * d
    d2 = -sr * r + cr * d
    return np.stack([t, r2, d2], axis=-1)


def hpr_from_dcm(C: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    C = np.asarray(C, dtype=float)
    t = C[..., :, 0]
    psi = np.arctan2(t[..., 0], t[..., 1])
    theta = np.arcsin(np.clip(t[..., 2], -1.0, 1.0))
    r0 = np.stack([np.cos(psi), -np.sin(psi), np.zeros_like(psi)], axis=-1)
    d0 = np.cross(t, r0)
    rb = C[..., :, 1]
    phi = np.arctan2(np.sum(rb * d0, axis=-1), np.sum(rb * r0, axis=-1))
    return psi, theta, phi


def wrap_angle(a):
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi


# ----------------------------------------------------------------------------- WGS-84 geodesy

WGS84_A = 6378137.0
WGS84_F = 1.0 / 298.257223563
WGS84_B = WGS84_A * (1.0 - WGS84_F)
WGS84_E2 = WGS84_F * (2.0 - WGS84_F)
WGS84_EP2 = WGS84_E2 / (1.0 - WGS84_E2)


def _N(lat):
    return WGS84_A / np.sqrt(1.0 - WGS84_E2 * np.sin(lat) ** 2)


def geodetic_to_ecef(lat, lon, h):
    """Radians, radians, metres -> ECEF metres (closed form)."""
    lat, lon, h = (np.asarray(x, dtype=float) for x in (lat, lon, h))
    N = _N(lat)
    x = (N + h) * np.cos(lat) * np.cos(lon)
    y = (N + h) * np.cos(lat) * np.sin(lon)
    z = (N * (1.0 - WGS84_E2) + h) * np.sin(lat)
    return np.stack([x, y, z], axis=-1)


def ecef_to_geodetic(ecef, max_iter: int = 5, tol: float = 1e-14):
    """Bowring's method iterated to convergence; height via the pole-stable formula."""
    ecef = np.asarray(ecef, dtype=float)
    X, Y, Z = ecef[..., 0], ecef[..., 1], ecef[..., 2]
    p = np.hypot(X, Y)
    lon = np.arctan2(Y, X)
    beta = np.arctan2(WGS84_A * Z, WGS84_B * p)
    lat = np.zeros_like(p)
    for _ in range(max_iter):
        lat_new = np.arctan2(Z + WGS84_EP2 * WGS84_B * np.sin(beta) ** 3,
                             p - WGS84_E2 * WGS84_A * np.cos(beta) ** 3)
        done = np.all(np.abs(lat_new - lat) < tol)
        lat = lat_new
        beta = np.arctan2((1.0 - WGS84_F) * np.sin(lat), np.cos(lat))
        if done:
            break
    h = p * np.cos(lat) + Z * np.sin(lat) - WGS84_A**2 / _N(lat)
    return lat, lon, h


def R_ecef_to_enu(lat, lon) -> np.ndarray:
    sl, cl = np.sin(lat), np.cos(lat)
    so, co = np.sin(lon), np.cos(lon)
    return np.array([[-so, co, 0.0],
                     [-sl * co, -sl * so, cl],
                     [cl * co, cl * so, sl]])


def wrap_lon_deg(lon):
    lon = (np.asarray(lon, dtype=float) + 180.0) % 360.0 - 180.0
    return np.where(lon == -180.0, 180.0, lon)


class LocalTangentPlane:
    """ENU frame anchored at ``(lat0, lon0, h0)`` (degrees, degrees, metres)."""

    def __init__(self, lat0_deg: float, lon0_deg: float, h0: float = 0.0):
        self.lat0_deg, self.lon0_deg, self.h0 = float(lat0_deg), float(lon0_deg), float(h0)
        self._lat0, self._lon0 = np.radians(self.lat0_deg), np.radians(self.lon0_deg)
        self.R = R_ecef_to_enu(self._lat0, self._lon0)
        self.ecef0 = geodetic_to_ecef(self._lat0, self._lon0, self.h0)

    def to_enu(self, lat_deg, lon_deg, h) -> np.ndarray:
        ecef = geodetic_to_ecef(np.radians(lat_deg), np.radians(lon_deg), h)
        return (ecef - self.ecef0) @ self.R.T

    def to_geodetic(self, enu) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        ecef = np.asarray(enu, dtype=float) @ self.R + self.ecef0
        lat, lon, h = ecef_to_geodetic(ecef)
        return np.degrees(lat), wrap_lon_deg(np.degrees(lon)), h

    def ellipse_polygon(self, center_enu, P_en, k: float, n: int = 64):
        """Lat/lon polygon of the k-sigma covariance ellipse around ``center_enu``."""
        pts = ellipse_points(P_en, k, n)
        enu = np.zeros((n, 3))
        enu[:, :2] = pts + np.asarray(center_enu, dtype=float)[:2]
        enu[:, 2] = float(np.asarray(center_enu)[2])
        lat, lon, _ = self.to_geodetic(enu)
        return np.stack([lat, lon], axis=-1)


def cov_enu_to_ellipse(P: np.ndarray, k: float = 1.0) -> tuple[float, float, float]:
    """Semi-major, semi-minor axes and orientation [rad, from East counter-clockwise].

    2-D probability content: k=1 -> 39.35 %, k=2 -> 86.47 %, k=2.4477 -> 95 %.
    """
    P = np.asarray(P, dtype=float)[:2, :2]
    if not np.allclose(P, P.T, atol=1e-12):
        raise ValueError("covariance is not symmetric")
    lam, V = np.linalg.eigh(P)
    if lam[0] < -1e-12:
        raise ValueError("covariance is not positive semi-definite")
    lam = np.clip(lam, 0.0, None)
    a, b = k * np.sqrt(lam[1]), k * np.sqrt(lam[0])
    ang = float(np.arctan2(V[1, 1], V[0, 1]))
    return float(a), float(b), ang


def ellipse_points(P: np.ndarray, k: float, n: int = 64) -> np.ndarray:
    a, b, ang = cov_enu_to_ellipse(P, k)
    t = np.linspace(0.0, 2 * np.pi, n, endpoint=False)
    R = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
    return (R @ np.stack([a * np.cos(t), b * np.sin(t)])).T


CHI2_2D_95_K = 2.447746830680816  # sqrt(chi2_2(0.95))
