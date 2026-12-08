"""Allocation-light single-vector rotation helpers for the per-sample navigation loop.

Same conventions and formulas as :mod:`abraxas.frames` (MATH.md §2), specialised to 1-D inputs for speed.
"""

from __future__ import annotations

import math

import numpy as np

SMALL = 1e-8


def skew3(v) -> np.ndarray:
    return np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])


def qmul(p, q) -> np.ndarray:
    pw, px, py, pz = p
    qw, qx, qy, qz = q
    return np.array([pw * qw - px * qx - py * qy - pz * qz,
                     pw * qx + px * qw + py * qz - pz * qy,
                     pw * qy - px * qz + py * qw + pz * qx,
                     pw * qz + px * qy - py * qx + pz * qw])


def qexp(phi) -> np.ndarray:
    x, y, z = phi
    th2 = x * x + y * y + z * z
    th = math.sqrt(th2)
    if th < SMALL:
        w, k = 1.0 - th2 / 8.0, 0.5 - th2 / 48.0
    else:
        w, k = math.cos(0.5 * th), math.sin(0.5 * th) / th
    return np.array([w, k * x, k * y, k * z])


def qlog(q) -> np.ndarray:
    w, x, y, z = q
    if w < 0:
        w, x, y, z = -w, -x, -y, -z
    s = math.sqrt(x * x + y * y + z * z)
    if s < SMALL:
        k = 2.0 / w * (1.0 - s * s / (3.0 * w * w))
    else:
        k = 2.0 * math.atan2(s, w) / s
    return np.array([k * x, k * y, k * z])


def qnormalize(q) -> np.ndarray:
    return q / math.sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3])


def qconj(q) -> np.ndarray:
    return np.array([q[0], -q[1], -q[2], -q[3]])


def q2dcm(q) -> np.ndarray:
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
