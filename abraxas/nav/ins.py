"""Strapdown INS mechanization (MATH.md §6).

The navigation core runs in the IMU (phone device) frame ``d``: attitude ``q = q_d^n``, biases in ``d``.
One step:
    w_bar = (w_k + w_{k+1})/2 - b_g ;  q_{k+1} = normalize(q_k ⊗ Exp(w_bar dt))
    a_j   = C(q_j)(f_j - b_a) + g_n ;  v_{k+1} = v_k + (a_k + a_{k+1}) dt / 2
    p_{k+1} = p_k + (v_k + v_{k+1}) dt / 2
The attitude is propagated first so that ``a_{k+1}`` uses ``q_{k+1}``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from abraxas.frames import G_N
from abraxas.nav._so3 import q2dcm, qexp, qmul, qnormalize


@dataclass
class NominalState:
    p: np.ndarray = field(default_factory=lambda: np.zeros(3))
    v: np.ndarray = field(default_factory=lambda: np.zeros(3))
    q: np.ndarray = field(default_factory=lambda: np.array([1.0, 0.0, 0.0, 0.0]))
    ba: np.ndarray = field(default_factory=lambda: np.zeros(3))
    bg: np.ndarray = field(default_factory=lambda: np.zeros(3))
    t: float = 0.0

    def copy(self) -> NominalState:
        return NominalState(self.p.copy(), self.v.copy(), self.q.copy(), self.ba.copy(), self.bg.copy(), self.t)

    @property
    def C(self) -> np.ndarray:
        return q2dcm(self.q)


class DtError(ValueError):
    pass


def ins_step(x: NominalState, f0, w0, f1, w1, dt: float, g: np.ndarray = G_N,
             C0: np.ndarray | None = None) -> tuple[NominalState, np.ndarray]:
    """Propagate ``x`` over ``dt`` with IMU samples at the start (f0, w0) and end (f1, w1) of the step.

    Returns the new state and its DCM (so the caller can reuse it as the next ``C0``).
    """
    if not dt > 0.0:
        raise DtError(f"dt must be positive, got {dt}")
    if C0 is None:
        C0 = q2dcm(x.q)
    w_bar = 0.5 * (w0 + w1) - x.bg
    q1 = qnormalize(qmul(x.q, qexp(w_bar * dt)))
    C1 = q2dcm(q1)
    a0 = C0 @ (f0 - x.ba) + g
    a1 = C1 @ (f1 - x.ba) + g
    v1 = x.v + 0.5 * (a0 + a1) * dt
    p1 = x.p + 0.5 * (x.v + v1) * dt
    return NominalState(p1, v1, q1, x.ba.copy(), x.bg.copy(), x.t + dt), C1


def rotate_device_to_body(f_d, w_d, C_db) -> tuple[np.ndarray, np.ndarray]:
    """Express device-frame IMU vectors in the body frame: ``x_b = C_d^b x_d``."""
    return np.asarray(f_d) @ np.asarray(C_db).T, np.asarray(w_d) @ np.asarray(C_db).T


def quats_to_dcms(q: np.ndarray) -> np.ndarray:
    """Vectorised Hamilton quaternion -> DCM for an (N, 4) array (same formula as ``q2dcm``)."""
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    C = np.empty((len(q), 3, 3))
    C[:, 0, 0] = 1 - 2 * (y * y + z * z)
    C[:, 0, 1] = 2 * (x * y - w * z)
    C[:, 0, 2] = 2 * (x * z + w * y)
    C[:, 1, 0] = 2 * (x * y + w * z)
    C[:, 1, 1] = 1 - 2 * (x * x + z * z)
    C[:, 1, 2] = 2 * (y * z - w * x)
    C[:, 2, 0] = 2 * (x * z - w * y)
    C[:, 2, 1] = 2 * (y * z + w * x)
    C[:, 2, 2] = 1 - 2 * (x * x + y * y)
    return C


@dataclass
class BlockHistory:
    q: np.ndarray  # (N+1, 4)
    v: np.ndarray  # (N+1, 3)
    p: np.ndarray  # (N+1, 3)


def propagate_block(x: NominalState, f: np.ndarray, w: np.ndarray, dt: float,
                    g: np.ndarray = G_N) -> tuple[NominalState, np.ndarray, BlockHistory]:
    """Apply ``ins_step`` over consecutive samples ``f[0..N], w[0..N]`` (N steps), vectorised.

    Returns the final state, the (N+1, 3, 3) DCM history (index 0 = start) and the per-sample q/v/p.
    Agrees with N calls of ``ins_step`` to floating-point rounding (test_ins09_block_equals_steps).
    """
    if not dt > 0.0:
        raise DtError(f"dt must be positive, got {dt}")
    n = len(f) - 1
    if n < 1:
        return x.copy(), quats_to_dcms(x.q[None, :]), BlockHistory(x.q[None, :], x.v[None, :], x.p[None, :])
    phi = (0.5 * (w[:-1] + w[1:]) - x.bg) * dt
    th2 = np.einsum("ij,ij->i", phi, phi)
    th = np.sqrt(th2)
    small = th < 1e-8
    safe = np.where(small, 1.0, th)
    dw = np.where(small, 1.0 - th2 / 8.0, np.cos(0.5 * th))
    dk = np.where(small, 0.5 - th2 / 48.0, np.sin(0.5 * th) / safe)
    dqx, dqy, dqz = (dk[:, None] * phi).T.tolist()
    dw = dw.tolist()
    qs = np.empty((n + 1, 4))
    qs[0] = x.q
    pw, px, py, pz = (float(c) for c in x.q)
    for k in range(n):
        qw, qx, qy, qz = dw[k], dqx[k], dqy[k], dqz[k]
        a = pw * qw - px * qx - py * qy - pz * qz
        b = pw * qx + px * qw + py * qz - pz * qy
        c = pw * qy - px * qz + py * qw + pz * qx
        d = pw * qz + px * qy - py * qx + pz * qw
        nrm = math.sqrt(a * a + b * b + c * c + d * d)
        pw, px, py, pz = a / nrm, b / nrm, c / nrm, d / nrm
        qs[k + 1] = (pw, px, py, pz)
    C = quats_to_dcms(qs)
    a_n = np.einsum("nij,nj->ni", C, f - x.ba) + g
    v = np.cumsum(np.vstack([x.v, 0.5 * (a_n[:-1] + a_n[1:]) * dt]), axis=0)
    p = np.cumsum(np.vstack([x.p, 0.5 * (v[:-1] + v[1:]) * dt]), axis=0)
    out = NominalState(p[-1].copy(), v[-1].copy(), qs[-1].copy(), x.ba.copy(), x.bg.copy(), x.t + n * dt)
    return out, C, BlockHistory(qs, v, p)
