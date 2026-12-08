"""Strapdown INS mechanization (MATH.md §6).

The navigation core runs in the IMU (phone device) frame ``d``: attitude ``q = q_d^n``, biases in ``d``.
One step:
    w_bar = (w_k + w_{k+1})/2 - b_g ;  q_{k+1} = normalize(q_k ⊗ Exp(w_bar dt))
    a_j   = C(q_j)(f_j - b_a) + g_n ;  v_{k+1} = v_k + (a_k + a_{k+1}) dt / 2
    p_{k+1} = p_k + (v_k + v_{k+1}) dt / 2
The attitude is propagated first so that ``a_{k+1}`` uses ``q_{k+1}``.
"""

from __future__ import annotations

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
