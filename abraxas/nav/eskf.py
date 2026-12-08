"""15-state error-state Kalman filter (MATH.md §7).

Error state ``dx = [dp, dv, dtheta, dba, dbg]`` with local attitude error ``q = q_hat ⊗ Exp(dtheta)``.
Everything is expressed in the IMU (device) frame ``d``; the vehicle frame enters only through the
mount estimate used by constraints.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

import numpy as np
import scipy.linalg
from scipy.stats import chi2

from abraxas.config import EskfConfig
from abraxas.frames import G_N
from abraxas.nav._so3 import q2dcm, qexp, qmul, qnormalize, skew3
from abraxas.nav.ins import NominalState, ins_step

I3 = np.eye(3)
I15 = np.eye(15)
_CHI2: dict[tuple[float, int], float] = {}


def chi2_threshold(prob: float, dof: int) -> float:
    key = (float(prob), int(dof))
    if key not in _CHI2:
        _CHI2[key] = float(chi2.ppf(prob, dof))
    return _CHI2[key]


@dataclass
class UpdateResult:
    name: str
    t: float
    m: int
    nis: float
    threshold: float
    accepted: bool
    decision: str
    dx: np.ndarray | None = None


def error_jacobian_F(C: np.ndarray, f_hat: np.ndarray, w_hat: np.ndarray, tau_a: float, tau_g: float) -> np.ndarray:
    F = np.zeros((15, 15))
    F[0:3, 3:6] = I3
    F[3:6, 6:9] = -C @ skew3(f_hat)
    F[3:6, 9:12] = -C
    F[6:9, 6:9] = -skew3(w_hat)
    F[6:9, 12:15] = -I3
    # Bias errors are a random walk (MATH.md §7); tau_a/tau_g only set the driving PSD in Qc.
    del tau_a, tau_g
    return F


def noise_G(C: np.ndarray) -> np.ndarray:
    G = np.zeros((15, 12))
    G[3:6, 0:3] = -C
    G[6:9, 3:6] = -I3
    G[9:12, 6:9] = I3
    G[12:15, 9:12] = I3
    return G


def process_noise_Qc(cfg: EskfConfig) -> np.ndarray:
    return np.diag(np.r_[np.full(3, cfg.q_accel_inflation * cfg.accel_vrw_mps2_per_rthz ** 2),
                         np.full(3, cfg.q_gyro_inflation * cfg.gyro_arw_rps_per_rthz ** 2),
                         np.full(3, 2 * cfg.accel_bias_gm_sigma_mps2 ** 2 / cfg.accel_bias_tau_s),
                         np.full(3, 2 * cfg.gyro_bias_gm_sigma_rps ** 2 / cfg.gyro_bias_tau_s)])


def discretize_van_loan(F: np.ndarray, G: np.ndarray, Qc: np.ndarray, dt: float) -> tuple[np.ndarray, np.ndarray]:
    n = F.shape[0]
    A = np.zeros((2 * n, 2 * n))
    A[:n, :n] = -F
    A[:n, n:] = G @ Qc @ G.T
    A[n:, n:] = F.T
    B = scipy.linalg.expm(A * dt)
    Phi = B[n:, n:].T
    Qd = Phi @ B[:n, n:]
    return Phi, 0.5 * (Qd + Qd.T)


def discretize_taylor(F: np.ndarray, G: np.ndarray, Qc: np.ndarray, dt: float) -> tuple[np.ndarray, np.ndarray]:
    Fdt = F * dt
    Phi = np.eye(F.shape[0]) + Fdt + 0.5 * (Fdt @ Fdt)
    GQG = G @ Qc @ G.T
    Qd = 0.5 * (Phi @ GQG @ Phi.T + GQG) * dt
    return Phi, Qd


class Eskf:
    def __init__(self, cfg: EskfConfig, x0: NominalState, P0: np.ndarray, g: np.ndarray = G_N):
        self.cfg = cfg
        self.x = x0.copy()
        self.P = np.array(P0, dtype=float)
        self.g = g
        self.C = q2dcm(self.x.q)
        self.Qc = process_noise_Qc(cfg)
        # G Qc G^T is diagonal and attitude-independent because the accel noise is isotropic.
        self._gqg_diag = np.r_[np.full(3, 0.0), np.full(3, self.Qc[0, 0]), np.full(3, self.Qc[3, 3]),
                               np.full(3, self.Qc[6, 6]), np.full(3, self.Qc[9, 9])]
        self.nis_log: deque[UpdateResult] = deque(maxlen=20000)
        self.consecutive_rejects: dict[str, int] = {}
        self.n_predict = 0

    @staticmethod
    def default_P0(cfg: EskfConfig) -> np.ndarray:
        d = np.r_[np.full(3, cfg.init_pos_sigma_m ** 2), np.full(3, cfg.init_vel_sigma_mps ** 2),
                  np.radians([cfg.init_rollpitch_sigma_deg, cfg.init_rollpitch_sigma_deg, cfg.init_yaw_sigma_deg]) ** 2,
                  np.full(3, cfg.init_accel_bias_sigma_mps2 ** 2), np.full(3, cfg.init_gyro_bias_sigma_rps ** 2)]
        return np.diag(d)

    # ------------------------------------------------------------------ propagation
    def F_matrix(self, f0, w0, f1, w1) -> np.ndarray:
        f_hat = 0.5 * (f0 + f1) - self.x.ba
        w_hat = 0.5 * (w0 + w1) - self.x.bg
        return error_jacobian_F(self.C, f_hat, w_hat, self.cfg.accel_bias_tau_s, self.cfg.gyro_bias_tau_s)

    def predict(self, f0, w0, f1, w1, dt: float) -> None:
        F = self.F_matrix(f0, w0, f1, w1)
        if self.cfg.discretization == "van_loan":
            Phi, Qd = discretize_van_loan(F, noise_G(self.C), self.Qc, dt)
        else:
            Fdt = F * dt
            Phi = I15 + Fdt + 0.5 * (Fdt @ Fdt)
            Qd = 0.5 * ((Phi * self._gqg_diag) @ Phi.T + np.diag(self._gqg_diag)) * dt
        self.P = Phi @ self.P @ Phi.T + Qd
        self.P = 0.5 * (self.P + self.P.T)
        self.x, self.C = ins_step(self.x, f0, w0, f1, w1, dt, self.g, self.C)
        self.n_predict += 1

    # ------------------------------------------------------------------ update
    def update(self, name: str, nu: np.ndarray, H: np.ndarray, R: np.ndarray, gate_prob: float | None = None,
               mode: str = "normal", force: bool = False) -> UpdateResult:
        nu = np.atleast_1d(np.asarray(nu, dtype=float))
        H = np.atleast_2d(H)
        R = np.atleast_2d(R)
        m = nu.shape[0]
        PHt = self.P @ H.T
        S = H @ PHt + R
        S = 0.5 * (S + S.T)
        try:
            Lc = np.linalg.cholesky(S)
        except np.linalg.LinAlgError as exc:
            raise np.linalg.LinAlgError(f"{name}: innovation covariance not SPD: {np.linalg.eigvalsh(S)}") from exc
        y = np.linalg.solve(Lc, nu)
        nis = float(y @ y)
        prob = self.cfg.gate_prob if gate_prob is None else gate_prob
        thr = chi2_threshold(prob, m)
        if nis > thr and not force:
            self.consecutive_rejects[name] = self.consecutive_rejects.get(name, 0) + 1
            res = UpdateResult(name, self.x.t, m, nis, thr, False, "reject")
            self.nis_log.append(res)
            return res
        self.consecutive_rejects[name] = 0
        K = np.linalg.solve(Lc.T, np.linalg.solve(Lc, PHt.T)).T  # P H^T S^-1
        if mode == "consider_biases":
            K[9:15, :] = 0.0
        dx = K @ nu
        IKH = I15 - K @ H
        self.P = IKH @ self.P @ IKH.T + K @ R @ K.T
        self.P = 0.5 * (self.P + self.P.T)
        self.inject(dx)
        res = UpdateResult(name, self.x.t, m, nis, thr, True, "accept", dx)
        self.nis_log.append(res)
        return res

    def inject(self, dx: np.ndarray) -> None:
        x = self.x
        x.p = x.p + dx[0:3]
        x.v = x.v + dx[3:6]
        dth = dx[6:9]
        x.q = qnormalize(qmul(x.q, qexp(dth)))
        x.ba = x.ba + dx[9:12]
        x.bg = x.bg + dx[12:15]
        self.C = q2dcm(x.q)
        if math.sqrt(dth @ dth) > 0.0:
            Gm = I3 - 0.5 * skew3(dth)
            P = self.P
            P[6:9, :] = Gm @ P[6:9, :]
            P[:, 6:9] = P[:, 6:9] @ Gm.T
            self.P = 0.5 * (P + P.T)

    # ------------------------------------------------------------------ GNSS
    def gnss_position(self, p_meas: np.ndarray, sigma_h: float, sigma_v: float, r_scale: float = 1.0,
                      force: bool = False) -> UpdateResult:
        H = np.zeros((3, 15))
        H[:, 0:3] = I3
        R = np.diag([sigma_h ** 2, sigma_h ** 2, sigma_v ** 2]) * r_scale
        return self.update("gnss_pos", p_meas - self.x.p, H, R, force=force)

    def gnss_velocity_h(self, v_en: np.ndarray, sigma: float, r_scale: float = 1.0) -> UpdateResult:
        H = np.zeros((2, 15))
        H[0, 3] = 1.0
        H[1, 4] = 1.0
        return self.update("gnss_vel", v_en - self.x.v[:2], H, np.eye(2) * sigma ** 2 * r_scale)

    def reset_position(self, p: np.ndarray, sigma_h: float, sigma_v: float, v: np.ndarray | None = None,
                       sigma_v_vel: float = 1.0) -> None:
        """Hard re-initialisation of position (and optionally velocity) with honest covariance."""
        self.x.p = np.array(p, dtype=float)
        self.P[0:3, :] = 0.0
        self.P[:, 0:3] = 0.0
        self.P[0:3, 0:3] = np.diag([sigma_h ** 2, sigma_h ** 2, sigma_v ** 2])
        if v is not None:
            self.x.v = np.array(v, dtype=float)
            self.P[3:6, :] = 0.0
            self.P[:, 3:6] = 0.0
            self.P[3:6, 3:6] = np.eye(3) * sigma_v_vel ** 2
