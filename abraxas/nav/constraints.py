"""Vehicle kinematic constraints: stationary detection, ZUPT, ZARU and adaptive NHC (MATH.md §8)."""

from __future__ import annotations

from collections import deque

import numpy as np

from abraxas.config import ConstraintConfig
from abraxas.nav._so3 import skew3
from abraxas.nav.eskf import Eskf, UpdateResult

I3 = np.eye(3)


class StationaryDetector:
    LAUNCH_HOLD_S = 5.0
    REF_DELAY_S = 1.0  # the end of braking still decelerates ~0.1 m/s^2 when standstill is first detected

    """Causal hysteresis detector on the last ``window_s`` of IMU samples.

    still  : sigma(|f|) < s_on  and mean(|w|) < w_on  and GNSS (if fresh) does not report motion
    moving : sigma(|f|) > s_off or  mean(|w|) > w_off or  GNSS (if fresh) reports motion
             or |mean f (this tick) - f_ref| > a_exit, with f_ref the mean specific force from
             REF_DELAY_S after entry (launch detection).
             The norm |f| hardly changes when a car pulls away (a^2/2g); the vector rotates by a/g.
    After a launch exit, re-entry is blocked while mean f stays away from that standstill reference, until
    clear moving vibration (sigma > s_off) is seen or ``LAUNCH_HOLD_S`` passes. This stops slow,
    low-vibration launches from re-entering standstill.
    Enter after ``t_on`` of continuous "still"; exit after ``t_off`` of continuous "moving".
    """

    def __init__(self, cfg: ConstraintConfig, fs: float):
        self.cfg = cfg
        self.n_win = max(2, int(round(cfg.window_s * fs)))
        self.fs = fs
        self.fn: deque[float] = deque(maxlen=self.n_win)
        self.wn: deque[float] = deque(maxlen=self.n_win)
        self.stationary = False
        self.timer = 0.0
        self.sigma_f = np.nan
        self.mean_w = np.nan
        self.n_transitions = 0
        self._ref_sum = np.zeros(3)
        self._ref_n = 0
        self._block_ref: np.ndarray | None = None
        self._block_t = 0.0
        self._age = 0.0

    def update(self, f: np.ndarray, w: np.ndarray, gnss_speed: float | None = None) -> bool:
        """Feed the new samples of one tick (shape (n, 3)); returns the detector state after the tick."""
        self.fn.extend(np.linalg.norm(f, axis=1).tolist())
        self.wn.extend(np.linalg.norm(w, axis=1).tolist())
        if len(self.fn) < self.n_win:
            return self.stationary
        c = self.cfg
        self.sigma_f = float(np.std(self.fn))
        self.mean_w = float(np.mean(self.wn))
        gnss_moving = gnss_speed is not None and gnss_speed > c.gnss_speed_gate_mps
        dt = len(f) / self.fs
        f_now = f.mean(axis=0)
        if not self.stationary:
            still = self.sigma_f < c.s_on_mps2 and self.mean_w < c.w_on_rps and not gnss_moving
            if self._block_ref is not None:
                self._block_t += dt
                if self.sigma_f > c.s_off_mps2 or self._block_t >= self.LAUNCH_HOLD_S:
                    self._block_ref = None
                elif float(np.linalg.norm(f_now - self._block_ref)) > c.a_exit_mps2:
                    still = False
            self.timer = self.timer + dt if still else 0.0
            if self.timer >= c.t_on_s - 1e-9:
                self.stationary, self.timer = True, 0.0
                self.n_transitions += 1
                self._ref_sum, self._ref_n, self._age = np.zeros(3), 0, 0.0
        else:
            launch = self._ref_n > 0 and float(np.linalg.norm(f_now - self._ref_sum / self._ref_n)) > c.a_exit_mps2
            moving = self.sigma_f > c.s_off_mps2 or self.mean_w > c.w_off_rps or gnss_moving or launch
            self._age += dt
            if not moving and self._age >= self.REF_DELAY_S:
                self._ref_sum += f.sum(axis=0)
                self._ref_n += len(f)
            self.timer = self.timer + dt if moving else 0.0
            if self.timer >= c.t_off_s - 1e-9:
                self.stationary, self.timer = False, 0.0
                self.n_transitions += 1
                if launch and self._ref_n > 0:
                    self._block_ref, self._block_t = self._ref_sum / self._ref_n, 0.0
        return self.stationary


def zupt(eskf: Eskf, sigma: float, force: bool = False) -> UpdateResult:
    """Zero velocity: z = 0, h = v, H = [0 I 0 0 0].  ``force`` bypasses the gate once standstill is confirmed."""
    H = np.zeros((3, eskf.n))
    H[:, 3:6] = I3
    return eskf.update("zupt", -eskf.x.v, H, I3 * sigma ** 2, force=force)


def zaru(eskf: Eskf, w_mean: np.ndarray, sigma: float) -> UpdateResult:
    """Zero angular rate: the gyro then measures its bias, nu = w_mean - b_g, H = [0 0 0 0 +I]."""
    H = np.zeros((3, eskf.n))
    H[:, 12:15] = I3
    return eskf.update("zaru", np.asarray(w_mean) - eskf.x.bg, H, I3 * sigma ** 2)


def nhc_sigma_lat(cfg: ConstraintConfig, omega_z: float) -> float:
    if not cfg.nhc_adaptive:
        return cfg.nhc_sigma_lat0_mps
    return cfg.nhc_sigma_lat0_mps + cfg.nhc_k_omega * abs(omega_z)


def nhc_jacobian(C_dn: np.ndarray, v_n: np.ndarray, C_db: np.ndarray, n: int = 15) -> tuple[np.ndarray, np.ndarray]:
    """h(x) = (C_db C^T v)[1:3] and its error-state Jacobian (MATH.md §8)."""
    v_d = C_dn.T @ v_n
    H = np.zeros((3, n))
    H[:, 3:6] = C_db @ C_dn.T
    H[:, 6:9] = C_db @ skew3(v_d)
    return (C_db @ v_d)[1:3], H[1:3]


def body_velocity_jacobian(eskf: Eskf, C_db: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """v_b = C_db C^T v and its (3, n) error-state Jacobian, shared by NHC (rows y, z) and ML speed (row x).

    With mount-misalignment states the filter-owned mount replaces ``C_db`` and the mount columns are
    ∂v_b/∂ε = -[v̂_b×] (columns ε_y, ε_z).
    """
    has_mt = eskf.i_mt is not None and eskf.C_db is not None
    if has_mt:
        C_db = eskf.C_db
    v_d = eskf.C.T @ eskf.x.v
    H = np.zeros((3, eskf.n))
    H[:, 3:6] = C_db @ eskf.C.T
    H[:, 6:9] = C_db @ skew3(v_d)
    v_b = C_db @ v_d
    if has_mt:
        H[:, eskf.i_mt:eskf.i_mt + 2] = (-skew3(v_b))[:, 1:3]
    return v_b, H


def nhc(eskf: Eskf, C_db: np.ndarray, omega_z: float, cfg: ConstraintConfig) -> UpdateResult:
    """Lateral and vertical body velocity are zero; lateral noise grows with the yaw rate (sideslip).

    With mount-misalignment states the filter-owned mount is used: C_db_true = (I + [ε×]) Ĉ_db, so
    ∂v_b/∂ε = -[v̂_b×] (rows y, z; columns ε_y, ε_z).
    """
    v_b, Hb = body_velocity_jacobian(eskf, C_db)
    h, H = v_b[1:3], Hb[1:3]
    R = np.diag([nhc_sigma_lat(cfg, omega_z) ** 2, cfg.nhc_sigma_vert_mps ** 2])
    mode = "consider_biases" if cfg.nhc_protect_biases and abs(omega_z) > cfg.nhc_omega_protect_rps else "normal"
    return eskf.update("nhc", -h, H, R, mode=mode)
