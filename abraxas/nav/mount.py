"""Online phone-mount alignment C_d^b from gravity at stops and GNSS-correlated acceleration (MATH.md §8)."""

from __future__ import annotations

from collections import deque

import numpy as np

from abraxas.config import MountEstConfig
from abraxas.frames import rotation_angle


def nearest_rotation(M: np.ndarray) -> np.ndarray:
    U, _, Vt = np.linalg.svd(M)
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))])
    return U @ D @ Vt


class MountEstimator:
    """Causal estimator of ``C_d^b`` (rows = body FRD axes expressed in the device frame)."""

    MIN_STOP_S = 1.0

    def __init__(self, cfg: MountEstConfig, fs: float):
        self.cfg = cfg
        self.fs = fs
        self.reset()

    def reset(self) -> None:
        self.stop_dirs: list[np.ndarray] = []
        self._stop_sum = np.zeros(3)
        self._stop_n = 0
        self.S = np.zeros(3)  # sum a_long * f_mean
        self.E = 0.0  # sum a_long^2
        self.n_pairs = 0
        self._int_f = np.zeros(3)
        self._int_n = 0
        self._int_wmax = 0.0
        self._last_fix: tuple[float, float] | None = None
        self.C_db: np.ndarray | None = None
        self.history: deque[tuple[float, np.ndarray]] = deque()
        self.converged = False
        self.angle_change_deg = np.inf
        self.n_resets = getattr(self, "n_resets", 0)
        # aided refinement: forward = normalize(C^T v_n), down = C^T [0,0,-1] while GNSS-aided and straight
        self._ref_x = np.zeros(3)
        self._ref_z = np.zeros(3)
        self.n_refine = 0
        self.refined: np.ndarray | None = None

    @property
    def n_stops(self) -> int:
        return len(self.stop_dirs)

    @property
    def z_d(self) -> np.ndarray | None:
        if not self.stop_dirs:
            return None
        m = np.mean(self.stop_dirs, axis=0)
        return m / np.linalg.norm(m)

    @property
    def gravity_spread_deg(self) -> float:
        z = self.z_d
        if z is None or len(self.stop_dirs) < 2:
            return np.nan
        return float(np.degrees(np.max([np.arccos(np.clip(d @ z, -1, 1)) for d in self.stop_dirs])))

    # -------------------------------------------------------------- streaming inputs
    def add_imu(self, f: np.ndarray, w: np.ndarray, stationary: bool) -> None:
        if stationary:
            self._stop_sum += f.sum(axis=0)
            self._stop_n += len(f)
        else:
            self._close_stop()
        self._int_f += f.sum(axis=0)
        self._int_n += len(f)
        self._int_wmax = max(self._int_wmax, float(np.max(np.linalg.norm(w, axis=1))))

    def _close_stop(self) -> None:
        if self._stop_n >= self.MIN_STOP_S * self.fs:
            f = self._stop_sum / self._stop_n
            d = -f / np.linalg.norm(f)
            z = self.z_d
            if z is not None and np.degrees(np.arccos(np.clip(d @ z, -1, 1))) > self.cfg.remount_deg:
                self.n_resets += 1
                self.reset()
            self.stop_dirs.append(d)
        self._stop_sum = np.zeros(3)
        self._stop_n = 0

    def add_gnss_speed(self, t: float, speed: float) -> None:
        """Pair the GNSS speed change over the last fix interval with the mean IMU over the same interval."""
        if self._last_fix is not None and self._int_n > 0:
            t0, s0 = self._last_fix
            dtg = t - t0
            if 0.5 <= dtg <= 1.5 and self._int_wmax < self.cfg.omega_straight_rps and max(s0, speed) > 1.0:
                a_long = (speed - s0) / dtg
                self.S += a_long * (self._int_f / self._int_n)
                self.E += a_long * a_long
                self.n_pairs += 1
        self._last_fix = (t, speed)
        self._int_f = np.zeros(3)
        self._int_n = 0
        self._int_wmax = 0.0

    def gnss_gap(self) -> None:
        """A fix was missing: the next speed difference would span an outage, so drop the pairing."""
        self._last_fix = None
        self._int_f = np.zeros(3)
        self._int_n = 0
        self._int_wmax = 0.0

    def add_aided(self, C_dn: np.ndarray, v_n: np.ndarray, w_d: np.ndarray) -> None:
        """Refine the mount from the aided navigation solution (MATH.md §8).

        While GNSS-aided and driving straight, the vehicle velocity lies along body x, so x_b^d = C^T v / |v|.
        The vehicle's mean roll is zero, so z_b^d is the device-frame down direction orthogonalised against x.
        NHC is off in aided mode, so this does not read back a mount that NHC imposed.
        """
        sp = float(np.linalg.norm(v_n))
        if sp < self.cfg.refine_min_speed_mps or float(np.linalg.norm(w_d)) > self.cfg.omega_straight_rps:
            return
        self._ref_x += C_dn.T @ v_n / sp
        self._ref_z += C_dn.T @ np.array([0.0, 0.0, -1.0])
        self.n_refine += 1
        if self.n_refine >= self.cfg.refine_min_epochs:
            x = self._ref_x / np.linalg.norm(self._ref_x)
            z = self._ref_z - (self._ref_z @ x) * x
            z /= np.linalg.norm(z)
            self.refined = nearest_rotation(np.vstack([x, np.cross(z, x), z]))

    @property
    def best(self) -> tuple[np.ndarray | None, bool]:
        """Refined (aided) mount when available, else the gravity/acceleration estimate and its flag."""
        if self.refined is not None:
            return self.refined, True
        return self.C_db, self.converged

    # -------------------------------------------------------------- estimate
    def estimate(self, t: float) -> np.ndarray | None:
        z = self.z_d
        if z is None or self.n_pairs < 3:
            return self.C_db
        xs = self.S - (self.S @ z) * z
        nx = np.linalg.norm(xs)
        if nx < 1e-9:
            return self.C_db
        x = xs / nx
        y = np.cross(z, x)
        C = nearest_rotation(np.vstack([x, y, z]))
        self.C_db = C
        self.history.append((t, C))
        while self.history and self.history[0][0] < t - self.cfg.stable_window_s - 1.0:
            self.history.popleft()
        old = [c for (tt, c) in self.history if tt <= t - self.cfg.stable_window_s]
        self.angle_change_deg = float(np.degrees(rotation_angle(old[-1], C))) if old else np.inf
        self.converged = bool(self.E > self.cfg.min_excitation_mps2_sq and self.n_stops >= self.cfg.min_stops
                              and self.angle_change_deg < self.cfg.stable_deg)
        return C
