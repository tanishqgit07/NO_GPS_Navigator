"""Ideal sensor physics and MEMS / phone-GNSS error models (MATH.md §5).

Ideal:   f_b = C_b^n^T (a_n - g_n),  omega_b from the analytic trajectory,
         f_d = C_d^b^T f_b,           omega_d = C_d^b^T omega_b   (rigid mount, no lever arm).
Errors:  f~_d = (I + S_a) f_d + b_on + b_GM(t) + C_d^b^T vib_b(t) + n   (same form for the gyro).

Default noise values are representative consumer-grade orders of magnitude, not a datasheet.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import lfilter

from abraxas.config import GnssNoiseConfig, ImuNoiseConfig, MountConfig
from abraxas.frames import C_D2B_NOMINAL, G_N, LocalTangentPlane, quat_normalize, quat_to_dcm, so3_exp
from abraxas.sim.trajectory import Trajectory, TruthState

ACC68_PER_SIGMA = 1.5096  # 68 % radius of a circular 2-D Gaussian, in units of the per-axis sigma


# --------------------------------------------------------------------------- mount


def sample_mount(rng: np.random.Generator, cfg: MountConfig) -> np.ndarray:
    """Seeded device->body rotation ``C_d^b``."""
    if cfg.mode == "nominal":
        return C_D2B_NOMINAL.copy()
    if cfg.mode == "nominal_perturbed":
        d = np.radians(rng.uniform(-cfg.perturb_deg, cfg.perturb_deg, 3))
        R = so3_exp(np.array([0, 0, d[2]])) @ so3_exp(np.array([0, d[1], 0])) @ so3_exp(np.array([d[0], 0, 0]))
        return R @ C_D2B_NOMINAL
    if cfg.mode == "random_full":
        return quat_to_dcm(quat_normalize(rng.standard_normal(4)))
    raise ValueError(f"unknown mount mode {cfg.mode!r}")


# --------------------------------------------------------------------------- ideal physics


def ideal_body(truth: TruthState) -> tuple[np.ndarray, np.ndarray]:
    f_b = np.einsum("nji,nj->ni", truth.C_bn, truth.a - G_N)
    return f_b, truth.omega_b.copy()


class IdealImu:
    """Noise-free device-frame IMU as a continuous function of time."""

    def __init__(self, traj: Trajectory, C_db: np.ndarray):
        self.traj, self.C_db = traj, np.asarray(C_db, dtype=float)

    def body(self, t):
        return ideal_body(self.traj.truth(t))

    def at(self, t):
        f_b, w_b = self.body(t)
        return f_b @ self.C_db, w_b @ self.C_db  # row-vector form of C_d^b^T x

    sample = at


# --------------------------------------------------------------------------- noise processes


def gauss_markov(rng: np.random.Generator, n: int, sigma, tau: float, dt: float, dims: int = 3) -> np.ndarray:
    """Exact discrete first-order Gauss-Markov: b_{k+1} = phi b_k + w_k, Var(w) = sigma^2 (1 - phi^2)."""
    sigma = np.broadcast_to(np.asarray(sigma, dtype=float), (dims,))
    if np.any(sigma < 0) or tau <= 0:
        raise ValueError("sigma must be >= 0 and tau > 0")
    phi = np.exp(-dt / tau)
    b0 = rng.standard_normal(dims) * sigma
    w = rng.standard_normal((n - 1, dims)) * sigma * np.sqrt(1.0 - phi * phi)
    if n == 1:
        return b0[None, :]
    rest, _ = lfilter([1.0], [1.0, -phi], w, axis=0, zi=(phi * b0)[None, :])
    return np.vstack([b0[None, :], rest])


def ar2_bandpass(rng: np.random.Generator, n: int, f0: float, fs: float, r: float = 0.9, dims: int = 3,
                 burn: int = 400) -> np.ndarray:
    """Unit-variance AR(2) resonator centred on f0 (road roughness)."""
    a1 = 2 * r * np.cos(2 * np.pi * f0 / fs)
    a2 = -r * r
    e = rng.standard_normal((n + burn, dims))
    y = lfilter([1.0], [1.0, -a1, -a2], e, axis=0)[burn:]
    var = (1 - a2) / ((1 + a2) * ((1 - a2) ** 2 - a1 * a1))
    return y / np.sqrt(var)


@dataclass
class ImuSamples:
    t: np.ndarray
    f_d: np.ndarray
    w_d: np.ndarray
    ba_d: np.ndarray      # total accel bias (turn-on + GM) in the device frame
    bg_d: np.ndarray
    S_a: np.ndarray
    S_g: np.ndarray


def engine_rpm(v: np.ndarray, cfg: ImuNoiseConfig) -> tuple[np.ndarray, np.ndarray]:
    """Engine speed [rpm] and gear (1-based) along a speed profile: shift up above ``upshift_rpm``, down below
    ``downshift_rpm``; the clutch slips (idle) below ``clutch_speed_mps``."""
    k_rpm = np.array(cfg.gear_ratios) * cfg.final_drive * 60.0 / (2.0 * np.pi * cfg.wheel_radius_m)  # rpm per m/s
    n_g = len(k_rpm)
    rpm = np.empty(len(v))
    gear = np.empty(len(v), dtype=np.int8)
    g = 0
    for i, vi in enumerate(np.abs(v)):
        r = vi * k_rpm[g]
        while g < n_g - 1 and r > cfg.upshift_rpm:
            g += 1
            r = vi * k_rpm[g]
        while g > 0 and r < cfg.downshift_rpm:
            g -= 1
            r = vi * k_rpm[g]
        if vi < cfg.clutch_speed_mps:
            g, r = 0, cfg.engine_idle_rpm
        rpm[i] = max(r, cfg.engine_idle_rpm)
        gear[i] = g + 1
    return rpm, gear


def imu_lowpass_gain(f_hz: np.ndarray, cfg: ImuNoiseConfig) -> np.ndarray:
    """Magnitude of the IMU's 2nd-order anti-alias filter (applied before sampling, so lines above it alias)."""
    return 1.0 / np.sqrt(1.0 + (np.asarray(f_hz) / cfg.imu_lpf_hz) ** 4)


def generate_imu(t: np.ndarray, truth: TruthState, C_db: np.ndarray, cfg: ImuNoiseConfig,
                 rng: np.random.Generator) -> ImuSamples:
    """Measured device-frame IMU on the grid ``t`` (uniform spacing)."""
    from abraxas.config import streams

    n = len(t)
    dt = float(t[1] - t[0])
    fs = 1.0 / dt
    st = streams(rng, ("accel.white", "gyro.white", "accel.bias", "gyro.bias", "accel.scale", "gyro.scale",
                       "vib.road", "vib.wheel", "vib.engine", "vib.gyro"))
    f_b, w_b = ideal_body(truth)
    f_d, w_d = f_b @ C_db, w_b @ C_db
    ba = np.zeros((n, 3))
    bg = np.zeros((n, 3))
    S_a = np.zeros(3)
    S_g = np.zeros(3)
    if cfg.enable_bias:
        ba = st["accel.bias"].standard_normal(3) * cfg.accel_turn_on_sigma_mps2 + gauss_markov(
            st["accel.bias"], n, cfg.accel_bias_gm_sigma_mps2, cfg.accel_bias_tau_s, dt)
        bg = st["gyro.bias"].standard_normal(3) * cfg.gyro_turn_on_sigma_rps + gauss_markov(
            st["gyro.bias"], n, cfg.gyro_bias_gm_sigma_rps, cfg.gyro_bias_tau_s, dt)
    if cfg.enable_scale:
        S_a = st["accel.scale"].standard_normal(3) * cfg.accel_scale_sigma
        S_g = st["gyro.scale"].standard_normal(3) * cfg.gyro_scale_sigma
    fm = f_d * (1.0 + S_a) + ba
    wm = w_d * (1.0 + S_g) + bg
    if cfg.enable_vibration:
        v = np.abs(truth.speed)
        road = ar2_bandpass(st["vib.road"], n, 12.0, fs) * np.array([0.3, 0.3, 1.0])
        # Road roughness: saturating low-speed floor plus a speed-proportional term (MATH.md §5).
        road_amp = (cfg.road_vib_floor_mps2 * (1.0 - np.exp(-v / cfg.road_vib_onset_mps))
                    + cfg.road_vib_gain_mps2_per_mps * v)
        vib_b = road_amp[:, None] * road
        alpha = truth.s / cfg.wheel_radius_m
        ph = st["vib.wheel"].uniform(0, 2 * np.pi, 3)
        for k in (1, 2, 3):
            fk = k * v / (2 * np.pi * cfg.wheel_radius_m)
            taper = np.clip((0.45 * fs - fk) / (0.05 * fs), 0.0, 1.0)
            amp = cfg.wheel_vib_gain_mps2_per_mps * v / k * taper
            vib_b += (amp * np.sin(k * alpha + ph[k - 1]))[:, None] * np.array([0.5, 0.2, 1.0])
        rpm, _ = engine_rpm(v, cfg)
        fe = rpm * cfg.engine_cylinders / 120.0  # firing frequency of a 4-stroke engine
        phase = 2 * np.pi * np.cumsum(fe) * dt + st["vib.engine"].uniform(0, 2 * np.pi)  # sampled: folds if > fs/2
        mount_gain = st["vib.engine"].uniform(0.5, 1.5)  # vehicle- and mount-specific coupling
        e_amp = cfg.engine_idle_amp_mps2 * mount_gain * np.sqrt(rpm / cfg.engine_idle_rpm) * imu_lowpass_gain(fe, cfg)
        edir = np.array([0.4, 0.3, 1.0]) / np.linalg.norm([0.4, 0.3, 1.0])
        vib_b += (e_amp * np.sin(phase))[:, None] * edir
        gvib = ar2_bandpass(st["vib.gyro"], n, 12.0, fs) * cfg.gyro_vib_gain_rps_per_mps * v[:, None]
        fm = fm + vib_b @ C_db
        wm = wm + gvib @ C_db
    if cfg.enable_white:
        fm = fm + st["accel.white"].standard_normal((n, 3)) * cfg.accel_vrw_mps2_per_rthz / np.sqrt(dt)
        wm = wm + st["gyro.white"].standard_normal((n, 3)) * cfg.gyro_arw_rps_per_rthz / np.sqrt(dt)
    return ImuSamples(t=t, f_d=fm, w_d=wm, ba_d=ba, bg_d=bg, S_a=S_a, S_g=S_g)


# --------------------------------------------------------------------------- GNSS


@dataclass
class GnssSamples:
    t: np.ndarray
    lat: np.ndarray
    lon: np.ndarray
    h: np.ndarray
    acc_h: np.ndarray       # reported 68 % horizontal radius [m]
    acc_v: np.ndarray
    speed: np.ndarray       # horizontal speed [m/s]
    course: np.ndarray      # degrees clockwise from North, NaN when slow
    p_true: np.ndarray      # ENU truth at fix time (evaluation only)
    err_enu: np.ndarray     # applied position error (evaluation only)
    state: np.ndarray       # GnssState code at fix time


def generate_gnss(t_all: np.ndarray, truth: TruthState, ltp: LocalTangentPlane, factor: np.ndarray,
                  available: np.ndarray, degraded: np.ndarray, state: np.ndarray, cfg: GnssNoiseConfig,
                  rng: np.random.Generator) -> GnssSamples:
    """Phone-like fixes on the 1 Hz grid ``t_all``; unavailable epochs are removed (not NaN-filled)."""
    from abraxas.config import streams

    st = streams(rng, ("gm", "white", "vel", "acc", "multipath"))
    n = len(t_all)
    dt = float(t_all[1] - t_all[0]) if n > 1 else 1.0
    sig_gm = np.array([cfg.pos_gm_sigma_h_m, cfg.pos_gm_sigma_h_m, cfg.pos_gm_sigma_v_m])
    sig_w = np.array([cfg.pos_white_sigma_h_m, cfg.pos_white_sigma_h_m, cfg.pos_white_sigma_v_m])
    gm = gauss_markov(st["gm"], n, sig_gm, cfg.pos_gm_tau_s, dt)
    fac = factor * np.where(degraded, cfg.degraded_factor, 1.0)
    white = st["white"].standard_normal((n, 3)) * sig_w * fac[:, None]
    mp = np.zeros((n, 3))
    if np.any(degraded):
        m = st["multipath"]
        T_deg = float(np.sum(degraded)) * dt
        k = m.poisson(cfg.multipath_rate_per_s * T_deg)
        idx_deg = np.flatnonzero(degraded)
        for _ in range(k):
            i0 = idx_deg[int(m.integers(0, len(idx_deg)))]
            amp = m.uniform(*cfg.multipath_amp_m)
            tau = m.uniform(*cfg.multipath_decay_s)
            ang = m.uniform(0, 2 * np.pi)
            dtt = t_all - t_all[i0]
            prof = np.where(dtt >= 0, np.exp(-np.clip(dtt, 0, None) / tau), 0.0) * degraded
            mp[:, 0] += amp * np.sin(ang) * prof
            mp[:, 1] += amp * np.cos(ang) * prof
    if not cfg.enable:
        gm[:] = 0.0
        white[:] = 0.0
        mp[:] = 0.0
    err = gm + white + mp
    sig_h = np.sqrt(sig_gm[0] ** 2 + (sig_w[0] * fac) ** 2)
    sig_v = np.sqrt(sig_gm[2] ** 2 + (sig_w[2] * fac) ** 2)
    ln = np.exp(st["acc"].standard_normal((n, 2)) * cfg.accuracy_lognormal_sigma)
    acc_h = ACC68_PER_SIGMA * sig_h * ln[:, 0]
    acc_v = sig_v * ln[:, 1]
    vel_noise = st["vel"].standard_normal((n, 3)) * cfg.vel_sigma_mps * fac[:, None]
    vel = truth.v + (vel_noise if cfg.enable else 0.0)
    speed = np.hypot(vel[:, 0], vel[:, 1])
    course = np.where(speed > 0.5, np.degrees(np.arctan2(vel[:, 0], vel[:, 1])) % 360.0, np.nan)
    p_meas = truth.p + err
    lat, lon, h = ltp.to_geodetic(p_meas)
    keep = available
    return GnssSamples(t=t_all[keep], lat=lat[keep], lon=lon[keep], h=h[keep], acc_h=acc_h[keep], acc_v=acc_v[keep],
                       speed=speed[keep], course=course[keep], p_true=truth.p[keep], err_enu=err[keep],
                       state=state[keep])
