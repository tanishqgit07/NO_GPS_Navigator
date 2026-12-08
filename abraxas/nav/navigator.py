"""Causal INS/GNSS navigator: alignment, ESKF, GNSS updates, ZUPT/ZARU/NHC and online mount (MATH.md §6–§8).

The navigator consumes only what a phone provides (device-frame IMU, GNSS fixes with reported accuracy) and
never looks at simulator truth, outage schedules or future samples. ``hooks`` let the fusion layer (Phase 4)
add pseudo-measurements at every 10 Hz tick.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import IntEnum

import numpy as np
from scipy.stats import chi2

from abraxas.config import AbraxasConfig, default_config
from abraxas.frames import C_D2B_NOMINAL, dcm_to_quat, quat_to_dcm
from abraxas.nav._so3 import qconj, qlog, qmul
from abraxas.nav.constraints import StationaryDetector, nhc, zaru, zupt
from abraxas.nav.eskf import Eskf
from abraxas.nav.ins import NominalState, propagate_block
from abraxas.nav.mount import MountEstimator

ACC68 = 1.5096  # 68 % horizontal radius per unit per-axis sigma (2-D Gaussian)


NIS3_BOUNDS = (float(chi2.ppf(0.025, 3)), float(chi2.ppf(0.975, 3)))  # two-sided 95 % for one 3-D fix


class NavMode(IntEnum):
    INIT = 0  # levelling / heading alignment, output is GNSS-only
    AIDED = 1  # GNSS accepted within t_aid
    DR = 2  # dead reckoning, GNSS-DENIED (no accepted GNSS for > t_aid)
    RECOVERING = 3  # fixes are back after DR; GNSS R is scheduled down until the exit test passes


@dataclass
class GnssFix:
    t: float
    p: np.ndarray  # ENU
    acc_h: float
    acc_v: float
    speed: float
    course_deg: float


@dataclass
class NavOptions:
    zupt: bool = True
    zaru: bool = True
    nhc: bool = True
    mount: str = "estimate"  # "estimate" | "nominal" | "true" (oracle, ablation only)
    gnss_velocity: bool = True
    features: bool = False  # keep a causal ML feature extractor fed with every IMU sample
    estimate_biases: bool = True  # False (ablation R0): IMU biases are never estimated, raw MEMS drift
    gnss_aiding: bool = True  # False: GNSS only aligns the filter, never updates it (diagnostic)


@dataclass
class NavLog:
    t: list = field(default_factory=list)
    p: list = field(default_factory=list)
    v: list = field(default_factory=list)
    q: list = field(default_factory=list)
    P_pos: list = field(default_factory=list)
    P_diag: list = field(default_factory=list)
    mode: list = field(default_factory=list)
    stationary: list = field(default_factory=list)
    nhc_on: list = field(default_factory=list)
    mount_ok: list = field(default_factory=list)
    ba: list = field(default_factory=list)
    bg: list = field(default_factory=list)
    t_full: list = field(default_factory=list)
    P_full: list = field(default_factory=list)
    x_full: list = field(default_factory=list)  # (p, v, q, ba, bg) flattened at the full-P epochs
    updates: list = field(default_factory=list)  # (t, name, nis, m, accepted)

    def arrays(self) -> dict[str, np.ndarray]:
        out = {}
        for k, v in self.__dict__.items():
            if k == "updates":
                continue
            out[k] = np.array(v)
        u = self.updates
        out["upd_t"] = np.array([x[0] for x in u], dtype=float)
        out["upd_name"] = np.array([x[1] for x in u], dtype="U12")
        out["upd_nis"] = np.array([x[2] for x in u], dtype=float)
        out["upd_m"] = np.array([x[3] for x in u], dtype=int)
        out["upd_ok"] = np.array([x[4] for x in u], dtype=bool)
        return out


def gnss_sigmas(cfg, acc_h: float, acc_v: float) -> tuple[float, float]:
    """Per-axis sigmas from the reported 68 % accuracies (inflated by ``gnss_acc_k``, floored)."""
    sh = max(cfg.gnss_sigma_floor_m, cfg.gnss_acc_k * acc_h / ACC68)
    sv = cfg.gnss_acc_k * acc_v if np.isfinite(acc_v) and acc_v > 0 else cfg.gnss_vsigma_ratio * sh
    return sh, max(cfg.gnss_sigma_floor_m, sv)


def split_gnss_sigma(cfg, s: float) -> tuple[float, float]:
    """Split a total sigma into (time-correlated, white) parts when GNSS-error states are used."""
    if not cfg.gnss_bias_states:
        return 0.0, s
    fr = cfg.gnss_bias_frac
    return fr * s, max(cfg.gnss_white_floor_m, s * math.sqrt(1.0 - fr * fr))


def course_to_ven(speed: float, course_deg: float) -> np.ndarray:
    c = math.radians(course_deg)
    return np.array([speed * math.sin(c), speed * math.cos(c)])


def level_quaternion(f_mean: np.ndarray) -> np.ndarray:
    """A q_d^n' that maps the measured specific force to +Up (yaw arbitrary)."""
    u = f_mean / np.linalg.norm(f_mean)
    ez = np.array([0.0, 0.0, 1.0])
    c = float(u @ ez)
    axis = np.cross(u, ez)
    s = np.linalg.norm(axis)
    if s < 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0]) if c > 0 else np.array([0.0, 1.0, 0.0, 0.0])
    ang = math.atan2(s, c)
    a = axis / s * math.sin(0.5 * ang)
    return np.array([math.cos(0.5 * ang), *a])


class HeadingAligner:
    """In-motion heading alignment without mount knowledge.

    In a levelled frame n' (unknown yaw), the mean horizontal specific force over each GNSS interval equals the
    horizontal acceleration, which GNSS velocity differences measure in n. The rotation about Up that best maps
    one onto the other is alpha = atan2(sum (f' x a)_z, sum f'.a).
    """

    def __init__(self, min_energy: float = 8.0, min_pairs: int = 6):
        self.sc = self.sd = self.E = self.F = 0.0
        self.pairs: list[tuple[np.ndarray, np.ndarray]] = []
        self.min_energy, self.min_pairs = min_energy, min_pairs

    def add(self, f_h: np.ndarray, a_h: np.ndarray) -> None:
        self.sc += f_h[0] * a_h[1] - f_h[1] * a_h[0]
        self.sd += f_h @ a_h
        self.E += a_h @ a_h
        self.F += f_h @ f_h
        self.pairs.append((f_h, a_h))

    def ready(self) -> bool:
        return len(self.pairs) >= self.min_pairs and self.E >= self.min_energy and self.F >= self.min_energy

    def solve(self) -> tuple[float, float]:
        alpha = math.atan2(self.sc, self.sd)
        c, s = math.cos(alpha), math.sin(alpha)
        R = np.array([[c, -s], [s, c]])
        res = np.array([a - R @ f for f, a in self.pairs])
        sig_r = math.sqrt(np.sum(res ** 2) / max(1, 2 * len(self.pairs) - 1))
        sig_alpha = sig_r / math.sqrt(self.F)
        return alpha, sig_alpha


class Navigator:
    def __init__(self, cfg: AbraxasConfig | None = None, opts: NavOptions | None = None, fs: float | None = None,
                 C_db_true: np.ndarray | None = None, hooks=None, log_full_every: int = 10):
        self.cfg = cfg or default_config()
        self.opts = opts or NavOptions()
        self.fs = fs or self.cfg.sim.imu_rate_hz
        self.dt = 1.0 / self.fs
        self.det = StationaryDetector(self.cfg.constraints, self.fs)
        self.mount = MountEstimator(self.cfg.mount_est, self.fs)
        self.C_db_true = C_db_true
        self.hooks = list(hooks or [])
        self.log = NavLog()
        self.log_full_every = log_full_every
        self.mode = NavMode.INIT
        self.eskf: Eskf | None = None
        # alignment state
        self._lvl_f = np.zeros(3)
        self._lvl_w = np.zeros(3)
        self._lvl_n = 0
        self._q_rel: np.ndarray | None = None
        self._bg0 = np.zeros(3)
        self._aligner = HeadingAligner()
        self._int_fn = np.zeros(3)
        self._int_n = 0
        self._prev_fix: GnssFix | None = None
        self._last_gnss_accept_t = -np.inf
        self._last_fix_t = -np.inf
        self._last_speed: float | None = None
        self._last_accept_speed = np.nan
        self.features = None  # optional abraxas.ml.features.FeatureExtractor fed with every IMU sample
        if self.opts.features:
            from abraxas.ml.features import FeatureExtractor

            self.features = FeatureExtractor(self.fs)
        self._tick = 0
        self.t = 0.0
        self.nhc_applied = False
        self._stat_time = 0.0
        self._mount_resets_seen = 0
        self._nis_ema = 3.0
        self.n_resets = 0
        self.on_record = None  # optional callback(nav) after every 10 Hz record
        self.last_fix: GnssFix | None = None
        self._late_fixes: list[GnssFix] = []
        self.recovering = False
        self._rec_i = 0
        self._rec_good = 0

    # ------------------------------------------------------------------ mount
    def _external_mount(self) -> tuple[np.ndarray | None, bool, float]:
        """(mount, usable, 1-sigma [rad]) from the configured source."""
        o = self.opts.mount
        if o == "true":
            return self.C_db_true, self.C_db_true is not None, math.radians(0.01)  # oracle, ablation only
        if o == "nominal":
            return C_D2B_NOMINAL, True, math.radians(5.0)
        C, ok = self.mount.best
        sig = self.cfg.eskf.mount_sigma0_deg if self.mount.refined is not None else 2.0 * self.cfg.eskf.mount_sigma0_deg
        return C, ok and C is not None, math.radians(sig)

    def mount_C_db(self) -> tuple[np.ndarray | None, bool]:
        e = self.eskf
        if e is None or e.i_mt is None:
            C, ok, _ = self._external_mount()
            return C, ok
        if self.mount.n_resets != self._mount_resets_seen:  # re-mount detected: drop the filter's mount
            self._mount_resets_seen = self.mount.n_resets
            e.C_db = None
        if e.C_db is None:
            C, ok, sig = self._external_mount()
            if not ok:
                return None, False
            e.set_mount(C, sig)
        return e.C_db, True

    # ------------------------------------------------------------------ alignment
    def _align_imu(self, f: np.ndarray, w: np.ndarray) -> None:
        if self._q_rel is None:
            if self.det.stationary:
                self._lvl_f += f[1:].sum(axis=0)
                self._lvl_w += w[1:].sum(axis=0)
                self._lvl_n += len(f) - 1
            if self._lvl_n >= 2.0 * self.fs:
                self._q_rel = level_quaternion(self._lvl_f / self._lvl_n)
                self._bg0 = self._lvl_w / self._lvl_n
            return
        # attitude-only propagation of q_d^n' while waiting for the heading
        x = NominalState(q=self._q_rel, bg=self._bg0)
        x1, Cs, _ = propagate_block(x, f, w, self.dt, g=np.zeros(3))
        self._q_rel = x1.q
        fn = np.einsum("nij,nj->ni", 0.5 * (Cs[:-1] + Cs[1:]), 0.5 * (f[:-1] + f[1:]))
        self._int_fn += fn.sum(axis=0)
        self._int_n += len(fn)

    def _align_gnss(self, fix: GnssFix, k_sample: int) -> None:
        prev, self._prev_fix = self._prev_fix, fix
        int_fn, int_n = self._int_fn, self._int_n
        self._int_fn, self._int_n = np.zeros(3), 0
        if self._q_rel is None or prev is None or not np.isfinite(fix.course_deg) \
                or not np.isfinite(prev.course_deg) or int_n == 0:
            return
        dtg = fix.t - prev.t
        if not 0.5 <= dtg <= 1.5:
            return
        a_h = (course_to_ven(fix.speed, fix.course_deg) - course_to_ven(prev.speed, prev.course_deg)) / dtg
        self._aligner.add((int_fn / int_n)[:2], a_h)
        if self._aligner.ready():
            self._start_eskf(fix, k_sample)

    def _start_eskf(self, fix: GnssFix, k_sample: int) -> None:
        alpha, sig_alpha = self._aligner.solve()
        q_rot = np.array([math.cos(0.5 * alpha), 0.0, 0.0, math.sin(0.5 * alpha)])
        q = qmul(q_rot, self._q_rel)
        sh, sv = gnss_sigmas(self.cfg.eskf, fix.acc_h, fix.acc_v)
        v = np.r_[course_to_ven(fix.speed, fix.course_deg), 0.0]
        bg0 = self._bg0.copy() if self.opts.estimate_biases else np.zeros(3)
        x0 = NominalState(fix.p.copy(), v, q, np.zeros(3), bg0, self.t)
        c = self.cfg.eskf
        P0 = Eskf.default_P0(c)
        P0[0:3, 0:3] = np.diag([sh ** 2, sh ** 2, sv ** 2])
        P0[3:6, 3:6] = np.diag([c.gnss_vel_sigma_mps ** 2] * 2 + [0.5 ** 2])
        P0[8, 8] = max(sig_alpha, math.radians(1.0)) ** 2 + math.radians(1.0) ** 2
        if self.opts.estimate_biases:  # static gyro-bias init; R0 keeps the full turn-on uncertainty
            P0[12:15, 12:15] = np.eye(3) * (5e-4) ** 2
        if c.gnss_bias_states:
            (bh, _), (bv, _) = split_gnss_sigma(c, sh), split_gnss_sigma(c, sv)
            sb2 = np.array([bh, bh, bv]) ** 2
            P0[15:18, 15:18] = np.diag(sb2)
            P0[0:3, 15:18] = P0[15:18, 0:3] = -np.diag(sb2)
        self.eskf = Eskf(c, x0, P0)
        self.eskf.freeze_biases = not self.opts.estimate_biases
        if c.gnss_bias_states:
            self.eskf.set_gnss_bias_sigma(bh, bv)
        self.align_info = {"t": self.t, "alpha": alpha, "sigma_alpha": sig_alpha, "n_pairs": len(self._aligner.pairs)}
        self.mode = NavMode.AIDED
        self._last_gnss_accept_t = self.t

    # ------------------------------------------------------------------ main steps
    def imu_block(self, f: np.ndarray, w: np.ndarray, t_end: float, t: np.ndarray | None = None) -> None:
        """Process samples f[0..N] (f[0] = last sample of the previous block); ``t``: times of f[1..N]."""
        new_f, new_w = f[1:], w[1:]
        if self.features is not None:
            ts = t if t is not None else t_end - (len(new_f) - 1 - np.arange(len(new_f))) * self.dt
            self.features.push(ts, new_f, new_w)
        gnss_speed = self._last_speed if t_end - self._last_fix_t < 1.5 else None
        stationary = self.det.update(new_f, new_w, gnss_speed)
        self.mount.add_imu(new_f, new_w, stationary)
        self.t = t_end
        if self.eskf is None:
            self._align_imu(f, w)
            return
        self.eskf.predict_block(f, w, self.dt)
        self.eskf.x.t = t_end

    def constraints_tick(self, w_block: np.ndarray) -> None:
        e = self.eskf
        if e is None:
            return
        c = self.cfg.constraints
        self.nhc_applied = False
        if self.det.stationary:
            self._stat_time += len(w_block) * self.dt
            if self.opts.zupt and c.enable_zupt and self._stat_time >= c.zupt_delay_s:
                creep = c.zupt_creep_sigma_mps * math.exp(-self._stat_time / c.zupt_creep_tau_s)
                sig = math.hypot(c.sigma_zupt_mps, creep)
                self._log(zupt(e, sig, force=self._stat_time >= c.zupt_force_after_s))
            if self.opts.zaru and c.enable_zaru:
                arw = self.cfg.eskf.gyro_arw_rps_per_rthz
                sig = max(c.sigma_zaru_floor_rps, arw / math.sqrt(len(w_block) * self.dt))
                self._log(zaru(e, w_block.mean(axis=0), sig))
            return
        self._stat_time = 0.0
        aided = self.t - self._last_gnss_accept_t <= self.cfg.fusion.t_aid_s
        if aided and self.opts.mount == "estimate":
            self.mount.add_aided(e.C, e.x.v, w_block.mean(axis=0) - e.x.bg)
        if not (self.opts.nhc and c.enable_nhc) or (c.nhc_when == "dr" and aided):
            return
        C_db, ok = self.mount_C_db()
        if C_db is None or not ok or np.linalg.norm(e.x.v[:2]) < c.nhc_v_min_mps:
            return
        omega_z = float((C_db @ (w_block.mean(axis=0) - e.x.bg))[2])
        self._log(nhc(e, C_db, omega_z, c))
        self.nhc_applied = True

    def gnss(self, fix: GnssFix, k_sample: int, t_sample: float, extra_var: float = 0.0) -> None:
        self.last_fix = fix  # the latest processed fix (causal)
        if self._last_fix_t > -np.inf and fix.t - self._last_fix_t > 1.5:
            self.mount.gnss_gap()
        self._last_fix_t = fix.t
        self._last_speed = fix.speed
        self.mount.add_gnss_speed(fix.t, fix.speed)
        if self.opts.mount == "estimate":
            self.mount.estimate(fix.t)
        if self.eskf is None:
            self._align_gnss(fix, k_sample)
            return
        e, c = self.eskf, self.cfg.eskf
        if not self.opts.gnss_aiding:
            return
        sh, sv = gnss_sigmas(c, fix.acc_h, fix.acc_v)
        (bh, wh), (bv, wv) = split_gnss_sigma(c, sh), split_gnss_sigma(c, sv)
        if c.gnss_bias_states:
            e.set_gnss_bias_sigma(bh, bv)
        p_at = fix.p + e.x.v * (t_sample - fix.t)  # fix time -> filter sample time (|dt| < 1 IMU sample)
        fc = self.cfg.fusion
        after_dr = self._last_gnss_accept_t > -np.inf and fix.t - self._last_gnss_accept_t > fc.t_aid_s
        if fc.recovery and not self.recovering and after_dr:
            self.recovering, self._rec_i, self._rec_good = True, 0, 0
        r_rec = 1.0
        if self.recovering:  # linear from r_rec0 to 1 over n_rec fixes (MATH.md §7)
            r_rec = max(1.0, fc.r_rec0 - (fc.r_rec0 - 1.0) * self._rec_i / fc.n_rec)
        r_scale = 1.0
        if c.gnss_adaptive_r:  # innovation-based R inflation (MATH.md §7), never below the reported accuracy
            r_scale = float(np.clip(self._nis_ema / 3.0, 1.0, c.gnss_adaptive_max))
        if extra_var > 0.0:
            wh, wv = float(np.hypot(wh, np.sqrt(extra_var))), float(np.hypot(wv, np.sqrt(extra_var)))
        r = e.gnss_position(p_at, wh, wv, r_scale=r_scale * r_rec)
        if np.isfinite(r.nis):
            a = c.gnss_adaptive_alpha
            self._nis_ema = (1 - a) * self._nis_ema + a * min(r.nis * r_scale * r_rec, 50.0)
        if self.recovering:
            self._rec_i += 1
            lo, hi = NIS3_BOUNDS
            good = r.accepted and lo <= r.nis <= hi
            self._rec_good = self._rec_good + 1 if good else 0
            sig_h = float(np.sqrt(np.linalg.eigvalsh(e.P[0:2, 0:2]).max()))
            if self._rec_good >= fc.n_rec and sig_h < fc.sigma_rec_m:
                self.recovering = False
        self._log(r)
        if r.accepted:
            self._last_gnss_accept_t = fix.t
            self._last_accept_speed = float(fix.speed)
            if self.opts.gnss_velocity and c.use_gnss_velocity and np.isfinite(fix.course_deg):
                self._log(e.gnss_velocity_h(course_to_ven(fix.speed, fix.course_deg), c.gnss_vel_sigma_mps))
        elif e.consecutive_rejects.get("gnss_pos", 0) >= c.reject_reset_k:
            v = None
            if np.isfinite(fix.course_deg):
                v = np.r_[course_to_ven(fix.speed, fix.course_deg), e.x.v[2]]
            e.reset_position(p_at, wh, wv, v=v, sigma_v_vel=1.0)
            e.consecutive_rejects["gnss_pos"] = 0
            self.n_resets += 1
            self.log.updates.append((fix.t, "gnss_reset", np.nan, 3, True))
            self._last_gnss_accept_t = fix.t

    def mount_snapshot(self) -> tuple[np.ndarray | None, bool]:
        """The mount the constraints would use now, without side effects."""
        e = self.eskf
        if e is not None and e.i_mt is not None and e.C_db is not None:
            return e.C_db, True
        C, ok, _ = self._external_mount()
        return C, bool(ok and C is not None)

    def context(self):
        """Causal navigator state for the ML features (abraxas.ml.features.Context)."""
        from abraxas.ml.features import T_SINCE_LOSS_CAP_S, Context

        C, ok = self.mount_snapshot()
        since = self.t - self._last_gnss_accept_t
        return Context(t_since_gnss_loss_s=float(min(since, T_SINCE_LOSS_CAP_S)),
                       last_gnss_speed_mps=self._last_accept_speed, zupt_active=bool(self.det.stationary),
                       C_db=C, mount_ok=ok)

    def forward_speed(self) -> float:
        """Filter estimate of the signed forward body speed (NaN without a mount or filter)."""
        C, ok = self.mount_snapshot()
        if self.eskf is None or not ok:
            return np.nan
        return float((C @ (self.eskf.C.T @ self.eskf.x.v))[0])

    def _log(self, r) -> None:
        self.log.updates.append((r.t, r.name, r.nis, r.m, r.accepted))

    def record(self) -> None:
        L, e = self.log, self.eskf
        t_aid = self.cfg.fusion.t_aid_s
        if e is None:
            self.mode = NavMode.INIT
        elif self.t - self._last_gnss_accept_t > t_aid:
            self.mode = NavMode.DR
        else:
            self.mode = NavMode.RECOVERING if self.recovering else NavMode.AIDED
        L.t.append(self.t)
        L.mode.append(int(self.mode))
        L.stationary.append(self.det.stationary)
        L.nhc_on.append(self.nhc_applied)
        L.mount_ok.append(bool(self.eskf.C_db is not None) if (self.eskf is not None and self.eskf.i_mt is not None)
                          else bool(self._external_mount()[1]))
        if e is None:
            nan3 = np.full(3, np.nan)
            L.p.append(nan3)
            L.v.append(nan3)
            L.q.append(np.full(4, np.nan))
            L.P_pos.append(np.full((3, 3), np.nan))
            L.P_diag.append(np.full(Eskf.layout(self.cfg.eskf)[2], np.nan))
            L.ba.append(nan3)
            L.bg.append(nan3)
        else:
            L.p.append(e.x.p.copy())
            L.v.append(e.x.v.copy())
            L.q.append(e.x.q.copy())
            L.P_pos.append(e.P[0:3, 0:3].copy())
            L.P_diag.append(np.diag(e.P).copy())
            L.ba.append(e.x.ba.copy())
            L.bg.append(e.x.bg.copy())
            if self._tick % self.log_full_every == 0:
                L.t_full.append(self.t)
                L.P_full.append(e.P.copy())
                L.x_full.append(np.r_[e.x.p, e.x.v, e.x.q, e.x.ba, e.x.bg, e.gb if e.i_gb is not None else []])
        self._tick += 1
        if self.on_record is not None:
            self.on_record(self)

    # ------------------------------------------------------------------ dataset driver
    # ------------------------------------------------------------------ incremental driver
    def start_stream(self, tick_samples: int | None = None) -> None:
        """Prepare causal incremental processing (``feed_imu`` / ``feed_gnss`` / ``finish``).

        A block boundary at sample b is decided only once sample b+1 has arrived, so every fix with
        t_b <= t_fix < t_b+1 is applied at sample b, exactly as a whole-recording replay does.
        """
        self._tick_n = tick_samples or max(1, int(round(self.fs / self.cfg.fusion.output_rate_hz)))
        self._k0 = 0  # global index of the first buffered sample (= the last processed boundary)
        self._n = 0  # samples received
        self._bt = np.zeros(0)
        self._bf = np.zeros((0, 3))
        self._bw = np.zeros((0, 3))
        self._wtail = np.zeros((0, 3))  # the last tick samples of w before the buffer start
        self._pending: list[tuple[float, int, GnssFix]] = []
        self._seq = 0
        self._next_tick = self._tick_n
        self.late_log: list[tuple[float, float, str]] = []  # (fix t, lateness s, action)

    def feed_gnss(self, fix: GnssFix) -> None:
        import bisect

        # late: its sample (at/before t_fix) is a boundary that was already processed
        if self._k0 >= 1 and len(self._bt) >= 2 and fix.t < self._bt[1]:
            lag = max(0.0, float(self._bt[-1] - fix.t))  # behind the newest IMU sample received
            if lag <= self.cfg.fusion.late_max_s:
                self.late_log.append((fix.t, lag, "applied"))
                self._late_fixes.append(fix)
            else:
                self.late_log.append((fix.t, lag, "dropped"))
            return
        bisect.insort(self._pending, (fix.t, self._seq, fix))
        self._seq += 1

    def feed_imu(self, t: np.ndarray, f: np.ndarray, w: np.ndarray) -> None:
        t = np.atleast_1d(np.asarray(t, dtype=float))
        self._bt = np.concatenate([self._bt, t])
        self._bf = np.concatenate([self._bf, np.atleast_2d(f)])
        self._bw = np.concatenate([self._bw, np.atleast_2d(w)])
        self._n += len(t)
        self._process(final=False)

    def finish(self) -> NavLog:
        self._process(final=True)
        return self.log

    def _fix_sample(self, t_fix: float) -> int:
        return self._k0 + int(np.searchsorted(self._bt, t_fix, side="right")) - 1

    def _process(self, final: bool) -> None:
        last = self._n - 1
        while self._n - self._k0 >= 2:
            decidable = last if final else last - 1  # boundary b needs sample b+1 (except at the end)
            while self._pending and self._fix_sample(self._pending[0][0]) < max(self._k0, 1):
                self._pending.pop(0)  # before the first sample: never applied (as a replay drops it)
            b_fix = self._fix_sample(self._pending[0][0]) if self._pending else None
            nt = self._next_multiple()
            cands = [b for b in (nt, b_fix) if b is not None and b <= decidable]
            if final and not cands and last > self._k0:
                cands = [last]
            if not cands:
                return
            b = min(cands)
            fixes = []
            while self._pending and self._fix_sample(self._pending[0][0]) == b:
                fixes.append(self._pending.pop(0)[2])
            self._block(b, fixes, final and b == last)

    def _next_multiple(self) -> int:
        k = self._k0 + 1
        return ((k + self._tick_n - 1) // self._tick_n) * self._tick_n

    def _block(self, b: int, fixes: list[GnssFix], is_last: bool) -> None:
        r = b - self._k0
        self.imu_block(self._bf[:r + 1], self._bw[:r + 1], float(self._bt[r]), self._bt[1:r + 1])
        for fx in self._late_fixes:  # extrapolated by the filter velocity; R inflated by (|v| lag)^2
            lag = float(self._bt[r] - fx.t)
            sp = float(np.linalg.norm(self.eskf.x.v)) if self.eskf is not None else 0.0
            self.gnss(fx, b, float(self._bt[r]), extra_var=(sp * lag) ** 2)
        self._late_fixes.clear()
        for fx in fixes:
            self.gnss(fx, b, float(self._bt[r]))
        w_hist = np.concatenate([self._wtail, self._bw[1:r + 1]]) if self._k0 > 0 else self._bw[:r + 1]
        if b >= self._next_tick or is_last:
            self.constraints_tick(w_hist[-self._tick_n:])
            for h in self.hooks:
                h(self, b)
            self.record()
            self._next_tick = b + self._tick_n
        self._wtail = w_hist[-self._tick_n:]
        self._bt, self._bf, self._bw = self._bt[r:], self._bf[r:], self._bw[r:]
        self._k0 = b

    # ------------------------------------------------------------------ dataset driver
    def run(self, t_imu: np.ndarray, f_d: np.ndarray, w_d: np.ndarray, fixes: list[GnssFix],
            tick_samples: int | None = None) -> NavLog:
        """Replay recorded streams causally through the incremental driver."""
        self.start_stream(tick_samples)
        for fx in fixes:
            self.feed_gnss(fx)
        self.feed_imu(t_imu, f_d, w_d)
        return self.finish()


def fixes_from_dataset(ds) -> list[GnssFix]:
    enu = ds.ltp.to_enu(ds["lat"], ds["lon"], ds["h"])
    return [GnssFix(float(t), enu[i], float(ds["acc_h"][i]), float(ds["acc_v"][i]), float(ds["gnss_speed"][i]),
                    float(ds["gnss_course"][i])) for i, t in enumerate(ds["t_gnss"])]


def run_dataset(ds, cfg: AbraxasConfig | None = None, opts: NavOptions | None = None, hooks=None) -> Navigator:
    cfg = cfg or default_config()
    nav = Navigator(cfg, opts, fs=cfg.sim.imu_rate_hz, C_db_true=ds["C_db"], hooks=hooks)
    nav.run(ds["t_imu"], ds["f_d"], ds["w_d"], fixes_from_dataset(ds))
    return nav


def truth_error_state(ds, nav: Navigator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """15-state errors e = x (-) x_hat at the full-covariance epochs (evaluation only; never fed back)."""
    L = nav.log
    t = np.array(L.t_full)
    idx = np.clip(np.round(t * nav.fs).astype(int), 0, len(ds["t_imu"]) - 1)
    errs = []
    for j, k in enumerate(idx):
        xs = L.x_full[j]
        q_true = dcm_to_quat(quat_to_dcm(ds["truth_q_bn"][k]) @ ds["C_db"])  # C_d^n = C_b^n C_d^b
        dth = qlog(qmul(qconj(xs[6:10]), q_true))
        # accel: bias + scale x gravity reaction (persistent; the bias state absorbs it); the scale x vehicle
        # acceleration part is modelled as velocity noise. gyro: pure bias (scale part = attitude noise).
        errs.append(np.r_[ds["truth_p"][k] - xs[0:3], ds["truth_v"][k] - xs[3:6], dth,
                          ds["true_ba_grav_d"][k] - xs[10:13], ds["true_bg_d"][k] - xs[13:16]])
    return t, np.array(errs), np.array(L.P_full)
