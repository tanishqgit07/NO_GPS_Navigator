"""Event-driven fusion engine: one pipeline for simulation replay and live streaming (MATH.md §7-10).

``FusionEngine`` owns a causal ``Navigator`` (INS + ESKF + constraints + mount), plus the optional ML speed aider
and soft map matcher, selected by ``FusionFlags`` (the ablation rungs). Events can be pushed in any batching;
results are identical as long as they are pushed in time order. A late GNSS fix is extrapolated with inflated R
(up to ``fusion.late_max_s``) or dropped and logged.

Every output carries its position covariance (G7). ``FusionOutput`` refuses to exist without a PSD ``P_pos``.

GNSS time alignment: a fix is applied at the IMU sample at or before its timestamp. The fix is moved to that
sample time with the filter velocity, ``p + v (t_k - t_fix)`` with ``|t_k - t_fix| < 1/f_s``, which is first-order
equivalent to splitting the IMU step at ``t_fix``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from abraxas.config import AbraxasConfig, default_config
from abraxas.frames import LocalTangentPlane, cov_enu_to_ellipse
from abraxas.nav.navigator import GnssFix, Navigator, NavMode, NavOptions

K95_2D = math.sqrt(-2.0 * math.log(0.05))  # 2.4477
MODE_NAMES = {NavMode.INIT: "INIT", NavMode.AIDED: "GNSS-AIDED", NavMode.DR: "GNSS-DENIED",
              NavMode.RECOVERING: "RECOVERING"}


@dataclass(frozen=True)
class FusionFlags:
    """Module switches. The five ablation rungs are presets (``rung``)."""

    use_eskf: bool = True  # False: no GNSS aiding at all after alignment (diagnostic)
    estimate_biases: bool = True
    use_zupt: bool = True
    use_nhc: bool = True
    use_mount: bool = True  # online mount estimation (False: nominal mount)
    use_ml: bool = False
    use_map: bool = False

    @classmethod
    def rung(cls, k: int) -> FusionFlags:
        if k == 0:  # pure strapdown during the outage, raw MEMS biases
            return cls(estimate_biases=False, use_zupt=False, use_nhc=False, use_mount=False)
        if k == 1:  # ESKF with GNSS before the outage, free propagation in it
            return cls(use_zupt=False, use_nhc=False, use_mount=False)
        if k == 2:
            return cls()
        if k == 3:
            return cls(use_ml=True)
        if k == 4:
            return cls(use_ml=True, use_map=True)
        raise ValueError(f"no rung {k}")

    def nav_options(self) -> NavOptions:
        return NavOptions(zupt=self.use_zupt, zaru=self.use_zupt, nhc=self.use_nhc,
                          mount="estimate" if self.use_mount else "nominal", features=self.use_ml,
                          estimate_biases=self.estimate_biases, gnss_aiding=self.use_eskf)


@dataclass(frozen=True)
class FusionOutput:
    t: float
    lat: float
    lon: float
    h: float
    p_enu: np.ndarray
    v_enu: np.ndarray
    heading_deg: float
    P_pos: np.ndarray
    ellipse_1s: tuple[float, float, float]
    ellipse_2s: tuple[float, float, float]
    ellipse_95: tuple[float, float, float]
    mode: str
    b_a: np.ndarray
    b_g: np.ndarray
    mount_converged: bool
    last_gate_decisions: tuple = ()

    def __post_init__(self):
        P = self.P_pos
        if P is None:
            raise ValueError("FusionOutput requires P_pos (every position carries its covariance)")
        P = np.asarray(P, dtype=float)
        if P.shape != (3, 3) or not np.all(np.isfinite(P)) or not np.allclose(P, P.T, atol=1e-9):
            raise ValueError("P_pos must be a finite symmetric 3x3 matrix")
        if np.linalg.eigvalsh(P).min() < -1e-9:
            raise ValueError("P_pos is not positive semi-definite")

    def to_dict(self) -> dict:
        return {"t": self.t, "lat": self.lat, "lon": self.lon, "h": self.h, "p_enu": self.p_enu.tolist(),
                "v_enu": self.v_enu.tolist(), "heading_deg": self.heading_deg, "P_pos": self.P_pos.tolist(),
                "ellipse_1s": list(self.ellipse_1s), "ellipse_2s": list(self.ellipse_2s),
                "ellipse_95": list(self.ellipse_95), "mode": self.mode, "b_a": self.b_a.tolist(),
                "b_g": self.b_g.tolist(), "mount_converged": self.mount_converged,
                "last_gate_decisions": [list(d) for d in self.last_gate_decisions], "label": "SIMULATION"}


@dataclass
class _GateTap:
    rows: list = field(default_factory=list)


class FusionEngine:
    def __init__(self, cfg: AbraxasConfig | None = None, flags: FusionFlags | None = None, model=None,
                 network=None, ltp: LocalTangentPlane | None = None, fs: float | None = None,
                 C_db_true: np.ndarray | None = None):
        self.cfg = cfg or default_config()
        self.flags = flags or FusionFlags()
        self.ltp = ltp
        hooks = []
        self.ml = None
        self.mm = None
        if self.flags.use_ml:
            from abraxas.ml.gate import MlAider

            if isinstance(model, MlAider):
                self.ml = model
            elif model is None:
                self.ml = MlAider(self.cfg.ml, None, "no model given", self.cfg.fusion.t_aid_s)
            elif isinstance(model, str) or hasattr(model, "__fspath__"):
                self.ml = MlAider.from_path(model, self.cfg.ml, self.cfg.fusion.t_aid_s)
            else:
                self.ml = MlAider(self.cfg.ml, model, t_aid_s=self.cfg.fusion.t_aid_s)
            hooks.append(self.ml)
        if self.flags.use_map and network is not None:
            from abraxas.nav.mapmatch import MapMatcher

            self.mm = MapMatcher(network, self.cfg.mapmatch, self.cfg.fusion.t_aid_s)
            hooks.append(self.mm)
        self.nav = Navigator(self.cfg, self.flags.nav_options(), fs=fs or self.cfg.sim.imu_rate_hz,
                             C_db_true=C_db_true, hooks=hooks)
        self.nav.on_record = self._on_record
        self.nav.start_stream()
        self._out: list[FusionOutput] = []
        self._n_ml = 0
        self._n_mm = 0

    # ------------------------------------------------------------------ input
    def push_imu(self, t, f_d, w_d) -> None:
        self.nav.feed_imu(t, f_d, w_d)

    def push_gnss(self, fix: GnssFix) -> None:
        self.nav.feed_gnss(fix)

    def push_gnss_llh(self, t: float, lat: float, lon: float, h: float, acc_h: float, acc_v: float = np.nan,
                      speed: float = np.nan, course_deg: float = np.nan) -> None:
        if self.ltp is None:  # live: anchor the local frame at the first fix
            self.ltp = LocalTangentPlane(lat, lon, h)
        p = self.ltp.to_enu(np.array([lat]), np.array([lon]), np.array([h]))[0]
        self.push_gnss(GnssFix(float(t), p, float(acc_h), float(acc_v), float(speed), float(course_deg)))

    def finish(self) -> list[FusionOutput]:
        self.nav.finish()
        return self.pop_outputs()

    def pop_outputs(self) -> list[FusionOutput]:
        out, self._out = self._out, []
        return out

    # ------------------------------------------------------------------ output
    def _gate_rows(self) -> tuple:
        rows = []
        if self.ml is not None:
            new = self.ml.log.rows[self._n_ml:]
            self._n_ml = len(self.ml.log.rows)
            rows += [("ml", r[0], r[6], r[7]) for r in new]
        if self.mm is not None:
            new = self.mm.log.rows[self._n_mm:]
            self._n_mm = len(self.mm.log.rows)
            rows += [("map", r[0], r[1], "") for r in new]
        return tuple(rows)

    def _on_record(self, nav: Navigator) -> None:
        e = nav.eskf
        if e is None:
            fx = nav.last_fix  # processed fixes only: never one pushed ahead of the IMU
            if fx is None or not np.all(np.isfinite(fx.p)):
                return
            sh = max(fx.acc_h / 1.5096, 1.0) if np.isfinite(fx.acc_h) else 10.0
            sv = fx.acc_v if np.isfinite(fx.acc_v) else 2.0 * sh
            p, v, P = fx.p, np.full(3, np.nan), np.diag([sh * sh, sh * sh, sv * sv])
            ba = bg = np.zeros(3)
            hd = fx.course_deg if np.isfinite(fx.course_deg) else np.nan
        else:
            p, v, P = e.x.p.copy(), e.x.v.copy(), e.P[0:3, 0:3].copy()
            P = 0.5 * (P + P.T)
            ba, bg = e.x.ba.copy(), e.x.bg.copy()
            C_db, ok = nav.mount_snapshot()
            if ok and C_db is not None:  # vehicle heading: body x axis in ENU
                xb = e.C @ C_db[0]
                hd = math.degrees(math.atan2(xb[0], xb[1])) % 360.0
            else:
                hd = math.degrees(math.atan2(v[0], v[1])) % 360.0
        if self.ltp is not None:
            la, lo, hh = self.ltp.to_geodetic(np.asarray(p)[None, :])
            lat, lon, h = float(la[0]), float(lo[0]), float(hh[0])
        else:
            lat = lon = h = np.nan
        self._out.append(FusionOutput(
            t=float(nav.t), lat=lat, lon=lon, h=h, p_enu=np.asarray(p, float), v_enu=np.asarray(v, float),
            heading_deg=float(hd), P_pos=P, ellipse_1s=cov_enu_to_ellipse(P, 1.0),
            ellipse_2s=cov_enu_to_ellipse(P, 2.0), ellipse_95=cov_enu_to_ellipse(P, K95_2D),
            mode=MODE_NAMES[NavMode(nav.mode)], b_a=ba, b_g=bg, mount_converged=bool(nav.mount_snapshot()[1]),
            last_gate_decisions=self._gate_rows()))


def run_fusion_dataset(ds, cfg: AbraxasConfig | None = None, flags: FusionFlags | None = None, model=None,
                       network=None, chunk: int | None = None) -> tuple[FusionEngine, list[FusionOutput]]:
    """Replay a simulated dataset through the engine (events pushed in time order, ``chunk`` IMU samples at once)."""
    from abraxas.nav.navigator import fixes_from_dataset

    cfg = cfg or default_config()
    eng = FusionEngine(cfg, flags, model=model, network=network, ltp=ds.ltp, C_db_true=ds["C_db"])
    t, f, w = ds["t_imu"], ds["f_d"], ds["w_d"]
    fixes = fixes_from_dataset(ds)
    outs: list[FusionOutput] = []
    if chunk is None:
        for fx in fixes:
            eng.push_gnss(fx)
        eng.push_imu(t, f, w)
    else:
        i = 0
        for a in range(0, len(t), chunk):
            b = min(a + chunk, len(t))
            while i < len(fixes) and fixes[i].t < t[b - 1]:
                eng.push_gnss(fixes[i])
                i += 1
            eng.push_imu(t[a:b], f[a:b], w[a:b])
            outs += eng.pop_outputs()
        while i < len(fixes):
            eng.push_gnss(fixes[i])
            i += 1
    outs += eng.finish()
    return eng, outs
