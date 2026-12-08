"""Uncertainty and chi-square gate for the ML forward-speed pseudo-measurement (MATH.md §10).

During GNSS denial (DR mode), at most ``ml.rate_hz`` times per second, the calibrated quantiles of the speed model
become ``z = q50``, ``h = v_b,x``. The variance comes from the conformal interval,
``sigma = (q90' - q10') / (2 * 1.2816) * r_inflation``.

Every prediction is logged with its decision and reason. A model that cannot be loaded disables ML for the run;
navigation continues without it and the reason is logged.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from abraxas.config import MlConfig
from abraxas.ml.features import FEATURE_VERSION
from abraxas.nav.constraints import body_velocity_jacobian
from abraxas.nav.eskf import chi2_threshold

Z90 = 1.2815515655446004  # standard-normal 0.9 quantile
DECISIONS = ("accept", "downweight", "reject")


def interval_sigma(q: np.ndarray, r_inflation: float = 1.0) -> float:
    """Gaussian-equivalent 1-sigma of the calibrated 10-90 % interval."""
    return float((q[2] - q[0]) / (2.0 * Z90) * r_inflation)


class MlGate:
    """Accept, down-weight or reject one prediction (GT-01..04)."""

    def __init__(self, cfg: MlConfig):
        self.cfg = cfg
        self.t95 = chi2_threshold(0.95, 1)
        self.t99 = chi2_threshold(0.99, 1)

    def decide(self, q: np.ndarray, nis: float, mount_ok: bool = True,
               feature_version: str = FEATURE_VERSION, model_version: str = FEATURE_VERSION) -> tuple[str, str]:
        c = self.cfg
        if feature_version != model_version:
            return "reject", "version"
        if not np.all(np.isfinite(q)) or not np.isfinite(nis):
            return "reject", "nan"
        spread = float(q[2] - q[0])
        if spread > c.spread_reject_mps:
            return "reject", "spread"
        if nis > self.t99:
            return "reject", "nis"
        if spread > c.spread_downweight_mps:
            return "downweight", "spread"
        if nis > self.t95:
            return "downweight", "nis"
        if not mount_ok:
            return "downweight", "mount"
        return "accept", "ok"


@dataclass
class MlLog:
    rows: list[tuple] = field(default_factory=list)  # (t, q10, q50, q90, sigma, nis, decision, reason)
    events: list[tuple[float, str]] = field(default_factory=list)

    def arrays(self) -> dict[str, np.ndarray]:
        if not self.rows:
            return {"ml_t": np.zeros(0), "ml_q": np.zeros((0, 3)), "ml_sigma": np.zeros(0), "ml_nis": np.zeros(0),
                    "ml_decision": np.zeros(0, dtype="<U10"), "ml_reason": np.zeros(0, dtype="<U8")}
        t, q10, q50, q90, s, nis, d, r = zip(*self.rows, strict=True)
        return {"ml_t": np.array(t), "ml_q": np.column_stack([q10, q50, q90]), "ml_sigma": np.array(s),
                "ml_nis": np.array(nis), "ml_decision": np.array(d), "ml_reason": np.array(r)}


class MlAider:
    """Navigator hook: ML speed updates in DR mode, rate-limited, gated and logged.

    Requires ``NavOptions(features=True)`` so the navigator keeps a causal feature extractor.
    """

    def __init__(self, cfg: MlConfig, model=None, reason_disabled: str = "", t_aid_s: float = 2.0):
        self.cfg = cfg
        self.model = model
        self.gate = MlGate(cfg)
        self.log = MlLog()
        self.t_aid_s = t_aid_s
        self._last_t = -np.inf
        self.enabled = bool(cfg.enabled and model is not None)
        if reason_disabled:
            self.log.events.append((0.0, f"ml_disabled: {reason_disabled}"))

    @classmethod
    def from_path(cls, path: str | Path, cfg: MlConfig, t_aid_s: float = 2.0) -> MlAider:
        from abraxas.ml.model import NumpyQuantileModel

        try:
            model = NumpyQuantileModel.load(path)
        except (ValueError, FileNotFoundError) as e:
            return cls(cfg, None, reason_disabled=str(e), t_aid_s=t_aid_s)
        if model.feature_version != FEATURE_VERSION:
            return cls(cfg, None, reason_disabled=f"model features v{model.feature_version} != v{FEATURE_VERSION}",
                       t_aid_s=t_aid_s)
        return cls(cfg, model, t_aid_s=t_aid_s)

    def __call__(self, nav, k: int) -> None:
        if not self.enabled or nav.eskf is None or nav.features is None or not nav.features.ready:
            return
        if nav.t - nav._last_gnss_accept_t <= self.t_aid_s:  # aided: GNSS observes speed directly
            return
        if nav.t - self._last_t < 1.0 / self.cfg.rate_hz - 1e-6:
            return
        self._last_t = nav.t
        ctx = nav.context()
        x = nav.features.compute(ctx)
        q = self.model.interval(x[None, :])[0]
        C_db, ok = nav.mount_snapshot()
        e = nav.eskf
        if C_db is None:
            self.log.rows.append((nav.t, *q, np.nan, np.nan, "reject", "mount"))
            return
        v_b, Hb = body_velocity_jacobian(e, C_db)
        H = Hb[0:1]
        sigma = interval_sigma(q, self.cfg.r_inflation)
        R = np.array([[max(sigma, 1e-3) ** 2]])
        nu = np.array([q[1] - v_b[0]])
        S = float((H @ e.P @ H.T + R)[0, 0])
        nis = float(nu[0] ** 2 / S)
        decision, reason = self.gate.decide(q, nis, mount_ok=ok)
        if decision != "reject":
            if decision == "downweight":
                R = R * self.cfg.k_downweight
            r = e.update("ml_speed", nu, H, R, force=True)
            nav._log(r)
        self.log.rows.append((nav.t, *q, sigma, nis, decision, reason))
