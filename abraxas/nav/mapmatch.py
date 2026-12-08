"""Soft 1-D centerline-offset map matching (MATH.md §9).

The road map is a weak, gated measurement of the cross-track offset. The position is never snapped: the update
moves it by ``d R / (H P H^T + R)`` across the road and leaves the along-track direction untouched to first order.
Convention: segment tangent t = (b - a)/|b - a| in EN, right normal n = [t_N, -t_E], signed offset d = n.(p - a).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from abraxas.config import MapMatchConfig
from abraxas.nav.eskf import Eskf, UpdateResult, chi2_threshold


@dataclass
class Candidate:
    seg: int
    road_id: int
    d: float
    n_en: np.ndarray
    u: float
    U_road: float
    m2: float = np.inf  # d^2 / S


@dataclass
class MatchResult:
    status: str  # "update" | "ambiguous" | "off_road" | "reject" | "skipped"
    t: float
    d: float = np.nan
    nis: float = np.nan
    road_id: int = -1
    n_candidates: int = 0
    update: UpdateResult | None = None


def wrap(a):
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi


def segment_geometry(network, seg: int, p: np.ndarray) -> tuple[float, np.ndarray, float, float, float]:
    """(d, n_EN, u, U_road, psi_seg) of position p against one segment."""
    a, b = network.A[seg], network.B[seg]
    ab = b[:2] - a[:2]
    L = float(np.hypot(*ab))
    t = ab / L
    n = np.array([t[1], -t[0]])
    rel = p[:2] - a[:2]
    u = float(rel @ t / L)
    d = float(n @ rel)
    U_road = float(a[2] + np.clip(u, 0.0, 1.0) * (b[2] - a[2]))
    psi_seg = math.atan2(t[0], t[1])  # heading from north, clockwise (E = sin, N = cos)
    return d, n, u, U_road, psi_seg


def candidates(network, p: np.ndarray, P_pos: np.ndarray, psi: float, sigma_psi: float, cfg: MapMatchConfig,
               sigma_road_fn=None) -> list[Candidate]:
    """Geometric gates: along-track overlap, heading (mod pi on two-way roads), level; best segment per road."""
    lam = float(np.linalg.eigvalsh(P_pos[:2, :2]).max())
    hw_max = float(network.half_width.max()) if len(network.half_width) else 0.0
    r_search = 3.0 * math.sqrt(max(lam, 0.0)) + hw_max
    gate_psi = math.radians(cfg.psi_gate0_deg) + 3.0 * sigma_psi
    sigma_U = math.sqrt(max(P_pos[2, 2], 0.0))
    best: dict[int, Candidate] = {}
    for seg in network.query_candidates(p, r_search):
        d, n, u, U_road, psi_seg = segment_geometry(network, seg, p)
        if not (-0.05 <= u <= 1.05):
            continue
        dpsi = abs(float(wrap(psi - psi_seg)))
        if network.two_way[seg]:
            dpsi = min(dpsi, math.pi - dpsi)
        if dpsi > gate_psi:
            continue
        if abs(p[2] - U_road) > cfg.vertical_gate_m + 3.0 * sigma_U:
            continue
        c = Candidate(int(seg), int(network.road_id[seg]), d, n, u, U_road)
        HPH = float(n @ P_pos[:2, :2] @ n)
        R = road_variance(network.half_width[seg], cfg)
        c.m2 = d * d / (HPH + R)
        if c.road_id not in best or c.m2 < best[c.road_id].m2:
            best[c.road_id] = c
    return sorted(best.values(), key=lambda c: c.m2)


def road_variance(half_width: float, cfg: MapMatchConfig) -> float:
    """Uniform position across the drivable width plus map error: w^2/3 + sigma_map^2."""
    return (float(half_width) ** 2 / 3.0 + cfg.sigma_map_m ** 2) * cfg.r_inflation


def map_update(eskf: Eskf, network, cfg: MapMatchConfig, psi: float, sigma_psi: float) -> MatchResult:
    p = eskf.x.p
    P = eskf.P
    cands = candidates(network, p, P[0:3, 0:3], psi, sigma_psi, cfg)
    t = eskf.x.t
    if not cands:
        return MatchResult("off_road", t)
    if len(cands) >= 2 and cands[1].m2 < cfg.kappa_amb * cands[0].m2:
        return MatchResult("ambiguous", t, n_candidates=len(cands))
    c = cands[0]
    H = np.zeros((1, eskf.n))
    H[0, 0:2] = c.n_en
    R = np.array([[road_variance(network.half_width[c.seg], cfg)]])
    nis = c.m2
    if nis > chi2_threshold(0.99, 1):
        return MatchResult("off_road", t, d=c.d, nis=nis, road_id=c.road_id, n_candidates=len(cands))
    r = eskf.update("map", np.array([-c.d]), H, R, gate_prob=0.99)
    status = "update" if r.accepted else "reject"
    return MatchResult(status, t, d=c.d, nis=r.nis, road_id=c.road_id, n_candidates=len(cands), update=r)


@dataclass
class MapMatchLog:
    rows: list[tuple] = field(default_factory=list)  # (t, status, d, nis, road_id, n_candidates)

    def arrays(self) -> dict[str, np.ndarray]:
        if not self.rows:
            return {"mm_t": np.zeros(0), "mm_status": np.zeros(0, dtype="<U9"), "mm_d": np.zeros(0),
                    "mm_nis": np.zeros(0)}
        t, s, d, nis, _, _ = zip(*self.rows, strict=True)
        return {"mm_t": np.array(t), "mm_status": np.array(s), "mm_d": np.array(d), "mm_nis": np.array(nis)}


class MapMatcher:
    """Navigator hook: 1 Hz soft map updates in DR and RECOVERING (always if ``use_when_aided``)."""

    def __init__(self, network, cfg: MapMatchConfig, t_aid_s: float = 2.0, min_speed_mps: float = 2.0):
        self.network = network
        self.cfg = cfg
        self.t_aid_s = t_aid_s
        self.min_speed = min_speed_mps
        self.log = MapMatchLog()
        self._last_t = -np.inf

    def __call__(self, nav, k: int) -> None:
        e = nav.eskf
        if not self.cfg.enabled or e is None or self.network is None or len(self.network.A) == 0:
            return
        aided = nav.t - nav._last_gnss_accept_t <= self.t_aid_s
        if aided and not (self.cfg.use_when_aided or getattr(nav, "recovering", False)):
            return
        if nav.t - self._last_t < 1.0 / self.cfg.rate_hz - 1e-6:
            return
        v = e.x.v
        sp = float(np.hypot(v[0], v[1]))
        if sp < self.min_speed:
            return
        self._last_t = nav.t
        psi = math.atan2(v[0], v[1])  # course over ground (mount-free)
        g = np.array([v[1], -v[0]]) / (sp * sp)  # d psi / d (vE, vN)
        sigma_psi = math.sqrt(max(float(g @ e.P[3:5, 3:5] @ g), 0.0))
        r = map_update(e, self.network, self.cfg, psi, sigma_psi)
        if r.update is not None:
            nav._log(r.update)
        self.log.rows.append((nav.t, r.status, r.d, r.nis, r.road_id, r.n_candidates))
