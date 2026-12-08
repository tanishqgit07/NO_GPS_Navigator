"""Seeded scenario route library and imperfect road maps (MATH.md §4).

Every route = warm-up drive with GNSS (>= 150 s, includes stops and accelerations for alignment)
+ a feature section (>= 130 s of scenario-typical motion, tagged) + a tail.  The map is the true
centerline plus a seeded offset and lateral wander, plus distractor roads, so map matching is never
graded against a perfect map.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from abraxas.config import SCENARIOS, SIM_STREAMS, AbraxasConfig, default_config, make_rng, streams
from abraxas.sim.trajectory import RouteBuilder, Trajectory

FEATURE_MIN_S = 130.0


@dataclass
class Road:
    road_id: int
    centerline: np.ndarray  # (M,3) ENU
    half_width: float
    two_way: bool = True
    tag: str = "road"


class RoadNetwork:
    """Polyline roads with a uniform-grid spatial index over segments."""

    def __init__(self, roads: list[Road], cell: float = 25.0):
        self.roads = roads
        self.cell = float(cell)
        A, B, rid, hw, tw = [], [], [], [], []
        for r in roads:
            c = r.centerline
            A.append(c[:-1])
            B.append(c[1:])
            n = len(c) - 1
            rid.append(np.full(n, r.road_id))
            hw.append(np.full(n, r.half_width))
            tw.append(np.full(n, r.two_way))
        self.A = np.concatenate(A) if A else np.zeros((0, 3))
        self.B = np.concatenate(B) if B else np.zeros((0, 3))
        self.road_id = np.concatenate(rid).astype(int) if rid else np.zeros(0, int)
        self.half_width = np.concatenate(hw) if hw else np.zeros(0)
        self.two_way = np.concatenate(tw).astype(bool) if tw else np.zeros(0, bool)
        self._grid: dict[tuple[int, int], list[int]] = {}
        lo = np.minimum(self.A[:, :2], self.B[:, :2])
        hi = np.maximum(self.A[:, :2], self.B[:, :2])
        for i in range(len(self.A)):
            i0, j0 = np.floor(lo[i] / self.cell).astype(int)
            i1, j1 = np.floor(hi[i] / self.cell).astype(int)
            for gi in range(i0, i1 + 1):
                for gj in range(j0, j1 + 1):
                    self._grid.setdefault((gi, gj), []).append(i)

    def query_candidates(self, p_enu: np.ndarray, radius: float) -> np.ndarray:
        """Sorted indices of segments whose cells intersect the query box."""
        p = np.asarray(p_enu, dtype=float)
        i0, j0 = np.floor((p[:2] - radius) / self.cell).astype(int)
        i1, j1 = np.floor((p[:2] + radius) / self.cell).astype(int)
        out: set[int] = set()
        if (i1 - i0 + 1) * (j1 - j0 + 1) > 4000:  # huge radius: brute force
            return np.arange(len(self.A))
        for gi in range(i0, i1 + 1):
            for gj in range(j0, j1 + 1):
                out.update(self._grid.get((gi, gj), ()))
        return np.array(sorted(out), dtype=int)

    def to_arrays(self) -> dict[str, np.ndarray]:
        lens = np.array([len(r.centerline) for r in self.roads])
        return {
            "map_points": np.concatenate([r.centerline for r in self.roads]),
            "map_lengths": lens,
            "map_half_width": np.array([r.half_width for r in self.roads]),
            "map_two_way": np.array([r.two_way for r in self.roads]),
        }

    @classmethod
    def from_arrays(cls, d: dict[str, np.ndarray]) -> RoadNetwork:
        pts, lens = d["map_points"], d["map_lengths"]
        roads, k = [], 0
        for i, n in enumerate(lens):
            roads.append(Road(i, pts[k:k + n], float(d["map_half_width"][i]), bool(d["map_two_way"][i])))
            k += n
        return cls(roads)


@dataclass
class Route:
    route_id: str
    scenario: str
    seed: int
    trajectory: Trajectory
    tags: list[tuple[float, float, str]]          # (t0, t1, tag) in time
    feature: tuple[float, float]                   # (t0, t1) of the scenario feature section
    stops: list[tuple[float, float]]
    network: RoadNetwork
    anchor: tuple[float, float, float]             # lat0, lon0 [deg], h0 [m]
    info: dict = field(default_factory=dict)

    @property
    def duration(self) -> float:
        return self.trajectory.duration


def route_id(scenario: str, seed: int) -> str:
    return f"{scenario}-{seed:05d}"


def parse_route_id(rid: str) -> tuple[str, int]:
    scen, seed = rid.rsplit("-", 1)
    return scen, int(seed)


# --------------------------------------------------------------------------- driving primitives


def _signal_stop(rb: RouteBuilder, rng, v_go: float, dwell=(8.0, 30.0)) -> None:
    rb.change(0.0, T=rng.uniform(1.6, 2.4) * rb.v / 2.0 if rb.v > 0 else None)
    rb.stop(rng.uniform(*dwell))
    rb.change(v_go, T=rng.uniform(1.6, 2.6) * v_go / 2.0)


def _urban_turn(rb: RouteBuilder, rng, v_cruise: float) -> None:
    v_turn = rng.uniform(4.5, 6.5)
    R = max(rng.uniform(12.0, 22.0), v_turn**2 / 2.8)
    rb.change(v_turn)
    rb.turn(rng.choice([-1.0, 1.0]) * np.pi / 2, R)
    rb.change(v_cruise)


def _warmup(rb: RouteBuilder, rng, min_s: float) -> None:
    rb.stop(rng.uniform(6.0, 10.0))
    v = rng.uniform(9.0, 13.0)
    rb.change(v, T=rng.uniform(1.6, 2.4) * v / 2.0)
    t_end = rb.t + min_s
    k = 0
    while rb.t < t_end:
        rb.cruise(rng.uniform(80.0, 200.0))
        choice = (k + int(rng.integers(0, 3))) % 3
        if choice == 0:
            _signal_stop(rb, rng, v)
        elif choice == 1:
            _urban_turn(rb, rng, v)
        else:
            v2 = rng.uniform(8.0, 15.0)
            rb.change(v2)
            rb.turn(rng.uniform(-0.6, 0.6), rng.uniform(80.0, 200.0))
            v = v2
        k += 1


def _tail(rb: RouteBuilder, rng, min_s: float) -> None:
    t_end = rb.t + min_s
    v = rng.uniform(9.0, 13.0)
    if rb.v == 0:
        rb.change(v)
    else:
        rb.change(v)
    while rb.t < t_end:
        rb.cruise(rng.uniform(60.0, 150.0))
        if rng.uniform() < 0.5:
            rb.turn(rng.uniform(-0.8, 0.8), rng.uniform(60.0, 150.0))


def _feature_tunnel(rb, rng):
    v = rng.uniform(14.0, 22.0)
    rb.change(v)
    rb.cruise(rng.uniform(80, 150))
    rb.grade(-0.03, 40.0)
    rb.tag_start("tunnel")
    rb.cruise(60.0)
    rb.grade(0.0, 40.0)
    L_total = v * rng.uniform(FEATURE_MIN_S + 10, FEATURE_MIN_S + 40)
    s_end = rb.s + L_total
    while rb.s < s_end - 150:
        rb.cruise(rng.uniform(150, 400))
        rb.turn(rng.uniform(0.08, 0.25) * rng.choice([-1, 1]), rng.uniform(400, 1200))
    rb.grade(0.03, 40.0)
    rb.cruise(100.0)
    rb.tag_end("tunnel")
    rb.grade(0.0, 40.0)
    rb.cruise(60.0)


def _feature_underpass(rb, rng):
    v = rng.uniform(9.0, 15.0)
    rb.change(v)
    t_end = rb.t + FEATURE_MIN_S + 10
    rb.tag_start("underpass_zone")
    k = 0
    while rb.t < t_end:
        rb.cruise(rng.uniform(120, 260))
        rb.tag_start("underpass")
        rb.cruise(rng.uniform(40, 150))
        rb.tag_end("underpass")
        if k % 2 == 1:
            _signal_stop(rb, rng, v)
        else:
            rb.turn(rng.uniform(-0.5, 0.5), rng.uniform(80, 200))
        k += 1
    rb.tag_end("underpass_zone")


def _feature_parking(rb, rng):
    rb.change(rng.uniform(4.0, 6.0))
    rb.cruise(40.0)
    rb.change(3.0)
    rb.tag_start("parking")
    rb.grade(-0.12, 8.0)
    rb.cruise(35.0)
    rb.grade(0.0, 8.0)
    t_end = rb.t + FEATURE_MIN_S + 20
    n_stops, k = int(rng.integers(2, 5)), 0
    while rb.t < t_end:
        v = rng.uniform(2.5, 4.0)
        rb.change(v)
        rb.cruise(rng.uniform(25, 60))
        rb.change(2.5)
        rb.turn(rng.choice([-1.0, 1.0]) * np.pi / 2, rng.uniform(6.0, 12.0), L_clothoid=4.0)
        if k < n_stops and rng.uniform() < 0.6:
            rb.change(0.0)
            rb.stop(rng.uniform(5.0, 30.0))
            rb.change(2.5)
            k += 1
    rb.change(3.0)
    rb.cruise(10.0)
    rb.grade(0.12, 8.0)
    rb.cruise(35.0)
    rb.grade(0.0, 8.0)
    rb.cruise(10.0)
    rb.tag_end("parking")


def _feature_urban_canyon(rb, rng):
    v = rng.uniform(8.0, 14.0)
    rb.change(v)
    rb.tag_start("urban_canyon")
    t_end = rb.t + FEATURE_MIN_S + 20
    k = 0
    while rb.t < t_end:
        rb.cruise(rng.uniform(80, 200))
        if k % 3 == 1:
            _signal_stop(rb, rng, v, dwell=(10.0, 40.0))
        else:
            _urban_turn(rb, rng, v)
        k += 1
    rb.cruise(50.0)
    rb.tag_end("urban_canyon")


def _feature_forest(rb, rng):
    v = rng.uniform(11.0, 19.0)
    rb.change(v)
    rb.tag_start("forest")
    t_end = rb.t + FEATURE_MIN_S + 20
    sgn = rng.choice([-1.0, 1.0])
    k = 0
    while rb.t < t_end:
        R = max(rng.uniform(60, 300), v * v / 2.8)
        rb.turn(sgn * np.radians(rng.uniform(20, 90)), R)
        sgn = -sgn
        rb.cruise(rng.uniform(30, 150))
        if k % 3 == 2:
            rb.grade(rng.uniform(-0.04, 0.04), 40.0)
            rb.cruise(50.0)
        k += 1
    rb.cruise(40.0)
    rb.tag_end("forest")


_FEATURES = {
    "tunnel": _feature_tunnel,
    "underpass": _feature_underpass,
    "parking": _feature_parking,
    "urban_canyon": _feature_urban_canyon,
    "forest": _feature_forest,
}
_LANES = {"tunnel": (2, 3.5), "underpass": (2, 3.5), "parking": (1, 6.0), "urban_canyon": (2, 3.3),
          "forest": (2, 3.2)}


# --------------------------------------------------------------------------- map construction


def _gm_series(rng, n: int, sigma: float, corr: float, step: float) -> np.ndarray:
    phi = np.exp(-step / corr)
    w = rng.standard_normal(n) * sigma * np.sqrt(1 - phi * phi)
    out = np.empty(n)
    out[0] = rng.standard_normal() * sigma
    for i in range(1, n):
        out[i] = phi * out[i - 1] + w[i]
    return out


def _sample_centerline(traj: Trajectory, step: float = 1.0) -> np.ndarray:
    s = np.arange(0.0, traj.path.length, step)
    en = traj.path.pos(s)
    U, _, _ = traj.vertical.eval(s)
    return np.concatenate([en, U[:, None]], axis=1), traj.path.heading(s)


def _build_map(traj: Trajectory, scenario: str, rng, cfg: AbraxasConfig) -> RoadNetwork:
    true_c, psi = _sample_centerline(traj)
    n = len(true_c)
    normal = np.stack([np.cos(psi), -np.sin(psi), np.zeros(n)], axis=1)  # right of travel
    offset = rng.uniform(0.0, 1.5) * rng.choice([-1.0, 1.0])
    wander = _gm_series(rng, n, 0.3, 50.0, 1.0)
    main = true_c + normal * (offset + wander)[:, None]
    lanes, lw = _LANES[scenario]
    roads = [Road(0, main, lanes * lw / 2.0, True, "main")]
    # parallel distractor over a random third of the route
    i0 = int(rng.integers(0, max(1, n // 2)))
    i1 = min(n, i0 + max(50, n // 3))
    d = rng.uniform(12.0, 30.0) * rng.choice([-1.0, 1.0])
    roads.append(Road(1, true_c[i0:i1] + normal[i0:i1] * d, lanes * lw / 2.0, True, "parallel"))
    # crossing distractor
    j = int(rng.integers(n // 4, max(n // 4 + 1, 3 * n // 4)))
    t_dir = np.array([np.sin(psi[j]), np.cos(psi[j]), 0.0])
    cross_dir = np.cross(t_dir, [0, 0, 1.0])
    pts = true_c[j] + np.linspace(-150, 150, 301)[:, None] * cross_dir
    roads.append(Road(2, pts, 3.5, True, "crossing"))
    if scenario == "parking":
        lvl = rng.choice([-3.0, 3.0])
        roads.append(Road(3, true_c + np.array([0.0, 0.0, lvl]), lanes * lw / 2.0, True, "other_level"))
    return RoadNetwork(roads)


# --------------------------------------------------------------------------- public API


def build_route(scenario: str, seed: int, cfg: AbraxasConfig | None = None,
                rng: np.random.Generator | None = None) -> Route:
    if scenario not in _FEATURES:
        raise ValueError(f"unknown scenario {scenario!r}; choose from {SCENARIOS}")
    cfg = cfg or default_config()
    if rng is None:  # same stream simulate() uses, so build_route(s, k) is the route of simulate(s, k)
        rng = streams(make_rng(seed, scenario), SIM_STREAMS)["route"]
    st = streams(rng, ("route", "map", "anchor"))
    r = st["route"]
    rb = RouteBuilder(psi0=r.uniform(-np.pi, np.pi), v0=0.0, a_lat_max=cfg.sim.a_lat_max_mps2,
                      a_long_max=cfg.sim.a_long_max_mps2)
    _warmup(rb, r, min_s=r.uniform(150.0, 190.0))
    t_feat0_build = rb.t
    _FEATURES[scenario](rb, r)
    t_feat1_build = rb.t
    _tail(rb, r, min_s=r.uniform(70.0, 100.0))
    traj = rb.build(sideslip_gain=cfg.sim.sideslip_gain_rad_per_mps2)
    sp = traj.speed

    def t_of_s(s: float) -> float:
        s_arr = np.array(sp.s_start)
        i = int(np.clip(np.searchsorted(s_arr, s, side="right") - 1, 0, len(sp.T) - 1))
        # invert s(t) within phase i by bisection (monotone)
        lo, hi = sp.t0[i], sp.t0[i + 1]
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            if traj.speed.eval(mid)[0] < s:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)

    tags_t = [(t_of_s(s0), t_of_s(s1), name) for s0, s1, name in rb.tags]
    feat_name = "underpass_zone" if scenario == "underpass" else scenario
    feat_tags = [t for t in tags_t if t[2] == feat_name]
    feature = (feat_tags[0][0], feat_tags[0][1]) if feat_tags else (t_feat0_build, t_feat1_build)
    a = st["anchor"]
    anchor = (float(a.uniform(10.0, 28.0)), float(a.uniform(73.0, 88.0)), float(a.uniform(0.0, 900.0)))
    net = _build_map(traj, scenario, st["map"], cfg)
    return Route(route_id(scenario, seed), scenario, seed, traj, tags_t, feature, list(rb.stops), net, anchor,
                 info={"path_length_m": traj.path.length})
