"""One-call simulation of a route and its sensor streams, plus the on-disk dataset format."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from abraxas.config import SIM_STREAMS, AbraxasConfig, config_hash, default_config, make_rng, streams
from abraxas.frames import G_N, LocalTangentPlane
from abraxas.sim.outage import GnssState, Timeline, controlled_outage, schedule_from_tags, training_outages
from abraxas.sim.road_network import RoadNetwork, Route, build_route
from abraxas.sim.sensor_model import generate_gnss, generate_imu, ideal_body, sample_mount

TRUTH_KEYS = ("p", "v", "q_bn", "omega_b", "heading", "pitch", "speed", "v_fwd", "s")
REQUIRED = ("t_imu", "f_d", "w_d", "t_gnss", "lat", "lon", "h", "acc_h", "acc_v", "gnss_speed", "gnss_course",
            "C_db", "anchor", "tl_t0", "tl_t1", "tl_state") + tuple(f"truth_{k}" for k in TRUTH_KEYS)


@dataclass
class SimDataset:
    arrays: dict[str, np.ndarray]
    meta: dict[str, Any] = field(default_factory=dict)

    def __getitem__(self, k: str) -> np.ndarray:
        return self.arrays[k]

    @property
    def network(self) -> RoadNetwork:
        return RoadNetwork.from_arrays(self.arrays)

    @property
    def ltp(self) -> LocalTangentPlane:
        a = self.arrays["anchor"]
        return LocalTangentPlane(a[0], a[1], a[2])

    @property
    def timeline(self) -> Timeline:
        a = self.arrays
        iv = [(float(x), float(y), int(s)) for x, y, s in zip(a["tl_t0"], a["tl_t1"], a["tl_state"], strict=True)]
        out = self.meta.get("outage")
        return Timeline(float(self.meta["duration"]), iv, tuple(out) if out else None)

    def save(self, directory: str | Path) -> Path:
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        stem = self.meta["name"]
        np.savez_compressed(d / f"{stem}.npz", **self.arrays)
        (d / f"{stem}.json").write_text(json.dumps(self.meta, indent=2, sort_keys=True), encoding="utf-8")
        return d / f"{stem}.npz"

    @classmethod
    def load(cls, path: str | Path) -> SimDataset:
        p = Path(path)
        with np.load(p.with_suffix(".npz")) as z:
            arrays = {k: z[k] for k in z.files}
        missing = [k for k in REQUIRED if k not in arrays]
        if missing:
            raise ValueError(f"dataset {p} is missing keys: {missing}")
        if arrays["f_d"].dtype != np.float64:
            raise ValueError("f_d must be float64")
        meta = json.loads(p.with_suffix(".json").read_text(encoding="utf-8"))
        return cls(arrays, meta)

    def content_hash(self) -> str:
        import hashlib

        h = hashlib.sha256()
        for k in sorted(self.arrays):
            h.update(k.encode())
            h.update(np.ascontiguousarray(self.arrays[k]).tobytes())
        return h.hexdigest()


def perturb_noise(cfg: AbraxasConfig, rng: np.random.Generator, factor: float) -> AbraxasConfig:
    """Mismatch world: scale every simulator noise magnitude by an independent U(1-f, 1+f) draw."""
    import dataclasses

    def scale(section):
        upd = {}
        for f in dataclasses.fields(section):
            v = getattr(section, f.name)
            if (isinstance(v, float) and not f.name.endswith(("_tau_s", "radius_m", "_hz", "_rpm", "_mps"))
                    and f.name != "final_drive" and v > 0):
                upd[f.name] = v * float(rng.uniform(1 - factor, 1 + factor))
        return dataclasses.replace(section, **upd)

    return dataclasses.replace(cfg, imu=scale(cfg.imu), gnss=scale(cfg.gnss))


def simulate(scenario: str, seed: int, cfg: AbraxasConfig | None = None, outage: str = "natural",
             outage_len: float | None = None, mismatch: bool = False) -> tuple[SimDataset, Route]:
    """Simulate one route.  ``outage``: ``natural`` (from tags) or ``controlled`` (exact length at feature start)."""
    cfg = cfg or default_config()
    st = streams(make_rng(seed, scenario), SIM_STREAMS)
    route = build_route(scenario, seed, cfg, rng=st["route"])
    sim_cfg = perturb_noise(cfg, st["mismatch"], cfg.eval.mismatch_factor) if mismatch else cfg
    C_db = sample_mount(st["mount"], cfg.mount)
    dt = 1.0 / cfg.sim.imu_rate_hz
    t_imu = np.arange(0.0, route.duration, dt)
    truth = route.trajectory.truth(t_imu)
    imu = generate_imu(t_imu, truth, C_db, sim_cfg.imu, st["imu"])
    f_ideal_b, w_ideal_b = ideal_body(truth)
    f_ideal_d, w_ideal_d = f_ideal_b @ C_db, w_ideal_b @ C_db

    if outage == "natural":
        tl = schedule_from_tags(route.tags, route.duration, st["outage"], cfg.outage,
                                sim_cfg.gnss.degraded_dropout_rate_per_s, sim_cfg.gnss.degraded_dropout_len_s)
    elif outage == "controlled":
        if outage_len is None:
            raise ValueError("controlled outage needs outage_len")
        tl = controlled_outage(route.tags, route.duration, route.feature[0], float(outage_len), st["outage"],
                               cfg.outage)
    elif outage == "training":
        tl = training_outages(route.tags, route.duration, st["outage"], cfg.outage,
                              sim_cfg.gnss.degraded_dropout_rate_per_s, sim_cfg.gnss.degraded_dropout_len_s)
    elif outage == "none":
        tl = Timeline(route.duration, [])
    else:
        raise ValueError(f"unknown outage mode {outage!r}")
    tl.check()

    off = float(st["gnss_grid"].uniform(0.0, 1.0 / cfg.sim.gnss_rate_hz))
    t_g = np.arange(off, route.duration, 1.0 / cfg.sim.gnss_rate_hz)
    g_truth = route.trajectory.truth(t_g)
    state = tl.state_at(t_g)
    infl = tl.inflation_at(t_g, cfg.outage.reacq_inflation, cfg.outage.reacq_decay_s)
    ltp = LocalTangentPlane(*route.anchor)
    gnss = generate_gnss(t_g, g_truth, ltp, infl, state != GnssState.DENIED, state == GnssState.DEGRADED, state,
                         sim_cfg.gnss, st["gnss"])

    arrays: dict[str, np.ndarray] = {
        "t_imu": t_imu, "f_d": imu.f_d, "w_d": imu.w_d, "true_ba_d": imu.ba_d, "true_bg_d": imu.bg_d,
        # effective sensor errors (bias + scale x ideal signal): the quantity the filter's bias states observe
        "true_ba_eff_d": imu.ba_d + imu.S_a * f_ideal_d, "true_bg_eff_d": imu.bg_d + imu.S_g * w_ideal_d,
        "true_Sa": np.asarray(imu.S_a), "true_Sg": np.asarray(imu.S_g),
        # bias + scale x gravity reaction (persistent): the part an accelerometer-bias state can track
        "true_ba_grav_d": imu.ba_d + imu.S_a * np.einsum("nji,j->ni", truth.C_bn @ C_db, -G_N),
        "t_gnss": gnss.t, "lat": gnss.lat, "lon": gnss.lon, "h": gnss.h, "acc_h": gnss.acc_h, "acc_v": gnss.acc_v,
        "gnss_speed": gnss.speed, "gnss_course": gnss.course, "gnss_err_enu": gnss.err_enu,
        "gnss_state": gnss.state.astype(np.int8),
        "C_db": C_db, "anchor": np.array(route.anchor),
        "tl_t0": np.array([a for a, _, _ in tl.intervals], dtype=float),
        "tl_t1": np.array([b for _, b, _ in tl.intervals], dtype=float),
        "tl_state": np.array([s for _, _, s in tl.intervals], dtype=np.int8),
        "stops": np.array(route.stops, dtype=float).reshape(-1, 2),
    }
    for k in TRUTH_KEYS:
        arrays[f"truth_{k}"] = getattr(truth, k)
    arrays.update(route.network.to_arrays())
    name = f"{route.route_id}_{outage}" + (f"{int(outage_len)}" if outage_len else "") + ("_mm" if mismatch else "")
    meta = {
        "name": name, "route_id": route.route_id, "scenario": scenario, "seed": int(seed),
        "duration": route.duration, "feature": list(route.feature), "tags": [list(t) for t in route.tags],
        "outage_mode": outage, "outage_len": outage_len, "outage": list(tl.outage) if tl.outage else None,
        "mismatch": mismatch, "config_hash": config_hash(cfg), "label": "SIMULATION",
    }
    return SimDataset(arrays, meta), route
