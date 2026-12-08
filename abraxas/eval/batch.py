"""Seeded multi-process batch runs of simulate + navigate (evaluation only).

Each worker rebuilds its dataset from (scenario, seed, outage spec), so results do not depend on the worker
count or scheduling order. Outputs are returned in input order.
"""

from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from abraxas.config import AbraxasConfig, default_config, from_dict


@dataclass(frozen=True)
class Case:
    scenario: str
    seed: int
    outage: str = "controlled"
    outage_len: float | None = 60.0
    mismatch: bool = False
    nav_opts: dict = field(default_factory=dict)
    cfg_overrides: dict = field(default_factory=dict)  # "section__field": value


def _cfg(base: dict | None, overrides: dict) -> AbraxasConfig:
    cfg = from_dict(base) if base is not None else default_config()
    return cfg.replace(**overrides) if overrides else cfg


def nav_summary(ds, nav) -> dict[str, Any]:
    """Truth-referenced summary of one navigation run (evaluation side only)."""
    from abraxas.nav.navigator import truth_error_state

    L = nav.log.arrays()
    k = np.clip(np.round(L["t"] * nav.fs).astype(int), 0, len(ds["t_imu"]) - 1)
    err_h = np.linalg.norm(L["p"][:, :2] - ds["truth_p"][k, :2], axis=1)
    out: dict[str, Any] = {"route_id": ds.meta["route_id"], "scenario": ds.meta["scenario"], "seed": ds.meta["seed"],
                           "t": L["t"], "err_h": err_h, "mode": L["mode"], "P_pos": L["P_pos"],
                           "stationary": L["stationary"], "truth_speed": ds["truth_speed"][k]}
    o = ds.meta.get("outage")
    out["outage"] = tuple(o) if o else None
    tf, e, P = truth_error_state(ds, nav)
    out["t_full"], out["e_full"], out["P_full"] = tf, e, P
    out["upd"] = {kk: L[kk] for kk in ("upd_t", "upd_name", "upd_nis", "upd_m", "upd_ok")}
    out["mount_err_deg"] = (float(np.degrees(_rot_angle(nav.mount.best[0], ds["C_db"])))
                            if nav.mount.best[0] is not None else np.nan)
    out["mount_converged"] = bool(nav.mount.best[1])
    out["align_t"] = getattr(nav, "align_info", {}).get("t", np.nan)
    out["n_resets"] = nav.n_resets
    return out


def _rot_angle(A, B):
    from abraxas.frames import rotation_angle

    return rotation_angle(A, B)


def run_case(case: Case, base_cfg: dict | None = None) -> dict[str, Any]:
    from abraxas.nav.navigator import NavOptions, run_dataset
    from abraxas.sim.dataset import simulate

    cfg = _cfg(base_cfg, case.cfg_overrides)
    ds, _ = simulate(case.scenario, case.seed, cfg, outage=case.outage, outage_len=case.outage_len,
                     mismatch=case.mismatch)
    nav = run_dataset(ds, cfg, NavOptions(**case.nav_opts))
    return nav_summary(ds, nav)


def _worker(args):
    case, base = args
    return run_case(case, base)


def run_cases(cases: list[Case], cfg: AbraxasConfig | None = None, workers: int | None = None) -> list[dict]:
    base = cfg.to_dict() if cfg is not None else None
    workers = workers or int(os.environ.get("ABRAXAS_WORKERS", "0")) or max(1, (os.cpu_count() or 2) - 1)
    if workers == 1 or len(cases) == 1:
        return [run_case(c, base) for c in cases]
    with ProcessPoolExecutor(max_workers=min(workers, len(cases))) as ex:
        return list(ex.map(_worker, [(c, base) for c in cases]))
