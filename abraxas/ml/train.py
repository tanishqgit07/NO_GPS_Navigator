"""Speed-model dataset building, training, interval calibration and evaluation (MATH.md §10).

Split rule (P-11): per scenario, seeds 0-29 train, 30-39 validation, 40-49 test. ``split_of`` is the only split
function in the code base; every row carries its route id, so leakage is checked by construction and by tests.
"""

from __future__ import annotations

import hashlib
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from abraxas.config import SCENARIOS, AbraxasConfig, config_hash, default_config, from_dict
from abraxas.ml.features import FEATURE_NAMES, FEATURE_VERSION

SPLITS = ("train", "val", "test")
ARRAY_KEYS = ("X", "y", "route_id", "seed", "scenario", "t", "nav_speed", "t_since_loss")


class LeakageError(RuntimeError):
    """A route or seed appears in more than one split."""


def route_id(scenario: str, seed: int) -> str:
    return f"{scenario}-{int(seed):05d}"


def parse_route_id(rid: str) -> tuple[str, int]:
    scenario, seed = rid.rsplit("-", 1)
    if scenario not in SCENARIOS:
        raise ValueError(f"unknown scenario in route id {rid!r}")
    return scenario, int(seed)


def split_of(rid: str, cfg: AbraxasConfig | None = None) -> str:
    """The split a route belongs to (the only split function in the code base)."""
    ev = (cfg or default_config()).eval
    _, seed = parse_route_id(rid)
    for name, (a, b) in zip(SPLITS, (ev.train_seeds, ev.val_seeds, ev.test_seeds), strict=True):
        if a <= seed < b:
            return name
    raise ValueError(f"seed {seed} of {rid!r} is in no split")


def routes_of(split: str, cfg: AbraxasConfig | None = None) -> list[str]:
    ev = (cfg or default_config()).eval
    a, b = dict(zip(SPLITS, (ev.train_seeds, ev.val_seeds, ev.test_seeds), strict=True))[split]
    return [route_id(sc, s) for sc in ev.scenarios for s in range(a, b)]


def check_disjoint(route_sets: dict[str, list[str] | np.ndarray], cfg: AbraxasConfig | None = None) -> None:
    """Raise LeakageError unless routes and seeds are pairwise disjoint and every route maps to its split."""
    sets = {k: set(map(str, v)) for k, v in route_sets.items()}
    names = list(sets)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            if sets[a] & sets[b]:
                raise LeakageError(f"routes in both {a} and {b}: {sorted(sets[a] & sets[b])[:5]}")
            sa = {parse_route_id(r)[1] for r in sets[a]}
            sb = {parse_route_id(r)[1] for r in sets[b]}
            if sa & sb:
                raise LeakageError(f"seeds in both {a} and {b}: {sorted(sa & sb)[:5]}")
    for name, rs in sets.items():
        bad = [r for r in rs if split_of(r, cfg) != name]
        if bad:
            raise LeakageError(f"{len(bad)} routes stored under {name} belong elsewhere, e.g. {bad[0]}")


# ---------------------------------------------------------------------------------------------- rows of one route
def route_rows(scenario: str, seed: int, cfg_dict: dict | None = None) -> dict[str, np.ndarray]:
    """Run the R1 navigator (no ML) over a training-outage simulation; one row per 10 Hz tick in GNSS denial."""
    from abraxas.nav.navigator import NavOptions, run_dataset
    from abraxas.sim.dataset import simulate

    cfg = from_dict(cfg_dict) if cfg_dict is not None else default_config()
    ds, _ = simulate(scenario, seed, cfg, outage="training")
    t_aid = cfg.fusion.t_aid_s
    X, k_rows, nav_v, since = [], [], [], []

    def hook(nav, k):
        if nav.eskf is None or not nav.features.ready or nav.t - nav._last_gnss_accept_t <= t_aid:
            return
        ctx = nav.context()
        X.append(nav.features.compute(ctx))
        k_rows.append(k)
        nav_v.append(nav.forward_speed())
        since.append(ctx.t_since_gnss_loss_s)

    run_dataset(ds, cfg, NavOptions(features=True), hooks=[hook])
    k = np.asarray(k_rows, dtype=int)
    n = len(k)
    return {
        "X": np.asarray(X, dtype=float).reshape(n, len(FEATURE_NAMES)),
        "y": ds["truth_v_fwd"][k].astype(float),
        "route_id": np.array([route_id(scenario, seed)] * n),
        "seed": np.full(n, seed, dtype=int),
        "scenario": np.array([scenario] * n),
        "t": ds["t_imu"][k].astype(float),
        "nav_speed": np.asarray(nav_v, dtype=float),
        "t_since_loss": np.asarray(since, dtype=float),
    }


def _route_worker(args):
    return route_rows(*args)


def _hash_arrays(d: dict[str, np.ndarray]) -> str:
    h = hashlib.sha256()
    for k in ARRAY_KEYS:
        a = np.ascontiguousarray(d[k])
        h.update(k.encode())
        h.update(a.tobytes() if a.dtype.kind != "U" else "\x00".join(a.tolist()).encode())
    return h.hexdigest()


def build_split(split: str, cfg: AbraxasConfig | None = None, routes: list[str] | None = None,
                workers: int | None = None) -> dict[str, Any]:
    """Feature table of one split. ``routes`` restricts it to a subset (tests); they must belong to the split."""
    cfg = cfg or default_config()
    routes = routes if routes is not None else routes_of(split, cfg)
    bad = [r for r in routes if split_of(r, cfg) != split]
    if bad:
        raise LeakageError(f"{bad[0]} requested for split {split!r} but belongs to {split_of(bad[0], cfg)!r}")
    jobs = [(*parse_route_id(r), cfg.to_dict()) for r in routes]
    workers = workers or int(os.environ.get("ABRAXAS_WORKERS", "0")) or max(1, (os.cpu_count() or 2) - 1)
    if workers == 1 or len(jobs) == 1:
        parts = [_route_worker(j) for j in jobs]
    else:
        with ProcessPoolExecutor(max_workers=min(workers, len(jobs))) as ex:
            parts = list(ex.map(_route_worker, jobs))
    out = {k: np.concatenate([p[k] for p in parts]) for k in ARRAY_KEYS}
    out["split"] = split
    out["routes"] = list(routes)
    out["feature_version"] = FEATURE_VERSION
    out["hash"] = _hash_arrays(out)
    return out


def verify_rows(data: dict[str, Any], cfg: AbraxasConfig | None = None) -> None:
    """Every row's route maps to the table's split (ML-07)."""
    split = data["split"]
    bad = {r for r in np.unique(data["route_id"]) if split_of(str(r), cfg) != split}
    if bad:
        raise LeakageError(f"rows of {sorted(bad)[:3]} found in split {split!r}")


def save_split(data: dict[str, Any], out_dir: str | Path, cfg: AbraxasConfig | None = None) -> Path:
    cfg = cfg or default_config()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{data['split']}.npz"
    np.savez_compressed(path, **{k: data[k] for k in ARRAY_KEYS})
    manifest = {"split": data["split"], "routes": data["routes"], "n_rows": int(len(data["y"])),
                "feature_version": data["feature_version"], "feature_names": list(FEATURE_NAMES),
                "hash": data["hash"], "config_hash": config_hash(cfg), "label": "SIMULATION"}
    (out / f"{data['split']}.manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    return path


def load_split(split: str, data_dir: str | Path, cfg: AbraxasConfig | None = None) -> dict[str, Any]:
    d = Path(data_dir)
    path = d / f"{split}.npz"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: build the datasets first with `abraxas train --build-only`")
    man = json.loads((d / f"{split}.manifest.json").read_text(encoding="utf-8"))
    with np.load(path, allow_pickle=False) as z:
        data: dict[str, Any] = {k: z[k] for k in ARRAY_KEYS}
    data.update(split=split, routes=man["routes"], feature_version=man["feature_version"], hash=man["hash"])
    if man["feature_version"] != FEATURE_VERSION:
        raise ValueError(f"{path} has features v{man['feature_version']}, code has v{FEATURE_VERSION}: rebuild")
    if _hash_arrays(data) != man["hash"]:
        raise ValueError(f"{path} does not match its manifest hash")
    verify_rows(data, cfg)
    return data


def build_all(out_dir: str | Path, cfg: AbraxasConfig | None = None, splits=SPLITS) -> dict[str, dict]:
    cfg = cfg or default_config()
    check_disjoint({s: routes_of(s, cfg) for s in SPLITS}, cfg)
    res = {}
    for s in splits:
        res[s] = build_split(s, cfg)
        verify_rows(res[s], cfg)
        save_split(res[s], out_dir, cfg)
    return res
