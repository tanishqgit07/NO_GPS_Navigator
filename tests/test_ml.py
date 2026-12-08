"""Milestone 3.2: leakage-proof dataset (ML-05..12). Causality tests ML-01..04 live in test_features.py."""

import numpy as np
import pytest
from sklearn.model_selection import GroupKFold

from abraxas.config import default_config
from abraxas.ml.features import N_FEATURES
from abraxas.ml.train import (
    SPLITS,
    LeakageError,
    build_split,
    check_disjoint,
    load_split,
    routes_of,
    save_split,
    split_of,
    verify_rows,
)
from abraxas.sim.dataset import simulate

MINI = {"train": ["tunnel-00001", "forest-00002"], "val": ["parking-00031"], "test": ["urban_canyon-00045"]}


@pytest.fixture(scope="module")
def mini():
    return {s: build_split(s, routes=r, workers=len(r)) for s, r in MINI.items()}


def test_ml05_zero_route_leakage(mini):
    full = {s: set(routes_of(s)) for s in SPLITS}
    assert all(len(full[s]) == 5 * n for s, n in zip(SPLITS, (30, 10, 10), strict=True))
    for i, a in enumerate(SPLITS):
        for b in SPLITS[i + 1:]:
            assert not full[a] & full[b]
            assert not set(mini[a]["route_id"]) & set(mini[b]["route_id"])
    check_disjoint({s: routes_of(s) for s in SPLITS})


def test_ml06_zero_seed_leakage(mini):
    seeds = {s: set(np.unique(mini[s]["seed"])) for s in SPLITS}
    full = {s: {int(r.rsplit("-", 1)[1]) for r in routes_of(s)} for s in SPLITS}
    for i, a in enumerate(SPLITS):
        for b in SPLITS[i + 1:]:
            assert not seeds[a] & seeds[b] and not full[a] & full[b]


def test_ml07_row_split_integrity(mini):
    for s in SPLITS:
        assert all(split_of(str(r)) == s for r in np.unique(mini[s]["route_id"]))
        verify_rows(mini[s])


def test_ml08_leak_detector_has_teeth(mini):
    with pytest.raises(LeakageError):
        check_disjoint({"train": routes_of("train"), "test": routes_of("test") + ["tunnel-00003"]})
    with pytest.raises(LeakageError):
        build_split("test", routes=["tunnel-00003"], workers=1)
    bad = dict(mini["test"])
    bad["route_id"] = np.r_[bad["route_id"][:-1], ["tunnel-00001"]]
    with pytest.raises(LeakageError):
        verify_rows(bad)


def test_ml09_group_kfold(mini):
    d = mini["train"]
    groups = d["route_id"]
    for tr, va in GroupKFold(n_splits=2).split(d["X"], d["y"], groups):
        assert not set(groups[tr]) & set(groups[va])


def test_ml10_determinism(mini):
    again = build_split("val", routes=MINI["val"], workers=1)
    assert again["hash"] == mini["val"]["hash"]


def test_ml11_target_sanity(mini):
    d = mini["train"]
    for rid in MINI["train"]:
        sc, seed = rid.rsplit("-", 1)
        ds, _ = simulate(sc, int(seed), outage="training")
        m = d["route_id"] == rid
        k = np.round(d["t"][m] * 100).astype(int)
        assert np.array_equal(d["y"][m], ds["truth_v_fwd"][k])
        # |forward body speed| = speed up to the simulated sideslip (<= 0.02 m/s); routes have no reverse segments
        assert np.allclose(np.abs(d["y"][m]), ds["truth_speed"][k], rtol=0, atol=0.02)
        assert np.all(d["y"][m] >= -1e-9)
    assert d["X"].shape[1] == N_FEATURES and len(d["y"]) > 1000
    assert np.all(d["t_since_loss"] > default_config().fusion.t_aid_s)


def test_ml12_offline_build(no_network, tmp_path):
    d = build_split("val", routes=["forest-00033"], workers=1)
    save_split(d, tmp_path)
    back = load_split("val", tmp_path)
    assert back["hash"] == d["hash"] and np.array_equal(back["X"], d["X"], equal_nan=True)


def test_load_missing_dataset_is_clear(tmp_path):
    with pytest.raises(FileNotFoundError, match="build-only"):
        load_split("train", tmp_path)
