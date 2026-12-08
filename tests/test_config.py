import dataclasses
import subprocess
import sys

import numpy as np
import pytest

from abraxas.config import (
    child_rng,
    config_hash,
    default_config,
    from_dict,
    make_rng,
    run_metadata,
    streams,
)


def test_cfg01_default_builds():
    cfg = default_config()
    assert cfg.sim.imu_rate_hz == 100.0 and cfg.eval.test_seeds == (40, 50)


def test_cfg02_frozen():
    cfg = default_config()
    with pytest.raises(dataclasses.FrozenInstanceError):
        cfg.sim.imu_rate_hz = 50.0  # type: ignore[misc]


def test_cfg03_roundtrip():
    cfg = default_config()
    assert from_dict(cfg.to_dict()) == cfg


def test_cfg04_unknown_key():
    d = default_config().to_dict()
    d["sim"]["typo"] = 1
    with pytest.raises(ValueError, match="typo"):
        from_dict(d)


def test_cfg05_hash_stable_across_process():
    h = config_hash(default_config())
    assert h == config_hash(default_config())
    code = "from abraxas.config import config_hash, default_config; print(config_hash(default_config()))"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == h


def test_cfg06_hash_sensitive_to_one_ulp():
    cfg = default_config()
    cfg2 = cfg.replace(sim__imu_rate_hz=float(np.nextafter(100.0, 200.0)))
    assert config_hash(cfg) != config_hash(cfg2)


def test_cfg07_same_seed_same_stream():
    assert np.array_equal(make_rng(7).normal(size=1000), make_rng(7).normal(size=1000))


def test_cfg08_children_independent_and_reproducible():
    a = streams(make_rng(3), ("x", "y"))
    b = streams(make_rng(3), ("x", "y"))
    xa, ya = a["x"].normal(size=10), a["y"].normal(size=10)
    assert np.array_equal(xa, b["x"].normal(size=10)) and np.array_equal(ya, b["y"].normal(size=10))
    assert not np.array_equal(xa, ya)
    assert not np.array_equal(child_rng(make_rng(1)).normal(size=4), child_rng(make_rng(2)).normal(size=4))


@pytest.mark.parametrize("bad", [-1, 1.5, "3", True])
def test_cfg09_bad_seed(bad):
    with pytest.raises(ValueError):
        make_rng(bad)


def test_cfg10_metadata_label():
    md = run_metadata(default_config(), 1)
    assert md["label"] == "SIMULATION" and md["seed"] == 1 and len(md["config_hash"]) == 64
