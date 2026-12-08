import hashlib
import subprocess
import sys

import numpy as np
import pytest

from abraxas.config import SCENARIOS, default_config, make_rng
from abraxas.sim.dataset import SimDataset, simulate
from abraxas.sim.road_network import build_route
from abraxas.sim.sensor_model import sample_mount
from abraxas.sim.verify import roundtrip


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_sim01_noise_free_physics_roundtrip(scenario):
    r = build_route(scenario, 0)
    C = sample_mount(make_rng(1), default_config().mount)
    res = roundtrip(r.trajectory, C, r.feature[0] - 20.0, r.feature[0] + 40.0)
    print(scenario, res["pos_err_max_m"], res["vel_err_max_mps"], res["att_err_max_rad"])
    assert res["pos_err_max_m"] <= 1e-6
    assert res["vel_err_max_mps"] <= 1e-6
    assert res["att_err_max_rad"] <= 1e-6
    assert res["quat_norm_drift"] < 1e-10


def test_sim02_gravity_bug_detected():
    r = build_route("tunnel", 0)
    res = roundtrip(r.trajectory, sample_mount(make_rng(1), default_config().mount), 200.0, 210.0,
                    error_scale={"gravity": -1.0})
    assert res["pos_err_max_m"] > 1.0


def test_sim03_transpose_bug_detected():
    r = build_route("forest", 0)
    res = roundtrip(r.trajectory, sample_mount(make_rng(1), default_config().mount), 200.0, 210.0,
                    error_scale={"transpose": True})
    assert res["pos_err_max_m"] > 1.0


def test_sim04_save_load(tmp_path):
    ds, _ = simulate("underpass", 3)
    ds.save(tmp_path)
    back = SimDataset.load(tmp_path / f"{ds.meta['name']}.npz")
    assert back.meta == ds.meta
    for k, v in ds.arrays.items():
        assert np.array_equal(v, back.arrays[k], equal_nan=v.dtype.kind == "f"), k


def test_sim05_schema_violation(tmp_path):
    ds, _ = simulate("underpass", 3)
    ds.arrays.pop("f_d")
    ds.save(tmp_path)
    with pytest.raises(ValueError, match="f_d"):
        SimDataset.load(tmp_path / f"{ds.meta['name']}.npz")


def test_sim06_cli(tmp_path):
    out = subprocess.run([sys.executable, "-m", "abraxas", "sim", "--scenario", "parking", "--seed", "2",
                          "--out", str(tmp_path)], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    files = sorted(p.name for p in tmp_path.iterdir())
    assert files == ["parking-00002_natural.json", "parking-00002_natural.npz"]
    assert "SIMULATION" in (tmp_path / files[0]).read_text()


def test_sim07_determinism_across_processes(tmp_path):
    hashes = []
    for i in range(2):
        d = tmp_path / str(i)
        subprocess.run([sys.executable, "-m", "abraxas", "sim", "--scenario", "forest", "--seed", "5",
                        "--outage", "controlled", "--blackout", "60", "--out", str(d)], check=True)
        ds = SimDataset.load(next(d.glob("*.npz")))
        hashes.append(ds.content_hash())
    assert hashes[0] == hashes[1]
    assert hashlib.sha256(b"x").hexdigest() != hashes[0]


def test_sim08_offline(no_network):
    simulate("tunnel", 8)
    simulate("urban_canyon", 8, outage="controlled", outage_len=30)
