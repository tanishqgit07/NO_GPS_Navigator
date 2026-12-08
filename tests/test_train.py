"""Milestone 3.4: training, selection on val only, conformal calibration (TR-01..08). Tiny data, smoke scale."""

import json

import numpy as np
import pytest

from abraxas.cli import main
from abraxas.ml import train as T

TINY = {"train": ["tunnel-00006", "urban_canyon-00007"], "val": ["forest-00031", "parking-00037"],
        "test": ["underpass-00041", "tunnel-00048"]}


@pytest.fixture(scope="module")
def data_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("ml")
    for s, r in TINY.items():
        T.save_split(T.build_split(s, routes=r, workers=len(r)), d)
    return d


@pytest.fixture
def small_grid(monkeypatch):
    monkeypatch.setattr(T, "GRID_N", (10, 20))
    return [(0.1, 2)]


def _train(data_dir, out, grid, final=False):
    with pytest.warns(UserWarning, match="training routes"):
        return T.train_and_select(data_dir, out, seed=3, final=final, grid=grid, workers=3)


def test_tr01_selection_never_touches_test(data_dir, tmp_path, small_grid, monkeypatch):
    seen = []
    orig = T.load_split

    def spy(split, *a, **k):
        seen.append(split)
        return orig(split, *a, **k)

    monkeypatch.setattr(T, "load_split", spy)
    meta = _train(data_dir, tmp_path / "a", small_grid)
    assert "test" not in seen and not meta["test_evaluated"] and "test" not in meta
    seen.clear()
    meta = _train(data_dir, tmp_path / "b", small_grid, final=True)
    assert seen.count("test") == 1 and meta["test_evaluated"]


def test_tr02_cqr_coverage_on_calibration_split(data_dir, tmp_path, small_grid):
    meta = _train(data_dir, tmp_path, small_grid)
    assert meta["val_calibration"]["coverage_cqr"] >= 0.8
    assert meta["val_selection_seeds"] == [31] and meta["val_calibration_seeds"] == [37]


def test_tr03_tr04_test_metrics_recorded(data_dir, tmp_path, small_grid):
    meta = _train(data_dir, tmp_path, small_grid, final=True)
    t = meta["test"]
    assert 0 <= t["coverage_cqr"] <= 1 and t["by_time_since_loss"]
    est, lo, hi = t["model_minus_B1"]
    assert lo <= est <= hi
    on_disk = json.loads((tmp_path / "speed_q.meta.json").read_text())
    assert on_disk["test_evaluated"] and on_disk["summary"]["test_coverage"] == t["coverage_cqr"]


def test_tr05_meta_complete(data_dir, tmp_path, small_grid):
    meta = _train(data_dir, tmp_path, small_grid)
    for k in ("config_hash", "manifests", "label", "git_commit", "selected", "cqr", "feature_version"):
        assert k in meta, k
    assert meta["label"] == "SIMULATION" and meta["manifests"]["train"]["hash"]


def test_tr06_end_to_end_determinism(data_dir, tmp_path, small_grid):
    a = _train(data_dir, tmp_path / "a", small_grid)
    b = _train(data_dir, tmp_path / "b", small_grid)
    assert json.dumps(a, default=float) == json.dumps(b, default=float)
    with np.load(tmp_path / "a" / "speed_q.npz") as x, np.load(tmp_path / "b" / "speed_q.npz") as y:
        assert all(np.array_equal(x[k], y[k]) for k in x.files)


def test_tr07_tiny_data_smoke_warns(data_dir, tmp_path, small_grid):
    meta = _train(data_dir, tmp_path, small_grid)  # _train asserts the low-data warning
    assert (tmp_path / "speed_q.npz").exists() and meta["train_rows_used"] > 0


def test_tr08_missing_dataset(tmp_path, capsys):
    rc = main(["train", "--data", str(tmp_path / "nothing"), "--out", str(tmp_path / "m")])
    assert rc == 2 and "--build" in capsys.readouterr().err
