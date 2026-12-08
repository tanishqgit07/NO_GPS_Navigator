"""Milestone 4.4: five-rung ablation ladder (ABL-01..08). Quick grid and a tiny model."""

import json

import numpy as np
import pytest

from abraxas.eval.ablation import COLUMNS, AblationError, read_csv, run_ablation, summarize
from abraxas.ml import train as T
from abraxas.ml.train import LeakageError


@pytest.fixture(scope="module")
def tiny_model(tmp_path_factory):
    d = tmp_path_factory.mktemp("abl")
    for s, r in {"train": ["urban_canyon-00010", "forest-00012"], "val": ["parking-00033", "tunnel-00038"]}.items():
        T.save_split(T.build_split(s, routes=r, workers=len(r)), d / "data")
    orig = T.GRID_N
    T.GRID_N = (10, 20)
    try:
        with pytest.warns(UserWarning):
            T.train_and_select(d / "data", d / "models", seed=1, grid=[(0.1, 2)], workers=3)
    finally:
        T.GRID_N = orig
    return d / "models" / "speed_q.npz"


@pytest.fixture(scope="module")
def quick(tiny_model, tmp_path_factory):
    out = tmp_path_factory.mktemp("q")
    p, s = run_ablation(out, tiny_model, quick=True, workers=2, git_commit="test")
    return read_csv(p), p, s


def test_abl01_quick_ladder(quick):
    rows, _, _ = quick
    assert len(rows) == 5 * 2 and sorted({r["rung"] for r in rows}) == [0, 1, 2, 3, 4]
    print("ABL-01 quick e_end_m by rung:", {r["rung"]: round(r["e_end_m"], 2) for r in rows if r["seed"] == 40})


def test_abl02_same_stream_across_rungs(quick):
    rows, _, _ = quick
    for s in (40, 41):
        assert len({r["stream_hash"] for r in rows if r["seed"] == s}) == 1


def test_abl03_worker_count_invariance(tiny_model, tmp_path):
    a, _ = run_ablation(tmp_path / "a", tiny_model, rungs=(0, 2, 3), quick=True, workers=1, git_commit="x")
    b, _ = run_ablation(tmp_path / "b", tiny_model, rungs=(0, 2, 3), quick=True, workers=3, git_commit="x")
    assert a.read_bytes() == b.read_bytes()


def test_abl04_leakage_guard(tiny_model, tmp_path):
    bad = tmp_path / "speed_q.npz"
    bad.write_bytes(tiny_model.read_bytes())
    meta = json.loads(tiny_model.with_suffix(".meta.json").read_text())
    meta["manifests"]["train"]["routes"].append("tunnel-00040")
    bad.with_suffix(".meta.json").write_text(json.dumps(meta))
    with pytest.raises(LeakageError):
        run_ablation(tmp_path / "o", bad, rungs=(3,), quick=True, workers=1)


def test_abl05_rung0_flags(quick):
    rows, _, _ = quick
    for r in rows:
        if r["rung"] in (0, 1):
            assert r["n_zupt"] == r["n_nhc"] == 0
        if r["rung"] < 3:
            assert r["n_ml_accept"] + r["n_ml_downweight"] + r["n_ml_reject"] == 0
        if r["rung"] < 4:
            assert r["n_map_update"] + r["n_map_ambiguous"] + r["n_map_offroad"] == 0
        if r["rung"] >= 3:
            assert r["n_ml_accept"] + r["n_ml_downweight"] + r["n_ml_reject"] > 0  # ran and was gated


def test_abl06_paired_ci_logic():
    rows = []
    rng = np.random.default_rng(0)  # test data only
    for s in range(10):
        base = 20.0 + rng.normal()
        for rung, val in ((0, base), (1, base - 5.0 + 0.1 * rng.normal()), (2, base - 5.0 + 0.1 * rng.normal())):
            r = {"world": "matched", "rung": rung, "scenario": "tunnel", "outage_s": 60.0, "seed": s}
            for m in ("e_end_m", "drift_pct", "cep50_outage_m", "cep95_outage_m", "ate_route_m",
                      "course_rmse_outage_deg", "ttr_s", "cov_95_outage"):
                r[m] = val
            rows.append(r)
    summ = {(x["rung"], x["metric"]): x for x in summarize(rows)}
    assert summ[(1, "e_end_m")]["verdict_vs_prev"] == "improves"
    v2 = summ[(2, "e_end_m")]
    assert v2["diff_prev_lo"] <= 0 <= v2["diff_prev_hi"]
    assert v2["verdict_vs_prev"] == "no significant difference measured"


def test_abl07_schema(quick):
    _, p, s = quick
    header = p.read_text(encoding="utf-8").splitlines()[0].split(",")
    assert header == COLUMNS
    assert all(r["label"] == "SIMULATION" for r in read_csv(p))
    assert s.read_text(encoding="utf-8").startswith("world,rung,scenario,outage_s,metric")


def test_abl08_missing_model(tmp_path):
    with pytest.raises(AblationError, match="--rungs 0,1,2"):
        run_ablation(tmp_path, tmp_path / "none.npz", rungs=(0, 3), quick=True, workers=1)
    p, _ = run_ablation(tmp_path, tmp_path / "none.npz", rungs=(0, 1, 2), quick=True, workers=2, git_commit="x")
    assert len(read_csv(p)) == 3 * 2
