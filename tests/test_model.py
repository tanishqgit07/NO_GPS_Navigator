"""Milestone 3.3: quantile GBT with pure-NumPy inference (MDL-01..09)."""

import importlib.util

import numpy as np
import pytest

from abraxas.config import make_rng
from abraxas.ml.features import IDX, N_FEATURES
from abraxas.ml.model import META_KEYS, TREE_KEYS, NumpyQuantileModel, QuantileSpeedModel, apply_impute, measure_latency
from abraxas.ml.train import build_split

PARAMS = dict(n_estimators=40, learning_rate=0.1, max_depth=3, subsample=0.8, min_samples_leaf=20)


@pytest.fixture(scope="module")
def data():
    tr = build_split("train", routes=["urban_canyon-00004", "tunnel-00005"], workers=2)
    va = build_split("val", routes=["forest-00032"], workers=1)
    return tr, va


@pytest.fixture(scope="module")
def trained(data, tmp_path_factory):
    tr, _ = data
    m = QuantileSpeedModel(seed=7, **PARAMS).fit(tr["X"], tr["y"])
    path = m.export_numpy(tmp_path_factory.mktemp("m") / "speed_q.npz", manifest_hash=tr["hash"])
    return m, path


def test_mdl01_numpy_equals_sklearn(data, trained):
    _, va = data
    m, path = trained
    nm = NumpyQuantileModel.load(path)
    a = m.predict_raw(va["X"])
    b = nm.predict_raw(va["X"])
    print(f"MDL-01 max |numpy - sklearn| = {np.abs(a - b).max():.3e} over {len(a)} val rows")
    assert np.abs(a - b).max() <= 1e-12


def test_mdl02_monotone_on_adversarial_input(trained):
    _, path = trained
    nm = NumpyQuantileModel.load(path)
    rng = make_rng(2)
    X = rng.normal(scale=50.0, size=(5000, N_FEATURES))
    X[rng.random(X.shape) < 0.1] = np.nan
    X[:10] = np.inf
    q = nm.predict(X)
    assert np.all(np.isfinite(q)) and np.all(np.diff(q, axis=1) >= 0)


def test_mdl03_crossing_diagnostic(data, trained):
    _, va = data
    m, _ = trained
    m.predict(va["X"])
    print(f"MDL-03 pre-sort crossing rate on val: {m.crossing_rate:.4f}")
    assert 0.0 <= m.crossing_rate <= 1.0


def test_mdl04_feature_version_mismatch(data, trained):
    _, va = data
    nm = NumpyQuantileModel.load(trained[1])
    with pytest.raises(ValueError, match="features v"):
        nm.predict(va["X"][:5], feature_version="0")
    with pytest.raises(ValueError, match="features"):
        nm.predict(va["X"][:5, :-1])


def test_mdl05_nan_parity(data, trained):
    _, va = data
    m, path = trained
    nm = NumpyQuantileModel.load(path)
    X = va["X"][:500].copy()
    for n in ("fbx_mean", "fby_mean", "wbz_mean", "fbz_std", "last_gnss_speed_mps"):
        X[::2, IDX[n]] = np.nan
    assert np.isnan(X).any()
    assert np.abs(m.predict_raw(X) - nm.predict_raw(X)).max() <= 1e-12
    Xi = apply_impute(X, nm.impute)
    assert np.array_equal(nm.predict_raw(X), nm.predict_raw(Xi))


def test_mdl06_training_determinism(data, trained, tmp_path):
    tr, _ = data
    m2 = QuantileSpeedModel(seed=7, **PARAMS).fit(tr["X"], tr["y"])
    p2 = m2.export_numpy(tmp_path / "again.npz", manifest_hash=tr["hash"])
    with np.load(trained[1]) as a, np.load(p2) as b:
        assert a.files == b.files
        for k in a.files:
            assert np.array_equal(a[k], b[k]), k


def test_mdl07_onnx_parity(data, trained, tmp_path):
    if importlib.util.find_spec("onnxruntime") is None or importlib.util.find_spec("skl2onnx") is None:
        pytest.skip("N/A: the [onnx] extra is not installed")
    import onnxruntime as ort

    _, va = data
    m, path = trained
    nm = NumpyQuantileModel.load(path)
    Xi = apply_impute(va["X"], nm.impute).astype(np.float32)
    ref = nm.predict_raw(va["X"])
    fr = []
    for j, p in enumerate(m.export_onnx(tmp_path)):
        s = ort.InferenceSession(str(p), providers=["CPUExecutionProvider"])
        out = s.run(None, {"X": Xi})[0].ravel()
        fr.append(float(np.mean(np.abs(out - ref[:, j]) > 1e-4)))
    print(f"MDL-07 fraction of val rows with |onnx - numpy| > 1e-4 m/s per quantile: {fr}")
    assert max(fr) < 0.05


def test_mdl08_artifact_has_no_training_data(trained):
    with np.load(trained[1]) as z:
        keys = set(z.files)
    allowed = set(META_KEYS) | {f"m{i}_{k}" for i in range(3) for k in TREE_KEYS}
    assert keys <= allowed and not keys & {"X", "y", "route_id", "t"}


def test_mdl09_latency(data, trained, tmp_path):
    tr, _ = data
    nm = NumpyQuantileModel.load(trained[1])
    X = np.tile(tr["X"], (int(np.ceil(10000 / len(tr["X"]))), 1))[:10000]
    res = measure_latency(nm, X, tmp_path / "latency.csv", n_single=500)
    print(f"MDL-09 single-row p50 {res['p50_ms']:.3f} ms p95 {res['p95_ms']:.3f} ms; "
          f"batch {res['batch_us_per_row']:.2f} us/row ({res['processor']})")
    assert (tmp_path / "latency.csv").read_text().count("\n") == 2 and res["p95_ms"] > 0


def test_corrupted_artifact_is_a_clean_error(trained, tmp_path):
    p = tmp_path / "bad.npz"
    p.write_bytes(trained[1].read_bytes()[:500])
    with pytest.raises(ValueError):
        NumpyQuantileModel.load(p)
