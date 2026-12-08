"""ABXM model asset (abraxas.ml.asset): exact round trip and refusal of foreign or corrupted files."""

import struct

import numpy as np
import pytest

from abraxas.config import make_rng
from abraxas.ml.asset import FORMAT_VERSION, MAGIC, export_asset, feature_names_hash, fnv1a64, from_bytes, to_bytes
from abraxas.ml.features import FEATURE_NAMES, N_FEATURES
from abraxas.ml.model import QuantileSpeedModel


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    rng = make_rng(3)
    X = rng.normal(size=(300, N_FEATURES))
    X[::7, 60] = np.nan
    y = 2.0 * X[:, 0] + rng.normal(size=300)
    qm = QuantileSpeedModel(n_estimators=5, max_depth=2, min_samples_leaf=5, seed=1).fit(X, y)
    path = qm.export_numpy(tmp_path_factory.mktemp("m") / "speed_q.npz", manifest_hash="abc", cqr_q=0.25)
    return path, X


def test_round_trip_predicts_identically(tiny, tmp_path):
    from abraxas.ml.model import NumpyQuantileModel

    path, X = tiny
    out = export_asset(path, tmp_path / "m.abxm")
    data = out.read_bytes()
    assert data[:4] == MAGIC and struct.unpack_from("<I", data, 4)[0] == FORMAT_VERSION
    a, b = from_bytes(data), NumpyQuantileModel.load(path)
    assert np.array_equal(a.interval(X), b.interval(X))
    assert a.cqr_q == 0.25 and a.manifest_hash == "abc"
    assert to_bytes(a) == data


def test_corruption_and_foreign_features_are_refused(tiny):
    from abraxas.ml.model import NumpyQuantileModel

    data = bytearray(to_bytes(NumpyQuantileModel.load(tiny[0])))
    bad = bytearray(data)
    bad[len(bad) // 2] ^= 1
    with pytest.raises(ValueError, match="checksum"):
        from_bytes(bytes(bad))
    bad = bytearray(data)
    bad[12] ^= 1  # feature-name hash
    bad[-8:] = struct.pack("<Q", fnv1a64(bytes(bad[:-8])))
    with pytest.raises(ValueError, match="feature names"):
        from_bytes(bytes(bad))
    with pytest.raises(ValueError):
        from_bytes(b"NOPE" + bytes(20))


def test_names_hash_is_fnv1a_of_the_joined_names():
    assert feature_names_hash() == fnv1a64("\n".join(FEATURE_NAMES).encode())
    assert fnv1a64(b"") == 0xCBF29CE484222325
