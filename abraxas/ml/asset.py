"""Binary speed-model asset for the C++ core and the Android app (``abraxas export-model-asset``).

The NumPy artifact (``models/speed_q.npz``) is a zip of ``.npy`` arrays, convenient in Python and awkward in C++. The
asset is the same model as one flat little-endian file that ``cpp/include/abraxas/ml_model.hpp`` reads without any
library. Layout (``ABXM`` version 1):

    magic "ABXM" | u32 format version
    u32 n_features | u64 FNV-1a of "\\n".join(feature_names) | str feature_version | u32 n_models
    f64 quantiles[n_models] | f64 cqr_q | f64 impute[n_features] | str manifest_hash
    per model: f64 init | f64 lr | u32 n_trees | u32 n_nodes | i32 offsets[n_trees]
               i32 left[n_nodes] | i32 right[n_nodes] | i32 feature[n_nodes] | f64 threshold[n] | f64 value[n]
    u64 FNV-1a of every preceding byte

``str`` is a u32 byte count followed by ASCII. The reader refuses a wrong magic, version, checksum, feature version
or feature-name hash (ML then stays off and the reason is logged); it never guesses.
"""

from __future__ import annotations

import struct
from pathlib import Path

import numpy as np

from abraxas.ml.features import FEATURE_NAMES, FEATURE_VERSION
from abraxas.ml.model import ARTIFACT_PREFIX, NumpyQuantileModel

MAGIC = b"ABXM"
FORMAT_VERSION = 1
SUFFIX = ".abxm"
_FNV_OFFSET = 0xCBF29CE484222325
_FNV_PRIME = 0x100000001B3
_MASK = 0xFFFFFFFFFFFFFFFF


def fnv1a64(data: bytes) -> int:
    h = _FNV_OFFSET
    for b in data:
        h = ((h ^ b) * _FNV_PRIME) & _MASK
    return h


def feature_names_hash(names=FEATURE_NAMES) -> int:
    return fnv1a64("\n".join(names).encode("ascii"))


def _str(s: str) -> bytes:
    b = s.encode("ascii")
    return struct.pack("<I", len(b)) + b


def to_bytes(model: NumpyQuantileModel) -> bytes:
    """Serialise an exported model (the NumPy inference view) into the ABXM layout."""
    if len(model.impute) != len(model.feature_names):
        raise ValueError("impute and feature_names differ in length")
    out = [MAGIC, struct.pack("<I", FORMAT_VERSION), struct.pack("<I", len(model.feature_names)),
           struct.pack("<Q", feature_names_hash(model.feature_names)), _str(model.feature_version),
           struct.pack("<I", len(model.trees)), np.asarray(model.quantiles, dtype="<f8").tobytes(),
           struct.pack("<d", model.cqr_q), np.asarray(model.impute, dtype="<f8").tobytes(), _str(model.manifest_hash)]
    for tr in model.trees:
        offs = np.asarray(tr["offsets"], dtype="<i4")
        n = len(tr["left"])
        out += [struct.pack("<dd", float(tr["init"]), float(tr["lr"])), struct.pack("<II", len(offs), n),
                offs.tobytes()]
        for k in ("left", "right", "feature"):
            out.append(np.asarray(tr[k], dtype="<i4").tobytes())
        for k in ("threshold", "value"):
            out.append(np.asarray(tr[k], dtype="<f8").tobytes())
    body = b"".join(out)
    return body + struct.pack("<Q", fnv1a64(body))


def from_bytes(data: bytes) -> NumpyQuantileModel:
    """Inverse of ``to_bytes`` (round-trip tests; Python inference keeps using the .npz)."""
    if len(data) < 16 or data[:4] != MAGIC:
        raise ValueError("not an ABXM model asset")
    if struct.unpack_from("<Q", data, len(data) - 8)[0] != fnv1a64(data[:-8]):
        raise ValueError("model asset checksum mismatch")
    pos = 4

    def take(fmt: str):
        nonlocal pos
        v = struct.unpack_from(fmt, data, pos)
        pos += struct.calcsize(fmt)
        return v if len(v) > 1 else v[0]

    def arr(dtype: str, n: int) -> np.ndarray:
        nonlocal pos
        a = np.frombuffer(data, dtype=dtype, count=n, offset=pos).copy()
        pos += a.nbytes
        return a

    def string() -> str:
        nonlocal pos
        n = take("<I")
        s = data[pos:pos + n].decode("ascii")
        pos += n
        return s

    if take("<I") != FORMAT_VERSION:
        raise ValueError("unsupported model asset format version")
    nf = take("<I")
    names_hash = take("<Q")
    fv = string()
    nm = take("<I")
    arrays: dict[str, np.ndarray] = {"quantiles": arr("<f8", nm)}
    arrays["cqr_q"] = np.array(take("<d"))
    arrays["impute"] = arr("<f8", nf)
    arrays["manifest_hash"] = np.array(string())
    for i in range(nm):
        p = f"{ARTIFACT_PREFIX}{i}_"
        init, lr = take("<dd")
        nt, nn = take("<II")
        arrays[p + "init"], arrays[p + "lr"] = np.array(init), np.array(lr)
        arrays[p + "offsets"] = arr("<i4", nt)
        for k in ("left", "right", "feature"):
            arrays[p + k] = arr("<i4", nn)
        for k in ("threshold", "value"):
            arrays[p + k] = arr("<f8", nn)
    if pos != len(data) - 8:
        raise ValueError("model asset has trailing bytes")
    if names_hash != feature_names_hash():
        raise ValueError("model asset feature names differ from this code's features")
    arrays.update(feature_version=np.array(fv), feature_names=np.array(FEATURE_NAMES), n_models=np.array(nm))
    return NumpyQuantileModel(arrays)


def export_asset(model_path: str | Path, out: str | Path | None = None) -> Path:
    """``models/speed_q.npz`` -> ``models/speed_q.abxm`` (refuses a model built for other features)."""
    model = NumpyQuantileModel.load(model_path)
    if model.feature_version != FEATURE_VERSION:
        raise ValueError(f"model features v{model.feature_version} != code v{FEATURE_VERSION}")
    if tuple(model.feature_names) != FEATURE_NAMES:
        raise ValueError("model feature names differ from this code's features")
    out = Path(out) if out is not None else Path(model_path).with_suffix(SUFFIX)
    out.parent.mkdir(parents=True, exist_ok=True)
    data = to_bytes(model)
    tmp = out.with_name(out.name + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(out)
    return out
