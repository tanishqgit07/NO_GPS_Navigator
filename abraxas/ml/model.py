"""Quantile gradient-boosted speed model, portable NumPy inference and optional ONNX export (MATH.md §10).

Training uses scikit-learn's GradientBoostingRegressor (quantile loss), one model per quantile. Inference never
needs scikit-learn: the trees are exported as flat arrays and evaluated here, in the C++ core and on Android.

Exactness rules (shared with cpp/): NaN is replaced by a per-feature constant from the training split, then the
input is rounded to float32 before every threshold comparison (sklearn evaluates its trees on float32 input), and
the tree outputs are accumulated in stage order as ``raw += learning_rate * value``.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from abraxas.config import make_rng, sklearn_random_state
from abraxas.ml.features import FEATURE_NAMES, FEATURE_VERSION

QUANTILES = (0.1, 0.5, 0.9)
ARTIFACT_PREFIX = "m"  # keys m0_*, m1_*, m2_* per quantile
META_KEYS = ("quantiles", "impute", "feature_version", "feature_names", "manifest_hash", "cqr_q", "n_models")
TREE_KEYS = ("init", "lr", "left", "right", "feature", "threshold", "value", "offsets")


def impute_constants(X: np.ndarray) -> np.ndarray:
    """Per-feature median of the (training) rows; 0 where a column is entirely NaN."""
    med = np.full(X.shape[1], 0.0)
    for j in range(X.shape[1]):
        col = X[:, j]
        col = col[np.isfinite(col)]
        if col.size:
            med[j] = float(np.median(col))
    return med


def apply_impute(X: np.ndarray, impute: np.ndarray) -> np.ndarray:
    X = np.array(X, dtype=float, copy=True)
    bad = ~np.isfinite(X)
    if bad.any():
        X[bad] = np.broadcast_to(impute, X.shape)[bad]
    return X


class QuantileSpeedModel:
    """Training-side model: three sklearn quantile GBTs plus the imputation constants."""

    def __init__(self, quantiles=QUANTILES, n_estimators: int = 200, learning_rate: float = 0.05,
                 max_depth: int = 3, subsample: float = 0.8, min_samples_leaf: int = 20, seed: int = 0):
        self.quantiles = tuple(quantiles)
        self.params = dict(n_estimators=n_estimators, learning_rate=learning_rate, max_depth=max_depth,
                           subsample=subsample, min_samples_leaf=min_samples_leaf)
        self.seed = seed
        self.models: list = []
        self.impute: np.ndarray | None = None
        self.crossing_rate = np.nan

    def fit(self, X: np.ndarray, y: np.ndarray) -> QuantileSpeedModel:
        from sklearn.ensemble import GradientBoostingRegressor

        self.impute = impute_constants(X)
        Xi = apply_impute(X, self.impute)
        rng = make_rng(self.seed)
        self.models = []
        for a in self.quantiles:
            m = GradientBoostingRegressor(loss="quantile", alpha=a, random_state=sklearn_random_state(rng),
                                          **self.params)
            m.fit(Xi, y)
            self.models.append(m)
        return self

    def predict_raw(self, X: np.ndarray) -> np.ndarray:
        Xi = apply_impute(X, self.impute)
        return np.column_stack([m.predict(Xi) for m in self.models])

    def predict(self, X: np.ndarray) -> np.ndarray:
        raw = self.predict_raw(X)
        self.crossing_rate = float(np.mean(np.any(np.diff(raw, axis=1) < 0, axis=1)))
        return np.sort(raw, axis=1)

    # ------------------------------------------------------------------ export
    def tree_arrays(self) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {}
        for i, m in enumerate(self.models):
            left, right, feat, thr, val, offs = [], [], [], [], [], []
            base = 0
            for est in m.estimators_[:, 0]:
                t = est.tree_
                offs.append(base)
                cl = t.children_left.astype(np.int32)
                cr = t.children_right.astype(np.int32)
                left.append(np.where(cl >= 0, cl + base, -1))
                right.append(np.where(cr >= 0, cr + base, -1))
                feat.append(t.feature.astype(np.int32))
                thr.append(t.threshold.astype(np.float64))
                val.append(t.value[:, 0, 0].astype(np.float64))
                base += t.node_count
            p = f"{ARTIFACT_PREFIX}{i}_"
            out[p + "init"] = np.array(float(m.init_.predict(np.zeros((1, m.n_features_in_)))[0]))
            out[p + "lr"] = np.array(float(m.learning_rate))
            out[p + "left"] = np.concatenate(left).astype(np.int32)
            out[p + "right"] = np.concatenate(right).astype(np.int32)
            out[p + "feature"] = np.concatenate(feat).astype(np.int32)
            out[p + "threshold"] = np.concatenate(thr)
            out[p + "value"] = np.concatenate(val)
            out[p + "offsets"] = np.array(offs, dtype=np.int32)
        return out

    def export_numpy(self, path: str | Path, manifest_hash: str = "", cqr_q: float = 0.0) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        arrays = self.tree_arrays()
        arrays.update(quantiles=np.array(self.quantiles, dtype=float), impute=np.asarray(self.impute, dtype=float),
                      feature_version=np.array(FEATURE_VERSION), feature_names=np.array(FEATURE_NAMES),
                      manifest_hash=np.array(manifest_hash), cqr_q=np.array(float(cqr_q)),
                      n_models=np.array(len(self.models)))
        with open(path, "wb") as fh:
            np.savez(fh, **arrays)
        return path

    def export_onnx(self, directory: str | Path) -> list[Path]:
        """One ONNX graph per quantile (requires the ``[onnx]`` extra). Inputs must be imputed first."""
        from skl2onnx import convert_sklearn
        from skl2onnx.common.data_types import FloatTensorType

        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        paths = []
        for a, m in zip(self.quantiles, self.models, strict=True):
            onx = convert_sklearn(m, initial_types=[("X", FloatTensorType([None, m.n_features_in_]))],
                                  target_opset=17)
            p = d / f"speed_q{int(round(a * 100)):02d}.onnx"
            p.write_bytes(onx.SerializeToString())
            paths.append(p)
        return paths


class NumpyQuantileModel:
    """Inference from the exported arrays only (no scikit-learn)."""

    def __init__(self, arrays: dict[str, np.ndarray]):
        try:
            self.quantiles = tuple(float(q) for q in arrays["quantiles"])
            self.impute = np.asarray(arrays["impute"], dtype=float)
            self.feature_version = str(arrays["feature_version"])
            self.feature_names = tuple(str(n) for n in arrays["feature_names"])
            self.manifest_hash = str(arrays["manifest_hash"])
            self.cqr_q = float(arrays["cqr_q"])
            n = int(arrays["n_models"])
            self.trees = []
            for i in range(n):
                p = f"{ARTIFACT_PREFIX}{i}_"
                self.trees.append({k: np.asarray(arrays[p + k]) for k in TREE_KEYS})
        except KeyError as e:
            raise ValueError(f"model artifact is missing {e}") from e
        if len(self.trees) != len(self.quantiles):
            raise ValueError("model artifact: quantile count does not match the tree sets")

    @classmethod
    def load(cls, path: str | Path) -> NumpyQuantileModel:
        try:
            with np.load(path, allow_pickle=False) as z:
                arrays = {k: z[k] for k in z.files}
        except Exception as e:  # truncated or foreign files surface as zipfile/OS/value errors
            raise ValueError(f"cannot read model artifact {path}: {e}") from e
        return cls(arrays)

    def _check(self, X: np.ndarray, feature_version: str) -> None:
        if feature_version != self.feature_version:
            raise ValueError(f"model expects features v{self.feature_version}, got v{feature_version}")
        if X.ndim != 2 or X.shape[1] != len(self.feature_names):
            raise ValueError(f"expected {len(self.feature_names)} features, got shape {X.shape}")

    @staticmethod
    def _eval(tr: dict[str, np.ndarray], X32: np.ndarray) -> np.ndarray:
        n = X32.shape[0]
        offs = tr["offsets"]
        node = np.broadcast_to(offs, (n, len(offs))).copy()
        left, right, feat, thr = tr["left"], tr["right"], tr["feature"], tr["threshold"]
        rows = np.arange(n)[:, None]
        while True:
            internal = left[node] >= 0
            if not internal.any():
                break
            f = np.where(internal, feat[node], 0)
            go_left = X32[rows, f] <= thr[node]
            node = np.where(internal, np.where(go_left, left[node], right[node]), node)
        vals = tr["value"][node]
        raw = np.full(n, float(tr["init"]))
        lr = float(tr["lr"])
        for j in range(vals.shape[1]):  # stage order, as sklearn's predict_stages
            raw += lr * vals[:, j]
        return raw

    def predict_raw(self, X: np.ndarray, feature_version: str = FEATURE_VERSION) -> np.ndarray:
        X = np.atleast_2d(np.asarray(X, dtype=float))
        self._check(X, feature_version)
        X32 = apply_impute(X, self.impute).astype(np.float32).astype(np.float64)
        return np.column_stack([self._eval(tr, X32) for tr in self.trees])

    def predict(self, X: np.ndarray, feature_version: str = FEATURE_VERSION) -> np.ndarray:
        """Sorted quantiles (monotone rearrangement), shape (n, 3)."""
        return np.sort(self.predict_raw(X, feature_version), axis=1)

    def interval(self, X: np.ndarray, feature_version: str = FEATURE_VERSION) -> np.ndarray:
        """Sorted quantiles with the conformal correction applied to the outer two: [q10-Q, q50, q90+Q]."""
        q = self.predict(X, feature_version)
        q[:, 0] -= self.cqr_q
        q[:, -1] += self.cqr_q
        return q


def measure_latency(model: NumpyQuantileModel, X: np.ndarray, out_csv: str | Path | None = None,
                    n_single: int = 2000) -> dict[str, Any]:
    """Per-row latency of single-row prediction (p50/p95) and batch throughput; machine-specific."""
    import platform

    rows = X[:n_single]
    lat = []
    for r in rows:
        t0 = time.perf_counter()
        model.predict(r[None, :])
        lat.append(time.perf_counter() - t0)
    t0 = time.perf_counter()
    model.predict(X)
    batch = (time.perf_counter() - t0) / len(X)
    res = {"p50_ms": float(np.percentile(lat, 50) * 1e3), "p95_ms": float(np.percentile(lat, 95) * 1e3),
           "batch_us_per_row": float(batch * 1e6), "n_batch": int(len(X)), "machine": platform.machine(),
           "processor": platform.processor() or platform.machine(), "python": platform.python_version()}
    if out_csv is not None:
        p = Path(out_csv)
        p.parent.mkdir(parents=True, exist_ok=True)
        new = not p.exists()
        with open(p, "a", encoding="utf-8") as fh:
            if new:
                fh.write(",".join(res) + "\n")
            fh.write(",".join(json.dumps(v) if isinstance(v, str) else f"{v}" for v in res.values()) + "\n")
    return res
