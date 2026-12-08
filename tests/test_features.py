"""Milestone 3.1: strictly causal multi-scale features (ML-01..04, FT-01..05)."""

import numpy as np

from abraxas.config import make_rng
from abraxas.frames import C_D2B_NOMINAL, dcm_from_hpr
from abraxas.ml.features import (
    BODY_FEATURES,
    FEATURE_NAMES,
    FEATURE_VERSION,
    IDX,
    N_FEATURES,
    Context,
    FeatureExtractor,
    extract_batch,
)
from abraxas.sim.dataset import simulate

FS = 100.0
INVARIANT = [n for n in FEATURE_NAMES if n.split("_")[0] in ("fn", "wn", "jerk", "band", "fdom", "fcent")]


def _ds(sc="urban_canyon", seed=3):
    ds, _ = simulate(sc, seed)
    return ds


def test_ml01_shape_and_names():
    ds = _ds()
    n = int(600 * FS) if len(ds["t_imu"]) > 600 * FS else len(ds["t_imu"])
    ks, X = extract_batch(ds["t_imu"][:n], ds["f_d"][:n], ds["w_d"][:n])
    assert X.shape == (len(ks), N_FEATURES) == (len(ks), len(FEATURE_NAMES))
    assert len(set(FEATURE_NAMES)) == N_FEATURES and FEATURE_VERSION
    assert np.all(np.diff(ks) == 10) and ks[0] == 200


def _sine_norm(freq, T=4.0, amp=0.5):
    t = np.arange(0, T, 1 / FS)
    f = np.zeros((len(t), 3))
    f[:, 2] = 9.81 + amp * np.sin(2 * np.pi * freq * t)
    return t, f, np.zeros_like(f)


def test_ml02_known_spectrum():
    t, f, w = _sine_norm(12.0)
    _, X = extract_batch(t, f, w)
    x = X[-1]
    for s in ("1000ms", "2000ms"):
        bands = np.array([x[IDX[n]] for n in FEATURE_NAMES if n.startswith("band_") and n.endswith(s)])
        assert x[IDX[f"band_10_20_{s}"]] > 0.95 * bands.sum(), (s, bands)
        assert abs(x[IDX[f"fdom_{s}"]] - 12.0) <= 0.5
        assert 10.0 < x[IDX[f"fcent_{s}"]] < 14.0
    assert abs(x[IDX["pk_f_10_25"]] - 12.0) < 0.1 and x[IDX["pk_r_10_25"]] > 100


def test_ml03_no_lookahead():
    ds = _ds(seed=4)
    n = 20000
    t, f, w = ds["t_imu"][:n], ds["f_d"][:n].copy(), ds["w_d"][:n].copy()
    ka, A = extract_batch(t, f, w)
    K = 12345
    rng = make_rng(9)
    f[K + 1:] += rng.normal(scale=50.0, size=f[K + 1:].shape)
    w[K + 1:] += rng.normal(scale=5.0, size=w[K + 1:].shape)
    kb, B = extract_batch(t, f, w)
    m = ka <= K
    assert m.sum() > 100
    assert np.array_equal(A[m], B[m], equal_nan=True)
    assert not np.array_equal(A[~m], B[~m], equal_nan=True)


def test_ml04_batch_equals_stream():
    for sc, seed in (("tunnel", 1), ("parking", 2), ("forest", 3)):
        ds = _ds(sc, seed)
        n = 6000
        t, f, w = ds["t_imu"][:n], ds["f_d"][:n], ds["w_d"][:n]
        C = ds["C_db"]

        def ctx(k, C=C):
            return Context(t_since_gnss_loss_s=k / 100.0, last_gnss_speed_mps=5.0, zupt_active=k % 7 == 0,
                           C_db=C, mount_ok=k % 3 != 0)

        ka, A = extract_batch(t, f, w, contexts=ctx)  # pushes in 10-sample chunks
        kb, B = extract_batch(t, f, w, contexts=ctx, chunk=1)  # sample by sample
        kc, Cc = extract_batch(t, f, w, contexts=ctx, chunk=997)  # irregular large chunks
        assert np.array_equal(ka, kb) and np.array_equal(ka, kc)
        assert np.array_equal(A, B, equal_nan=True) and np.array_equal(A, Cc, equal_nan=True)


def test_ft01_mount_invariance():
    ds = _ds("forest", 5)
    n = 4000
    f_b = ds["f_d"][:n] @ ds["C_db"].T  # back to the body frame
    w_b = ds["w_d"][:n] @ ds["C_db"].T
    out = []
    for C_db in (C_D2B_NOMINAL, dcm_from_hpr(1.1, -0.4, 2.0) @ C_D2B_NOMINAL):
        _, X = extract_batch(ds["t_imu"][:n], f_b @ C_db, w_b @ C_db)
        out.append(X[:, [IDX[k] for k in INVARIANT]])
    assert np.allclose(out[0], out[1], rtol=1e-12, atol=1e-12)


def test_ft02_body_gated_on_mount():
    ds = _ds()
    n = 3000
    _, X = extract_batch(ds["t_imu"][:n], ds["f_d"][:n], ds["w_d"][:n],
                         contexts=lambda k: Context(C_db=ds["C_db"], mount_ok=False))
    assert np.all(np.isnan(X[:, [IDX[b] for b in BODY_FEATURES]])) and np.all(X[:, IDX["mount_ok"]] == 0)
    _, Y = extract_batch(ds["t_imu"][:n], ds["f_d"][:n], ds["w_d"][:n],
                         contexts=lambda k: Context(C_db=ds["C_db"], mount_ok=True))
    assert np.all(np.isfinite(Y[:, [IDX[b] for b in BODY_FEATURES]])) and np.all(Y[:, IDX["mount_ok"]] == 1)
    assert np.all(np.abs(Y[:, IDX["fbz_std"]]) < 5) and np.all(Y[:, IDX["fbx_mean"]] ** 2 < 25)


def test_ft03_warmup():
    t = np.arange(0, 1.99 + 1e-9, 0.01)
    f = np.tile([0.0, 0.0, 9.81], (len(t), 1))
    ks, X = extract_batch(t, f, np.zeros_like(f), stride=1)
    assert len(ks) == 0
    fx = FeatureExtractor()
    fx.push(t, f, np.zeros_like(f))
    assert not fx.ready


def test_ft04_constant_input():
    t = np.arange(0, 5, 0.01)
    f = np.tile([0.1, -0.2, 9.81], (len(t), 1))
    w = np.zeros_like(f)
    _, X = extract_batch(t, f, w, contexts=lambda k: Context(C_db=C_D2B_NOMINAL, mount_ok=True,
                                                             last_gnss_speed_mps=0.0))
    assert np.all(np.isfinite(X))
    for n in FEATURE_NAMES:
        if "_std_" in n or n.startswith(("band_", "fdom_", "fcent_", "jerk_", "pk_")) or "_range_" in n:
            assert np.all(np.abs(X[:, IDX[n]]) < 1e-9), n


def test_ft05_jittered_timestamps():
    rng = make_rng(5)
    t = np.arange(0, 10, 0.01) + rng.uniform(-0.003, 0.003, 1000)
    t.sort()
    f = np.zeros((len(t), 3))
    f[:, 2] = 9.81 + 0.3 * np.sin(2 * np.pi * 8.0 * t)
    _, X = extract_batch(t, f, np.zeros_like(f))
    assert np.all(np.isfinite(X[:, [i for i, n in enumerate(FEATURE_NAMES) if n not in BODY_FEATURES and
                                    n != "last_gnss_speed_mps"]]))
    j = X[:, IDX["dt_jitter_ms"]]
    assert np.all((j > 1.5) & (j < 3.5)), j.min()  # uniform(+-3 ms) differences: std = 6/sqrt(6) = 2.45 ms
    assert np.all(np.abs(X[:, IDX["fdom_2000ms"]] - 8.0) <= 0.5)


def test_navigator_feature_sink_matches_batch():
    from abraxas.nav.navigator import NavOptions, run_dataset

    ds = _ds("tunnel", 2)
    rows = {}

    def hook(nav, k):
        if nav.features.ready and k < 8000:
            rows[k] = nav.features.compute(Context())

    run_dataset(ds, opts=NavOptions(features=True), hooks=[hook])
    ks, X = extract_batch(ds["t_imu"][:8000], ds["f_d"][:8000], ds["w_d"][:8000])
    common = [k for k in ks if k in rows]
    assert len(common) > 700
    assert np.array_equal(np.array([rows[k] for k in common]), X[[list(ks).index(k) for k in common]],
                          equal_nan=True)
