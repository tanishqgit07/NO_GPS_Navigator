"""Milestone 2.6: online phone-mount alignment.  Integration numbers use train seeds 0-9."""

import numpy as np
import pytest

from abraxas.config import MountEstConfig, make_rng
from abraxas.frames import C_D2B_NOMINAL, dcm_from_hpr, rotation_angle
from abraxas.nav.mount import MountEstimator, nearest_rotation
from abraxas.nav.navigator import run_dataset
from abraxas.sim.dataset import simulate

MC = MountEstConfig()


def _batch(cases):
    from abraxas.eval.batch import run_cases

    return run_cases(cases)


@pytest.mark.slow
def test_mnt01_nominal_perturbed_mount():
    from abraxas.eval.batch import Case

    errs = [r["mount_err_deg"] for r in _batch([Case("urban_canyon", s) for s in range(10)])]
    print(f"MNT-01 urban seeds 0-9 nominal+-15 deg: mean {np.mean(errs):.2f} max {np.max(errs):.2f} deg")
    assert np.max(errs) <= 2.0


@pytest.mark.slow
def test_mnt02_random_full_mount():
    from abraxas.eval.batch import Case

    rs = _batch([Case("urban_canyon", s, cfg_overrides={"mount__mode": "random_full"}) for s in range(10)])
    errs = [r["mount_err_deg"] for r in rs if r["mount_converged"]]
    print(f"MNT-02 random_full: converged {len(errs)}/10, mean {np.mean(errs):.2f} max {np.max(errs):.2f} deg")
    assert len(errs) >= 8 and np.max(errs) <= 2.0


def test_mnt03_sign_resolution_yaw_180():
    ds, _ = simulate("urban_canyon", 3)
    C_db = ds["C_db"]
    ds.arrays["f_d"] = ds["f_d"] @ C_db.T  # back to body, then a 180 deg yawed phone
    ds.arrays["w_d"] = ds["w_d"] @ C_db.T
    flip = dcm_from_hpr(np.pi, 0.0, 0.0) @ C_D2B_NOMINAL
    ds.arrays["f_d"] = ds["f_d"] @ flip
    ds.arrays["w_d"] = ds["w_d"] @ flip
    ds.arrays["C_db"] = flip
    nav = run_dataset(ds)
    C, ok = nav.mount.best
    assert ok and C[0] @ flip[0] > 0.99  # forward axis not flipped
    assert np.degrees(rotation_angle(C, flip)) < 2.0


def test_mnt04_no_convergence_without_excitation():
    est = MountEstimator(MC, 100.0)
    f = np.tile([0.0, 9.80665, 0.0], (10, 1))
    for k in range(3000):
        est.add_imu(f, np.zeros((10, 3)), stationary=False)
        if k % 10 == 9:
            est.add_gnss_speed(k / 10.0, 12.0)
            est.estimate(k / 10.0)
    assert not est.converged and est.n_stops == 0


def test_mnt05_remount_detection():
    est = MountEstimator(MC, 100.0)
    g1 = np.array([0.0, 9.80665, 0.0])
    R = dcm_from_hpr(0.0, np.radians(30), 0.0)
    for g in (g1, g1, R @ g1):
        est.add_imu(np.tile(g, (200, 1)), np.zeros((200, 3)), stationary=True)
        est.add_imu(np.tile(g, (1, 1)), np.zeros((1, 3)), stationary=False)
    assert est.n_resets == 1 and est.n_stops == 1
    assert np.allclose(est.z_d, -(R @ g1) / 9.80665)


def test_mnt06_proper_rotation():
    rng = make_rng(6)
    for _ in range(100):
        C = nearest_rotation(rng.normal(size=(3, 3)))
        assert np.abs(C @ C.T - np.eye(3)).max() < 1e-12 and abs(np.linalg.det(C) - 1) < 1e-12
    ds, _ = simulate("parking", 6)
    C, _ = run_dataset(ds).mount.best
    assert np.abs(C @ C.T - np.eye(3)).max() < 1e-12 and abs(np.linalg.det(C) - 1) < 1e-12


def test_mnt07_navigator_causal():
    """Whole navigator (detector, mount, ESKF): outputs up to t_K are unchanged when samples after t_K change."""
    ds, _ = simulate("urban_canyon", 7)
    a = run_dataset(ds).log.arrays()
    K = 25000
    ds.arrays["f_d"] = ds["f_d"].copy()
    ds.arrays["f_d"][K:] += make_rng(2).normal(size=ds["f_d"][K:].shape)
    b = run_dataset(ds).log.arrays()
    tK = ds["t_imu"][K - 1]
    m = a["t"] < tK - 1e-9
    for k in ("p", "v", "q", "P_pos", "stationary", "mount_ok"):
        assert np.array_equal(a[k][m], b[k][m], equal_nan=True), k
