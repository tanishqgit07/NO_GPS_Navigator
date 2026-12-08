import dataclasses

import numpy as np
import pytest

from abraxas.config import ImuNoiseConfig, default_config, make_rng
from abraxas.frames import C_D2B_NOMINAL
from abraxas.sim.dataset import simulate
from abraxas.sim.sensor_model import ar2_bandpass, gauss_markov, generate_imu
from abraxas.sim.trajectory import RouteBuilder

DT = 0.01


def _cruise_truth(v, T=60.0):
    rb = RouteBuilder(v0=v) if v > 0 else RouteBuilder(v0=0.0)
    if v > 0:
        rb.cruise(v * T + 10)
    else:
        rb.stop(T + 1)
    tr = rb.build()
    t = np.arange(0, T, DT)
    return t, tr.truth(t)


def _only(**on):
    base = dict(enable_white=False, enable_bias=False, enable_scale=False, enable_vibration=False)
    base.update(on)
    return dataclasses.replace(ImuNoiseConfig(), **base)


def test_sn01_white_noise_std():
    t, x = _cruise_truth(0.0, T=2000.0)
    cfg = _only(enable_white=True)
    imu = generate_imu(t, x, C_D2B_NOMINAL, cfg, make_rng(1))
    ideal = generate_imu(t, x, C_D2B_NOMINAL, _only(), make_rng(1))
    s = np.std(imu.f_d - ideal.f_d, axis=0)
    assert np.allclose(s, cfg.accel_vrw_mps2_per_rthz / np.sqrt(DT), rtol=0.01)


@pytest.mark.slow
def test_sn02_gm_stationary_variance():
    rng = make_rng(2)
    ends = np.array([gauss_markov(rng, 36000, 0.01, 100.0, 0.1, dims=1)[-1, 0] for _ in range(2000)])
    assert abs(np.var(ends) / 1e-4 - 1) < 0.08


def test_sn03_gm_autocorrelation():
    b = gauss_markov(make_rng(3), 400000, 1.0, 10.0, 0.1, dims=1)[:, 0]
    lag = 100  # = tau / dt
    r = np.corrcoef(b[:-lag], b[lag:])[0, 1]
    assert abs(r - np.exp(-1)) < 0.05


def test_sn04_exact_vs_euler():
    rng = make_rng(4)
    sigma, tau, dt = 1.0, 2.0, 1.0
    exact = gauss_markov(rng, 200000, sigma, tau, dt, dims=1)[:, 0]
    # Euler: phi = 1 - dt/tau, q = 2 sigma^2 dt / tau  -> stationary var = q / (1 - phi^2) != sigma^2
    phi_e, q_e = 1 - dt / tau, 2 * sigma**2 * dt / tau
    var_euler = q_e / (1 - phi_e**2)
    assert abs(np.var(exact) - 1.0) < 0.03
    assert abs(var_euler - 1.0) > 0.25


@pytest.mark.slow
def test_sn05_allan_slope():
    t, x = _cruise_truth(0.0, T=7200.0)
    imu = generate_imu(t, x, C_D2B_NOMINAL, _only(enable_white=True), make_rng(5))
    y = imu.w_d[:, 0]
    taus, adev = [], []
    for m in (1, 4, 16, 64, 256, 1024):
        n = len(y) // m
        avg = y[: n * m].reshape(n, m).mean(axis=1)
        adev.append(np.sqrt(0.5 * np.mean(np.diff(avg) ** 2)))
        taus.append(m * DT)
    slope = np.polyfit(np.log(taus), np.log(adev), 1)[0]
    assert abs(slope + 0.5) < 0.05


def test_sn06_vibration_scales_with_speed():
    rms = []
    for v in (10.0, 20.0):
        t, x = _cruise_truth(v, T=60.0)
        cfg = _only(enable_vibration=True)
        f = generate_imu(t, x, C_D2B_NOMINAL, dataclasses.replace(cfg, engine_idle_amp_mps2=0.0,
                                                                  wheel_vib_gain_mps2_per_mps=0.0),
                         make_rng(6)).f_d
        rms.append(np.std(f[:, 2]))  # device z gets body x / road z components
        rms[-1] = np.std(np.linalg.norm(f, axis=1))
    cfg0 = ImuNoiseConfig()
    def amp(v):
        return (cfg0.road_vib_floor_mps2 * (1 - np.exp(-v / cfg0.road_vib_onset_mps))
                + cfg0.road_vib_gain_mps2_per_mps * v)

    assert abs(rms[1] / rms[0] - amp(20.0) / amp(10.0)) < 0.1


def test_sn07_idle_vibration_at_stop():
    t, x = _cruise_truth(0.0, T=20.0)
    f = generate_imu(t, x, C_D2B_NOMINAL, _only(enable_vibration=True), make_rng(7)).f_d
    sig = np.linalg.norm(f, axis=1) - 9.80665
    spec = np.abs(np.fft.rfft(sig))
    freqs = np.fft.rfftfreq(len(sig), DT)
    assert 25.0 <= freqs[np.argmax(spec)] <= 35.0
    assert abs(np.mean(f[:, 1]) - 9.80665) < 1e-3


def test_sn08_noise_off_equals_ideal():
    t, x = _cruise_truth(12.0, T=10.0)
    a = generate_imu(t, x, C_D2B_NOMINAL, _only(), make_rng(8))
    from abraxas.sim.sensor_model import ideal_body

    f_b, w_b = ideal_body(x)
    assert np.array_equal(a.f_d, f_b @ C_D2B_NOMINAL) and np.array_equal(a.w_d, w_b @ C_D2B_NOMINAL)


def test_sn09_stream_isolation():
    cfg = default_config()
    a, _ = simulate("forest", 9, cfg)
    b, _ = simulate("forest", 9, cfg.replace(imu__enable_vibration=False))
    assert np.array_equal(a["gnss_err_enu"], b["gnss_err_enu"])
    assert not np.array_equal(a["f_d"], b["f_d"])


def test_sn10_multipath_only_when_degraded():
    t_err = {}
    for sc in ("tunnel", "urban_canyon"):
        ds, _ = simulate(sc, 10)
        st = ds["gnss_state"]
        t_err[sc] = np.sqrt(np.mean(ds["gnss_err_enu"][st == 1, :2] ** 2)) if np.any(st == 1) else 0.0
    assert t_err["tunnel"] == 0.0 and t_err["urban_canyon"] > 2.0


def test_sn11_negative_sigma():
    with pytest.raises(ValueError):
        gauss_markov(make_rng(0), 10, -1.0, 10.0, 0.01)


def test_sn12_reported_accuracy_imperfect():
    ds, _ = simulate("tunnel", 12)
    ok = ds["gnss_state"] == 0
    ratio = ds["acc_h"][ok] / (1.5096 * np.sqrt(2.0**2 + 1.0**2))
    assert 0.85 < np.median(ratio) < 1.15 and np.std(ratio) > 0.1


def test_ar2_unit_variance():
    y = ar2_bandpass(make_rng(13), 200000, 12.0, 100.0, dims=1)
    assert abs(np.var(y) - 1.0) < 0.05
