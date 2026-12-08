"""Typed, immutable configuration tree and the single seeded RNG entry point.

Rule G2 (determinism): every random number in the project comes from a ``numpy.random.Generator``
created by :func:`make_rng` and passed down explicitly.  Child streams are derived from the parent
generator with :func:`child_rng` / :func:`streams`, so a whole run is reproducible from ``(config, seed)``.

Units are encoded in field names (``_s`` seconds, ``_hz``, ``_mps`` m/s, ``_mps2`` m/s^2, ``_rps`` rad/s,
``_deg`` degrees, ``_per_rthz`` per square-root hertz).
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import subprocess
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

import numpy as np

# Seeds whose results were used to choose filter/detector parameters (must never overlap the test split).
TUNING_SEEDS: tuple[int, int] = (0, 30)
SIM_LABEL = "SIMULATION"
LIVE_LABEL = "LIVE"
SCENARIOS = ("tunnel", "underpass", "parking", "urban_canyon", "forest")


@dataclass(frozen=True, slots=True)
class SimConfig:
    imu_rate_hz: float = 100.0
    gnss_rate_hz: float = 1.0
    gnss_latency_s: float = 0.0
    a_lat_max_mps2: float = 3.0
    a_long_max_mps2: float = 3.0
    sideslip_gain_rad_per_mps2: float = 0.002
    route_duration_s: float = 420.0


@dataclass(frozen=True, slots=True)
class ImuNoiseConfig:
    """Representative consumer-MEMS orders of magnitude (not a specific datasheet).

    Replace with Allan-variance values measured on the team's phone for real-device tuning.
    """

    accel_vrw_mps2_per_rthz: float = 0.0025
    gyro_arw_rps_per_rthz: float = 2.0e-4
    accel_bias_gm_sigma_mps2: float = 0.005
    accel_bias_tau_s: float = 300.0
    gyro_bias_gm_sigma_rps: float = 1.0e-4
    gyro_bias_tau_s: float = 300.0
    accel_turn_on_sigma_mps2: float = 0.05
    gyro_turn_on_sigma_rps: float = 0.003
    accel_scale_sigma: float = 0.003
    gyro_scale_sigma: float = 0.002
    road_vib_floor_mps2: float = 0.12  # rough-surface vibration reached at walking pace
    road_vib_onset_mps: float = 0.8
    road_vib_gain_mps2_per_mps: float = 0.008
    wheel_vib_gain_mps2_per_mps: float = 0.004
    wheel_radius_m: float = 0.30
    engine_idle_amp_mps2: float = 0.05
    # Engine-order vibration (MATH.md §5): 4-cylinder firing frequency rpm/30 through a 5-speed gearbox with shift
    # hysteresis; above the IMU anti-alias corner it is attenuated and folds back below Nyquist.
    engine_idle_rpm: float = 800.0
    engine_cylinders: int = 4
    gear_ratios: tuple[float, ...] = (3.6, 2.1, 1.4, 1.0, 0.8)
    final_drive: float = 4.1
    upshift_rpm: float = 2600.0
    downshift_rpm: float = 1300.0
    clutch_speed_mps: float = 1.5  # below this the clutch slips and the engine holds idle
    imu_lpf_hz: float = 40.0  # phone IMU anti-alias corner (2nd order)
    gyro_vib_gain_rps_per_mps: float = 2.0e-4
    enable_white: bool = True
    enable_bias: bool = True
    enable_scale: bool = True
    enable_vibration: bool = True


@dataclass(frozen=True, slots=True)
class GnssNoiseConfig:
    pos_gm_sigma_h_m: float = 2.0
    pos_white_sigma_h_m: float = 1.0
    pos_gm_sigma_v_m: float = 3.0
    pos_white_sigma_v_m: float = 1.5
    pos_gm_tau_s: float = 40.0
    vel_sigma_mps: float = 0.15
    accuracy_lognormal_sigma: float = 0.3
    degraded_factor: float = 3.0
    multipath_rate_per_s: float = 0.02
    multipath_amp_m: tuple[float, float] = (2.0, 10.0)
    multipath_decay_s: tuple[float, float] = (5.0, 20.0)
    degraded_dropout_rate_per_s: float = 0.03
    degraded_dropout_len_s: tuple[float, float] = (1.0, 5.0)
    enable: bool = True


@dataclass(frozen=True, slots=True)
class MountConfig:
    mode: str = "nominal_perturbed"  # or "random_full" or "nominal"
    perturb_deg: float = 15.0


@dataclass(frozen=True, slots=True)
class OutageConfig:
    min_warmup_s: float = 120.0
    reacq_delay_s: tuple[float, float] = (1.0, 5.0)
    reacq_inflation: float = 3.0
    reacq_decay_s: float = 10.0
    min_start_speed_mps: float = 1.0


@dataclass(frozen=True, slots=True)
class EskfConfig:
    discretization: str = "taylor"  # or "van_loan"
    init_pos_sigma_m: float = 5.0
    init_vel_sigma_mps: float = 1.0
    init_rollpitch_sigma_deg: float = 2.0
    init_yaw_sigma_deg: float = 10.0
    # Filter noise assumptions (may differ from the simulator in the mismatch world).
    accel_vrw_mps2_per_rthz: float = 0.0025
    gyro_arw_rps_per_rthz: float = 2.0e-4
    accel_bias_gm_sigma_mps2: float = 0.01  # filter assumption, 2x the simulator (absorbs scale x gravity)
    accel_bias_tau_s: float = 300.0
    gyro_bias_gm_sigma_rps: float = 1.0e-4
    gyro_bias_tau_s: float = 300.0
    init_accel_bias_sigma_mps2: float = 0.05
    init_gyro_bias_sigma_rps: float = 0.003
    # Tuned on TRAIN seeds 0-29 only (Milestone 2.7, 150 runs, 60 s blackouts); see config.TUNING_SEEDS.
    q_accel_inflation: float = 6.0
    q_gyro_inflation: float = 3.0
    gate_prob: float = 0.99
    reject_reset_k: int = 3
    gnss_acc_k: float = 1.0  # take the receiver's reported accuracy at face value
    gnss_sigma_floor_m: float = 1.0
    gnss_bias_states: bool = True  # 3 extra GM states for the time-correlated GNSS position error
    gnss_bias_tau_s: float = 40.0
    gnss_bias_frac: float = 0.95  # correlated share of the reported sigma (train seeds 0-29: aided ANEES 1.06)
    gnss_white_floor_m: float = 0.3
    gnss_adaptive_r: bool = True  # inflate R by the recent mean NIS/3 (receivers under-report multipath)
    gnss_adaptive_alpha: float = 0.1
    gnss_adaptive_max: float = 10.0
    mount_states: bool = True  # 2 states: residual mount pitch/yaw, observed by NHC (MATH.md §8)
    mount_sigma0_deg: float = 1.0
    mount_rw_deg_per_rt_s: float = 0.0
    gyro_scale_q: float = 0.002  # unmodelled gyro scale factor -> state-dependent attitude noise
    accel_scale_q: float = 0.003  # unmodelled accel scale factor x vehicle acceleration -> velocity noise
    scale_corr_s: float = 10.0
    gnss_vsigma_ratio: float = 1.6
    gnss_vel_sigma_mps: float = 0.2
    use_gnss_velocity: bool = True
    align_speed_mps: float = 3.0
    dt_gap_s: float = 0.1


@dataclass(frozen=True, slots=True)
class ConstraintConfig:
    window_s: float = 0.5
    t_on_s: float = 0.6  # train seeds: 0.3 s entered at 0.12-0.16 m/s end-of-braking creep
    t_off_s: float = 0.1
    s_on_mps2: float = 0.065  # train seeds: idle p95 0.045, 2-5 m/s p5 0.10
    s_off_mps2: float = 0.09
    w_on_rps: float = 0.02
    w_off_rps: float = 0.04
    a_exit_mps2: float = 0.10  # exit when mean f (0.1 s) leaves the standstill reference: launch detection
    gnss_speed_gate_mps: float = 1.0  # GNSS speed noise at rest reaches ~0.4 m/s
    sigma_zupt_mps: float = 0.02
    zupt_force_after_s: float = 1.0  # confirmed standstill overrides the NIS gate
    zupt_delay_s: float = 1.0  # end-of-braking creep: train seeds p95 0.19 m/s at onset, 0.018 at 1.0 s
    zupt_creep_sigma_mps: float = 0.0  # extra ZUPT noise at onset, decaying with zupt_creep_tau_s
    zupt_creep_tau_s: float = 0.45
    sigma_zaru_floor_rps: float = 2.0e-4
    zupt_rate_hz: float = 10.0
    nhc_sigma_lat0_mps: float = 0.05
    # train seeds 0-2 forest+urban: rms v_lat <= 0.07 m/s at |wz| 0.1-0.2; sideslip model k_beta v^2 ~ 0.45
    nhc_k_omega: float = 0.5
    nhc_sigma_vert_mps: float = 0.05
    nhc_omega_protect_rps: float = 0.10
    nhc_v_min_mps: float = 1.0
    nhc_rate_hz: float = 10.0
    nhc_when: str = "always"  # "always" (mount-misalignment states make aided NHC non-circular) | "dr"
    enable_zupt: bool = True
    enable_zaru: bool = True
    enable_nhc: bool = True
    nhc_adaptive: bool = True
    nhc_protect_biases: bool = True


@dataclass(frozen=True, slots=True)
class MountEstConfig:
    omega_straight_rps: float = 0.05
    min_excitation_mps2_sq: float = 40.0
    stable_deg: float = 0.5
    stable_window_s: float = 30.0
    remount_deg: float = 10.0
    min_stops: int = 1
    use_true_mount: bool = False
    refine_min_speed_mps: float = 5.0
    refine_min_epochs: int = 150


@dataclass(frozen=True, slots=True)
class MlConfig:
    windows_s: tuple[float, ...] = (0.5, 1.0, 2.0)
    stride_s: float = 0.1
    quantiles: tuple[float, float, float] = (0.1, 0.5, 0.9)
    n_estimators: int = 200
    learning_rate: float = 0.05
    max_depth: int = 3
    subsample: float = 0.8
    min_samples_leaf: int = 20
    spread_reject_mps: float = 8.0
    spread_downweight_mps: float = 4.0
    k_downweight: float = 4.0
    r_inflation: float = 4.0  # val seeds 30-39: ML errors are correlated for ~10 s; x1 gave DR ANEES 1.49, x4 1.03
    rate_hz: float = 1.0
    enabled: bool = True
    max_train_rows: int = 40000  # sklearn exact GBT: ~1 s per depth-4 tree at 40k rows; rows overlap at 10 Hz


@dataclass(frozen=True, slots=True)
class MapMatchConfig:
    psi_gate0_deg: float = 20.0
    kappa_amb: float = 2.0
    sigma_map_m: float = 0.75
    rate_hz: float = 1.0
    r_inflation: float = 4.0  # map offsets persist; val seeds 30-39: x1 cov95 0.87 (overconfident), x4 0.97, x9 0.97
    vertical_gate_m: float = 1.5  # half a parking-level height; +3 sigma_U is added at run time
    enabled: bool = True
    use_when_aided: bool = False


@dataclass(frozen=True, slots=True)
class FusionConfig:
    t_aid_s: float = 2.0
    n_rec: int = 5
    r_rec0: float = 4.0
    sigma_rec_m: float = 8.0
    output_rate_hz: float = 10.0
    late_max_s: float = 0.2
    recovery: bool = True  # RECOVERING mode: GNSS R x r_rec(i), decaying from r_rec0 to 1 over n_rec fixes


@dataclass(frozen=True, slots=True)
class EvalConfig:
    outage_lengths_s: tuple[float, ...] = (30.0, 60.0, 120.0)
    scenarios: tuple[str, ...] = SCENARIOS
    train_seeds: tuple[int, int] = (0, 30)
    val_seeds: tuple[int, int] = (30, 40)
    test_seeds: tuple[int, int] = (40, 50)
    ttr_threshold_m: float = 5.0
    ttr_hold_s: float = 5.0
    bootstrap_n: int = 2000
    mismatch_factor: float = 0.5


@dataclass(frozen=True, slots=True)
class StreamConfig:
    host: str = "0.0.0.0"
    port: int = 8443
    reorder_window_s: float = 0.2
    max_msg_bytes: int = 262144
    max_msgs_per_s: int = 200
    max_batch: int = 200


@dataclass(frozen=True, slots=True)
class AbraxasConfig:
    sim: SimConfig = field(default_factory=SimConfig)
    imu: ImuNoiseConfig = field(default_factory=ImuNoiseConfig)
    gnss: GnssNoiseConfig = field(default_factory=GnssNoiseConfig)
    mount: MountConfig = field(default_factory=MountConfig)
    outage: OutageConfig = field(default_factory=OutageConfig)
    eskf: EskfConfig = field(default_factory=EskfConfig)
    constraints: ConstraintConfig = field(default_factory=ConstraintConfig)
    mount_est: MountEstConfig = field(default_factory=MountEstConfig)
    ml: MlConfig = field(default_factory=MlConfig)
    mapmatch: MapMatchConfig = field(default_factory=MapMatchConfig)
    fusion: FusionConfig = field(default_factory=FusionConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)
    stream: StreamConfig = field(default_factory=StreamConfig)

    def to_dict(self) -> dict[str, Any]:
        return _to_plain(dataclasses.asdict(self))

    def replace(self, **sections: Any) -> AbraxasConfig:
        """Return a copy with whole sections or ``section__field`` values replaced."""
        top: dict[str, Any] = {}
        for key, val in sections.items():
            if "__" in key:
                sec, fld = key.split("__", 1)
                base = top.get(sec, getattr(self, sec))
                top[sec] = dataclasses.replace(base, **{fld: val})
            else:
                top[key] = val
        return dataclasses.replace(self, **top)


def _to_plain(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _to_plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_plain(v) for v in obj]
    return obj


def _build(cls: type, data: dict[str, Any]) -> Any:
    names = {f.name: f for f in fields(cls)}
    unknown = set(data) - set(names)
    if unknown:
        raise ValueError(f"unknown config key(s) for {cls.__name__}: {sorted(unknown)}")
    kwargs = {}
    for name, val in data.items():
        default = getattr(cls(), name)
        if dataclasses.is_dataclass(default):
            if not isinstance(val, dict):
                raise ValueError(f"section {name} must be a mapping")
            kwargs[name] = _build(type(default), val)
        elif isinstance(default, tuple):
            kwargs[name] = tuple(val)
        else:
            kwargs[name] = val
    return cls(**kwargs)


def default_config() -> AbraxasConfig:
    return AbraxasConfig()


def from_dict(data: dict[str, Any]) -> AbraxasConfig:
    return _build(AbraxasConfig, data)


def config_hash(cfg: AbraxasConfig) -> str:
    blob = json.dumps(cfg.to_dict(), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


# --------------------------------------------------------------------------- RNG


def make_rng(seed: int, scenario: str | None = None) -> np.random.Generator:
    """The single sanctioned constructor of a random generator (G2).

    With ``scenario`` the root is ``SeedSequence([seed, 1 + index(scenario)])``. Runs of different scenarios
    with the same seed then get independent sensor, mount and GNSS realisations, which keeps Monte-Carlo
    samples across scenarios independent.
    """
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError(f"seed must be a non-negative int, got {seed!r}")
    if scenario is None:
        return np.random.Generator(np.random.PCG64(int(seed)))
    if scenario not in SCENARIOS:
        raise ValueError(f"unknown scenario {scenario!r}")
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence([int(seed), 1 + SCENARIOS.index(scenario)])))


# Fixed order of the simulator's top-level streams (shared by simulate() and standalone build_route()).
SIM_STREAMS: tuple[str, ...] = ("route", "mount", "imu", "gnss", "outage", "gnss_grid", "mismatch")


def child_rng(rng: np.random.Generator, tag: str = "") -> np.random.Generator:
    """Derive an independent child stream from ``rng`` (consumes one draw of the parent).

    ``tag`` is documentation only; isolation comes from calling children in a fixed order.
    """
    return np.random.Generator(np.random.PCG64(int(rng.integers(0, 2**63 - 1))))


def streams(rng: np.random.Generator, tags: tuple[str, ...]) -> dict[str, np.random.Generator]:
    """Create one child per tag, in the given fixed order (stream isolation)."""
    return {t: child_rng(rng, t) for t in tags}


def sklearn_random_state(rng: np.random.Generator) -> int:
    """The only bridge from the project Generator to scikit-learn's ``random_state``."""
    return int(rng.integers(0, 2**31 - 1))


def git_commit(repo: Path | None = None) -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                             cwd=repo or Path(__file__).resolve().parents[1], timeout=5)
        return out.stdout.strip() or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def run_metadata(cfg: AbraxasConfig, seed: int, label: str = SIM_LABEL) -> dict[str, Any]:
    return {
        "config_hash": config_hash(cfg),
        "seed": int(seed),
        "git_commit": git_commit(),
        "numpy_version": np.__version__,
        "label": label,
    }
