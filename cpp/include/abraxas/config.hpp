// Runtime configuration structs mirroring abraxas/config.py. Every default comes from the generated
// config_defaults.hpp (python -m abraxas export-cpp-constants); no number is typed here.
#pragma once

#include "abraxas/config_defaults.hpp"

namespace abraxas {

struct EskfConfig {
  double init_pos_sigma_m = cfg::eskf_init_pos_sigma_m;
  double init_vel_sigma_mps = cfg::eskf_init_vel_sigma_mps;
  double init_rollpitch_sigma_deg = cfg::eskf_init_rollpitch_sigma_deg;
  double init_yaw_sigma_deg = cfg::eskf_init_yaw_sigma_deg;
  double accel_vrw_mps2_per_rthz = cfg::eskf_accel_vrw_mps2_per_rthz;
  double gyro_arw_rps_per_rthz = cfg::eskf_gyro_arw_rps_per_rthz;
  double accel_bias_gm_sigma_mps2 = cfg::eskf_accel_bias_gm_sigma_mps2;
  double accel_bias_tau_s = cfg::eskf_accel_bias_tau_s;
  double gyro_bias_gm_sigma_rps = cfg::eskf_gyro_bias_gm_sigma_rps;
  double gyro_bias_tau_s = cfg::eskf_gyro_bias_tau_s;
  double init_accel_bias_sigma_mps2 = cfg::eskf_init_accel_bias_sigma_mps2;
  double init_gyro_bias_sigma_rps = cfg::eskf_init_gyro_bias_sigma_rps;
  double q_accel_inflation = cfg::eskf_q_accel_inflation;
  double q_gyro_inflation = cfg::eskf_q_gyro_inflation;
  double gate_prob = cfg::eskf_gate_prob;
  int reject_reset_k = cfg::eskf_reject_reset_k;
  double gnss_acc_k = cfg::eskf_gnss_acc_k;
  double gnss_sigma_floor_m = cfg::eskf_gnss_sigma_floor_m;
  double gnss_bias_tau_s = cfg::eskf_gnss_bias_tau_s;
  double gnss_bias_frac = cfg::eskf_gnss_bias_frac;
  double gnss_white_floor_m = cfg::eskf_gnss_white_floor_m;
  bool gnss_adaptive_r = cfg::eskf_gnss_adaptive_r;
  double gnss_adaptive_alpha = cfg::eskf_gnss_adaptive_alpha;
  double gnss_adaptive_max = cfg::eskf_gnss_adaptive_max;
  double mount_sigma0_deg = cfg::eskf_mount_sigma0_deg;
  double mount_rw_deg_per_rt_s = cfg::eskf_mount_rw_deg_per_rt_s;
  double gyro_scale_q = cfg::eskf_gyro_scale_q;
  double accel_scale_q = cfg::eskf_accel_scale_q;
  double scale_corr_s = cfg::eskf_scale_corr_s;
  double gnss_vsigma_ratio = cfg::eskf_gnss_vsigma_ratio;
  double gnss_vel_sigma_mps = cfg::eskf_gnss_vel_sigma_mps;
  bool use_gnss_velocity = cfg::eskf_use_gnss_velocity;
};
static_assert(cfg::eskf_gnss_bias_states && cfg::eskf_mount_states,
              "the C++ ESKF implements the 20-state layout (15 nav + 3 GNSS error + 2 mount)");

struct ConstraintConfig {
  double window_s = cfg::constraints_window_s;
  double t_on_s = cfg::constraints_t_on_s;
  double t_off_s = cfg::constraints_t_off_s;
  double s_on_mps2 = cfg::constraints_s_on_mps2;
  double s_off_mps2 = cfg::constraints_s_off_mps2;
  double w_on_rps = cfg::constraints_w_on_rps;
  double w_off_rps = cfg::constraints_w_off_rps;
  double a_exit_mps2 = cfg::constraints_a_exit_mps2;
  double gnss_speed_gate_mps = cfg::constraints_gnss_speed_gate_mps;
  double sigma_zupt_mps = cfg::constraints_sigma_zupt_mps;
  double zupt_force_after_s = cfg::constraints_zupt_force_after_s;
  double zupt_delay_s = cfg::constraints_zupt_delay_s;
  double zupt_creep_sigma_mps = cfg::constraints_zupt_creep_sigma_mps;
  double zupt_creep_tau_s = cfg::constraints_zupt_creep_tau_s;
  double sigma_zaru_floor_rps = cfg::constraints_sigma_zaru_floor_rps;
  double nhc_sigma_lat0_mps = cfg::constraints_nhc_sigma_lat0_mps;
  double nhc_k_omega = cfg::constraints_nhc_k_omega;
  double nhc_sigma_vert_mps = cfg::constraints_nhc_sigma_vert_mps;
  double nhc_omega_protect_rps = cfg::constraints_nhc_omega_protect_rps;
  double nhc_v_min_mps = cfg::constraints_nhc_v_min_mps;
  bool nhc_when_dr = cfg::constraints_nhc_when[0] == 'd';  // "dr" | "always"
  bool enable_zupt = cfg::constraints_enable_zupt;
  bool enable_zaru = cfg::constraints_enable_zaru;
  bool enable_nhc = cfg::constraints_enable_nhc;
  bool nhc_adaptive = cfg::constraints_nhc_adaptive;
  bool nhc_protect_biases = cfg::constraints_nhc_protect_biases;
};

struct MountEstConfig {
  double omega_straight_rps = cfg::mount_est_omega_straight_rps;
  double min_excitation_mps2_sq = cfg::mount_est_min_excitation_mps2_sq;
  double stable_deg = cfg::mount_est_stable_deg;
  double stable_window_s = cfg::mount_est_stable_window_s;
  double remount_deg = cfg::mount_est_remount_deg;
  int min_stops = cfg::mount_est_min_stops;
  double refine_min_speed_mps = cfg::mount_est_refine_min_speed_mps;
  int refine_min_epochs = cfg::mount_est_refine_min_epochs;
};

struct FusionConfig {
  double t_aid_s = cfg::fusion_t_aid_s;
  int n_rec = cfg::fusion_n_rec;
  double r_rec0 = cfg::fusion_r_rec0;
  double sigma_rec_m = cfg::fusion_sigma_rec_m;
  double output_rate_hz = cfg::fusion_output_rate_hz;
  double late_max_s = cfg::fusion_late_max_s;
  bool recovery = cfg::fusion_recovery;
};

// ML speed pseudo-measurement gate (abraxas/ml/gate.py); the training-only fields are not mirrored.
struct MlConfig {
  double spread_reject_mps = cfg::ml_spread_reject_mps;
  double spread_downweight_mps = cfg::ml_spread_downweight_mps;
  double k_downweight = cfg::ml_k_downweight;
  double r_inflation = cfg::ml_r_inflation;
  double rate_hz = cfg::ml_rate_hz;
  bool enabled = cfg::ml_enabled;
};

struct NavConfig {
  double imu_rate_hz = cfg::sim_imu_rate_hz;
  EskfConfig eskf{};
  ConstraintConfig constraints{};
  MountEstConfig mount_est{};
  FusionConfig fusion{};
  MlConfig ml{};
};

}  // namespace abraxas
