// Vehicle kinematic constraints: stationary detection, ZUPT, ZARU and adaptive NHC
// (port of abraxas/nav/constraints.py, MATH.md §8). ZUPT/ZARU/NHC reuse the generic Eskf::update.
#pragma once

#include <cmath>
#include <cstddef>

#include "abraxas/config.hpp"
#include "abraxas/config_defaults.hpp"
#include "abraxas/eskf.hpp"
#include "abraxas/types.hpp"

namespace abraxas {

// Causal hysteresis detector on the last window_s of IMU samples (see the Python docstring for the rules).
class StationaryDetector {
 public:
  static constexpr std::size_t kMaxWin = 1024;

  ConstraintConfig cfg;
  double fs = 100.0;
  std::size_t n_win = 50;
  bool stationary = false;
  double timer = 0.0;
  double sigma_f = NAN;
  double mean_w = NAN;
  int n_transitions = 0;

  StationaryDetector() = default;
  StationaryDetector(const ConstraintConfig& c, double fs_hz) : cfg(c), fs(fs_hz) {
    const double r = std::nearbyint(c.window_s * fs_hz);  // Python round(): ties to even
    n_win = r < 2.0 ? 2 : static_cast<std::size_t>(r);
    if (n_win > kMaxWin) n_win = kMaxWin;
  }

  // Feed the new samples of one tick; returns the detector state after the tick.
  bool update(const Vec3* f, const Vec3* w, std::size_t n, bool has_gnss_speed, double gnss_speed) {
    for (std::size_t k = 0; k < n; ++k) {
      push(fn_, norm_row(f[k]));
      push(wn_, norm_row(w[k]));
      if (count_ < n_win) ++count_;
      head_ = (head_ + 1) % n_win;
    }
    if (count_ < n_win || n == 0) return stationary;
    // window in insertion order (oldest first), as the Python deque
    double* fw = fw_;  // member scratch: no per-tick stack arrays (and no false maybe-uninitialized under GCC)
    double* ww = ww_;
    for (std::size_t i = 0; i < n_win; ++i) {
      const std::size_t j = (head_ + i) % n_win;
      fw[i] = fn_[j];
      ww[i] = wn_[j];
    }
    const double nd = static_cast<double>(n_win);
    const double fmean = np_pairwise_sum(fw, n_win) / nd;
    for (std::size_t i = 0; i < n_win; ++i) {
      const double d = fw[i] - fmean;
      fw[i] = d * d;
    }
    sigma_f = std::sqrt(np_pairwise_sum(fw, n_win) / nd);
    mean_w = np_pairwise_sum(ww, n_win) / nd;
    const ConstraintConfig& c = cfg;
    const bool gnss_moving = has_gnss_speed && gnss_speed > c.gnss_speed_gate_mps;
    const double dt = static_cast<double>(n) / fs;
    Vec3 fsum = f[0];
    for (std::size_t k = 1; k < n; ++k) fsum = fsum + f[k];
    Vec3 f_now;
    for (int i = 0; i < 3; ++i) f_now[i] = fsum[i] / static_cast<double>(n);
    if (!stationary) {
      bool still = sigma_f < c.s_on_mps2 && mean_w < c.w_on_rps && !gnss_moving;
      if (has_block_ref_) {
        block_t_ += dt;
        if (sigma_f > c.s_off_mps2 || block_t_ >= cfg::stationary_launch_hold_s) {
          has_block_ref_ = false;
        } else if (norm3(f_now - block_ref_) > c.a_exit_mps2) {
          still = false;
        }
      }
      timer = still ? timer + dt : 0.0;
      if (timer >= c.t_on_s - 1e-9) {
        stationary = true;
        timer = 0.0;
        ++n_transitions;
        ref_sum_ = Vec3{};
        ref_n_ = 0;
        age_ = 0.0;
      }
    } else {
      Vec3 ref_mean;
      if (ref_n_ > 0)
        for (int i = 0; i < 3; ++i) ref_mean[i] = ref_sum_[i] / static_cast<double>(ref_n_);
      const bool launch = ref_n_ > 0 && norm3(f_now - ref_mean) > c.a_exit_mps2;
      const bool moving = sigma_f > c.s_off_mps2 || mean_w > c.w_off_rps || gnss_moving || launch;
      age_ += dt;
      if (!moving && age_ >= cfg::stationary_ref_delay_s) {
        ref_sum_ = ref_sum_ + fsum;
        ref_n_ += static_cast<long>(n);
      }
      timer = moving ? timer + dt : 0.0;
      if (timer >= c.t_off_s - 1e-9) {
        stationary = false;
        timer = 0.0;
        ++n_transitions;
        if (launch && ref_n_ > 0) {
          for (int i = 0; i < 3; ++i) block_ref_[i] = ref_sum_[i] / static_cast<double>(ref_n_);
          has_block_ref_ = true;
          block_t_ = 0.0;
        }
      }
    }
    return stationary;
  }

 private:
  double fn_[kMaxWin] = {};
  double wn_[kMaxWin] = {};
  double fw_[kMaxWin] = {};  // window scratch of update()
  double ww_[kMaxWin] = {};
  std::size_t head_ = 0;   // next write slot == oldest element once full
  std::size_t count_ = 0;
  Vec3 ref_sum_{};
  long ref_n_ = 0;
  Vec3 block_ref_{};
  bool has_block_ref_ = false;
  double block_t_ = 0.0;
  double age_ = 0.0;

  static double norm_row(const Vec3& v) { return std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]); }
  void push(double* buf, double val) { buf[head_] = val; }
};

// Zero velocity: z = 0, h = v, H = [0 I 0 0 0]. ``force`` bypasses the gate once standstill is confirmed.
inline UpdateResult zupt(Eskf& e, double sigma, bool force) {
  Mat<3, kNx> H{};
  for (std::size_t i = 0; i < 3; ++i) H(i, 3 + i) = 1.0;
  return e.update<3>(Meas::Zupt, -e.x.v, H, Mat3::identity() * (sigma * sigma), UpdateMode::Normal, force);
}

// Zero angular rate: the gyro then measures its bias, nu = w_mean - b_g, H = [0 0 0 0 +I].
inline UpdateResult zaru(Eskf& e, const Vec3& w_mean, double sigma) {
  Mat<3, kNx> H{};
  for (std::size_t i = 0; i < 3; ++i) H(i, 12 + i) = 1.0;
  return e.update<3>(Meas::Zaru, w_mean - e.x.bg, H, Mat3::identity() * (sigma * sigma));
}

inline double nhc_sigma_lat(const ConstraintConfig& c, double omega_z) {
  if (!c.nhc_adaptive) return c.nhc_sigma_lat0_mps;
  return c.nhc_sigma_lat0_mps + c.nhc_k_omega * std::fabs(omega_z);
}

// v_b = C_db C^T v and its (3, n) error-state Jacobian; with a filter-owned mount the mount columns are -[v_b×].
inline Vec3 body_velocity_jacobian(const Eskf& e, const Mat3& C_db_in, Mat<3, kNx>& H) {
  const bool has_mt = e.has_C_db;
  const Mat3 C_db = has_mt ? e.C_db : C_db_in;
  const Vec3 v_d = e.C.T() * e.x.v;
  H = Mat<3, kNx>{};
  H.set_block(0, 3, mul_bt(C_db, e.C));
  H.set_block(0, 6, C_db * skew3(v_d));
  const Vec3 v_b = C_db * v_d;
  if (has_mt) {
    const Mat3 ms = -skew3(v_b);
    for (std::size_t i = 0; i < 3; ++i) {
      H(i, kImt) = ms(i, 1);
      H(i, kImt + 1) = ms(i, 2);
    }
  }
  return v_b;
}

// Lateral and vertical body velocity are zero; lateral noise grows with the yaw rate (sideslip).
inline UpdateResult nhc(Eskf& e, const Mat3& C_db, double omega_z, const ConstraintConfig& c) {
  Mat<3, kNx> Hb;
  const Vec3 v_b = body_velocity_jacobian(e, C_db, Hb);
  Mat<2, 1> nu;
  nu[0] = -v_b[1];
  nu[1] = -v_b[2];
  Mat<2, kNx> H;
  for (std::size_t j = 0; j < kNx; ++j) {
    H(0, j) = Hb(1, j);
    H(1, j) = Hb(2, j);
  }
  const double sl = nhc_sigma_lat(c, omega_z);
  Mat<2, 2> R{};
  R(0, 0) = sl * sl;
  R(1, 1) = c.nhc_sigma_vert_mps * c.nhc_sigma_vert_mps;
  const UpdateMode mode = (c.nhc_protect_biases && std::fabs(omega_z) > c.nhc_omega_protect_rps)
                              ? UpdateMode::ConsiderBiases
                              : UpdateMode::Normal;
  return e.update<2>(Meas::Nhc, nu, H, R, mode);
}

}  // namespace abraxas
