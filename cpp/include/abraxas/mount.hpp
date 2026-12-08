// Online phone-mount alignment C_d^b from gravity at stops and GNSS-correlated acceleration
// (port of abraxas/nav/mount.py, MATH.md §8). Rows of C_db are the body FRD axes expressed in the device frame.
#pragma once

#include <cmath>
#include <cstddef>

#include "abraxas/config.hpp"
#include "abraxas/config_defaults.hpp"
#include "abraxas/types.hpp"

namespace abraxas {

class MountEstimator {
 public:
  static constexpr std::size_t kMaxHistory = 256;  // 1 Hz estimates over stable_window_s + 1 s

  MountEstConfig cfg;
  double fs = 100.0;
  int n_resets = 0;
  // state reset by reset()
  int n_stops = 0;
  Vec3 stop_dir_sum{};  // running sum of the stop directions in arrival order (== np.mean numerator)
  Vec3 S{};             // sum a_long * f_mean
  double E = 0.0;       // sum a_long^2
  int n_pairs = 0;
  bool has_C_db = false;
  Mat3 C_db{};
  bool converged = false;
  double angle_change_deg = INFINITY;
  int n_refine = 0;
  bool has_refined = false;
  Mat3 refined{};

  MountEstimator() { reset(); }
  MountEstimator(const MountEstConfig& c, double fs_hz) : cfg(c), fs(fs_hz) { reset(); }

  void reset() {
    n_stops = 0;
    stop_dir_sum = Vec3{};
    stop_sum_ = Vec3{};
    stop_n_ = 0;
    S = Vec3{};
    E = 0.0;
    n_pairs = 0;
    int_f_ = Vec3{};
    int_n_ = 0;
    int_wmax_ = 0.0;
    has_last_fix_ = false;
    has_C_db = false;
    hist_n_ = 0;
    hist_head_ = 0;
    converged = false;
    angle_change_deg = INFINITY;
    ref_x_ = Vec3{};
    ref_z_ = Vec3{};
    n_refine = 0;
    has_refined = false;
  }

  bool z_d(Vec3& z) const {
    if (n_stops == 0) return false;
    Vec3 m;
    for (int i = 0; i < 3; ++i) m[i] = stop_dir_sum[i] / static_cast<double>(n_stops);
    const double nm = norm3(m);
    for (int i = 0; i < 3; ++i) z[i] = m[i] / nm;
    return true;
  }

  // ---------------------------------------------------------------------------------- streaming inputs
  void add_imu(const Vec3* f, const Vec3* w, std::size_t n, bool stationary) {
    if (n == 0) return;
    Vec3 fs_ = f[0];
    for (std::size_t k = 1; k < n; ++k) fs_ = fs_ + f[k];
    if (stationary) {
      stop_sum_ = stop_sum_ + fs_;
      stop_n_ += static_cast<long>(n);
    } else {
      close_stop();
    }
    int_f_ = int_f_ + fs_;
    int_n_ += static_cast<long>(n);
    double wmax = 0.0;
    for (std::size_t k = 0; k < n; ++k) {
      const double wn = std::sqrt(w[k][0] * w[k][0] + w[k][1] * w[k][1] + w[k][2] * w[k][2]);
      if (k == 0 || wn > wmax) wmax = wn;
    }
    int_wmax_ = pymax(int_wmax_, wmax);
  }

  void add_gnss_speed(double t, double speed) {
    if (has_last_fix_ && int_n_ > 0) {
      const double dtg = t - last_fix_t_;
      if (0.5 <= dtg && dtg <= 1.5 && int_wmax_ < cfg.omega_straight_rps && pymax(last_fix_s_, speed) > 1.0) {
        const double a_long = (speed - last_fix_s_) / dtg;
        Vec3 fm;
        for (int i = 0; i < 3; ++i) fm[i] = int_f_[i] / static_cast<double>(int_n_);
        S = S + a_long * fm;
        E += a_long * a_long;
        ++n_pairs;
      }
    }
    has_last_fix_ = true;
    last_fix_t_ = t;
    last_fix_s_ = speed;
    int_f_ = Vec3{};
    int_n_ = 0;
    int_wmax_ = 0.0;
  }

  void gnss_gap() {
    has_last_fix_ = false;
    int_f_ = Vec3{};
    int_n_ = 0;
    int_wmax_ = 0.0;
  }

  void add_aided(const Mat3& C_dn, const Vec3& v_n, const Vec3& w_d) {
    const double sp = norm3(v_n);
    if (sp < cfg.refine_min_speed_mps || norm3(w_d) > cfg.omega_straight_rps) return;
    const Vec3 xv = C_dn.T() * v_n;
    for (int i = 0; i < 3; ++i) ref_x_[i] = ref_x_[i] + xv[i] / sp;
    ref_z_ = ref_z_ + C_dn.T() * vec3(0.0, 0.0, -1.0);
    ++n_refine;
    if (n_refine >= cfg.refine_min_epochs) {
      const double nx = norm3(ref_x_);
      Vec3 x;
      for (int i = 0; i < 3; ++i) x[i] = ref_x_[i] / nx;
      const double zx = dot3(ref_z_, x);
      Vec3 z = ref_z_ - zx * x;
      const double nz = norm3(z);
      for (int i = 0; i < 3; ++i) z[i] = z[i] / nz;
      const Vec3 y = cross3(z, x);
      Mat3 M;
      for (std::size_t j = 0; j < 3; ++j) {
        M(0, j) = x[j];
        M(1, j) = y[j];
        M(2, j) = z[j];
      }
      Mat3 R;
      if (nearest_rotation(M, R) == Status::Ok) {
        refined = R;
        has_refined = true;
      }
    }
  }

  // Refined (aided) mount when available, else the gravity/acceleration estimate and its flag.
  bool best(Mat3& C, bool& ok) const {
    if (has_refined) {
      C = refined;
      ok = true;
      return true;
    }
    if (!has_C_db) {
      ok = converged;
      return false;
    }
    C = C_db;
    ok = converged;
    return true;
  }

  void estimate(double t) {
    Vec3 z;
    if (!z_d(z) || n_pairs < 3) return;
    const double sz = dot3(S, z);
    const Vec3 xs = S - sz * z;
    const double nx = norm3(xs);
    if (nx < 1e-9) return;
    Vec3 x;
    for (int i = 0; i < 3; ++i) x[i] = xs[i] / nx;
    const Vec3 y = cross3(z, x);
    Mat3 M;
    for (std::size_t j = 0; j < 3; ++j) {
      M(0, j) = x[j];
      M(1, j) = y[j];
      M(2, j) = z[j];
    }
    Mat3 C;
    if (nearest_rotation(M, C) != Status::Ok) return;
    C_db = C;
    has_C_db = true;
    // history: append, then drop entries older than t - stable_window_s - 1
    if (hist_n_ == kMaxHistory) {  // full: drop the oldest (only reachable at > 1 Hz estimates)
      hist_head_ = (hist_head_ + 1) % kMaxHistory;
      --hist_n_;
    }
    const std::size_t slot = (hist_head_ + hist_n_) % kMaxHistory;
    hist_t_[slot] = t;
    hist_C_[slot] = C;
    ++hist_n_;
    while (hist_n_ > 0 && hist_t_[hist_head_] < t - cfg.stable_window_s - 1.0) {
      hist_head_ = (hist_head_ + 1) % kMaxHistory;
      --hist_n_;
    }
    bool have_old = false;
    Mat3 old;
    for (std::size_t i = 0; i < hist_n_; ++i) {
      const std::size_t j = (hist_head_ + i) % kMaxHistory;
      if (hist_t_[j] <= t - cfg.stable_window_s) {
        old = hist_C_[j];
        have_old = true;
      }
    }
    angle_change_deg = have_old ? degrees(rotation_angle(old, C)) : INFINITY;
    converged = E > cfg.min_excitation_mps2_sq && n_stops >= cfg.min_stops && angle_change_deg < cfg.stable_deg;
  }

 private:
  Vec3 stop_sum_{};
  long stop_n_ = 0;
  Vec3 int_f_{};
  long int_n_ = 0;
  double int_wmax_ = 0.0;
  bool has_last_fix_ = false;
  double last_fix_t_ = 0.0, last_fix_s_ = 0.0;
  Vec3 ref_x_{}, ref_z_{};
  double hist_t_[kMaxHistory] = {};
  Mat3 hist_C_[kMaxHistory];
  std::size_t hist_n_ = 0, hist_head_ = 0;

  void close_stop() {
    if (static_cast<double>(stop_n_) >= cfg::mount_min_stop_s * fs) {
      Vec3 fm;
      for (int i = 0; i < 3; ++i) fm[i] = stop_sum_[i] / static_cast<double>(stop_n_);
      const double nf = norm3(fm);
      Vec3 d;
      for (int i = 0; i < 3; ++i) d[i] = -fm[i] / nf;
      Vec3 z;
      if (z_d(z)) {
        double c = dot3(d, z);
        c = c < -1.0 ? -1.0 : (c > 1.0 ? 1.0 : c);
        if (degrees(std::acos(c)) > cfg.remount_deg) {
          ++n_resets;
          reset();
        }
      }
      stop_dir_sum = stop_dir_sum + d;
      ++n_stops;
    }
    stop_sum_ = Vec3{};
    stop_n_ = 0;
  }
};

}  // namespace abraxas
