// Causal INS/GNSS navigator: alignment, ESKF, GNSS updates, ZUPT/ZARU/NHC, online mount and the incremental
// stream driver (port of abraxas/nav/navigator.py, MATH.md §6–§8). The ML speed aider (ml_gate.hpp) plugs in through
// the tick hook and the causal feature extractor kept here; map matching is not ported.
//
// The navigator consumes only what a phone provides (device-frame IMU at a fixed rate, GNSS fixes with reported
// accuracy). All buffers are fixed-capacity members: nothing is allocated per sample.
#pragma once

#include <cmath>
#include <cstddef>

#include "abraxas/chi2_table.hpp"
#include "abraxas/config.hpp"
#include "abraxas/config_defaults.hpp"
#include "abraxas/constraints.hpp"
#include "abraxas/eskf.hpp"
#include "abraxas/ins.hpp"
#include "abraxas/ml_features.hpp"
#include "abraxas/mount.hpp"
#include "abraxas/types.hpp"

namespace abraxas {

enum class NavMode : int { Init = 0, Aided = 1, Dr = 2, Recovering = 3 };
enum class MountSource : int { Estimate = 0, Nominal = 1, Given = 2 };

struct GnssFix {
  double t = 0.0;
  Vec3 p{};  // ENU
  double acc_h = NAN, acc_v = NAN, speed = NAN, course_deg = NAN;
};

struct NavOptions {
  bool zupt = true;
  bool zaru = true;
  bool nhc = true;
  MountSource mount = MountSource::Estimate;
  Mat3 C_db_given{};                        // MountSource::Given (Python mount="true" / a calibration)
  double given_sigma_rad = radians(0.01);   // 1-sigma of the given mount
  bool gnss_velocity = true;
  bool estimate_biases = true;
  bool gnss_aiding = true;
  bool features = false;  // keep the causal ML feature extractor fed with every IMU sample (rung 3)
};

// FusionFlags.rung(k).nav_options() for rungs 0-3 (rung 3 = rung 2 + ML features; the ML aider itself is attached
// by the engine). Rung 4 needs map matching, Python-only.
inline bool nav_options_for_rung(int k, NavOptions& o) {
  o = NavOptions{};
  if (k == 0) {
    o.estimate_biases = false;
    o.zupt = o.zaru = o.nhc = false;
    o.mount = MountSource::Nominal;
    return true;
  }
  if (k == 1) {
    o.zupt = o.zaru = o.nhc = false;
    o.mount = MountSource::Nominal;
    return true;
  }
  o.features = k == 3;
  return k == 2 || k == 3;
}

struct NavUpdate {  // one entry of the Python NavLog.updates list
  double t;
  const char* name;
  double nis;
  int m;
  bool accepted;
};

// Per-axis sigmas from the reported 68 % accuracies (inflated by gnss_acc_k, floored).
inline void gnss_sigmas(const EskfConfig& c, double acc_h, double acc_v, double& sh, double& sv) {
  sh = pymax(c.gnss_sigma_floor_m, c.gnss_acc_k * acc_h / cfg::acc68);
  const double s = (std::isfinite(acc_v) && acc_v > 0) ? c.gnss_acc_k * acc_v : c.gnss_vsigma_ratio * sh;
  sv = pymax(c.gnss_sigma_floor_m, s);
}
// Split a total sigma into (time-correlated, white) parts (GNSS-error states on).
inline void split_gnss_sigma(const EskfConfig& c, double s, double& corr, double& white) {
  const double fr = c.gnss_bias_frac;
  corr = fr * s;
  white = pymax(c.gnss_white_floor_m, s * std::sqrt(1.0 - fr * fr));
}
inline void course_to_ven(double speed, double course_deg, double& ve, double& vn) {
  const double c = radians(course_deg);
  ve = speed * std::sin(c);
  vn = speed * std::cos(c);
}
// A q_d^n' that maps the measured specific force to +Up (yaw arbitrary).
inline Quat level_quaternion(const Vec3& f_mean) {
  const double nf = norm3(f_mean);
  Vec3 u;
  for (int i = 0; i < 3; ++i) u[i] = f_mean[i] / nf;
  const Vec3 ez = vec3(0.0, 0.0, 1.0);
  const double c = dot3(u, ez);
  const Vec3 axis = cross3(u, ez);
  const double s = norm3(axis);
  if (s < 1e-12) return c > 0 ? Quat{1.0, 0.0, 0.0, 0.0} : Quat{0.0, 1.0, 0.0, 0.0};
  const double ang = std::atan2(s, c);
  const double sh = std::sin(0.5 * ang);
  return Quat{std::cos(0.5 * ang), axis[0] / s * sh, axis[1] / s * sh, axis[2] / s * sh};
}
// Largest eigenvalue of a symmetric 2x2 [[a, b], [b, c]].
inline double max_eig_sym2(double a, double b, double c) {
  const double m = 0.5 * (a + c), d = 0.5 * (a - c);
  return m + std::sqrt(d * d + b * b);
}

// In-motion heading alignment without mount knowledge (see the Python docstring).
class HeadingAligner {
 public:
  static constexpr std::size_t kMaxPairs = 2048;
  double sc = 0.0, sd = 0.0, E = 0.0, F = 0.0;
  std::size_t n_pairs = 0;
  double min_energy = cfg::aligner_min_energy;
  int min_pairs = cfg::aligner_min_pairs;

  void reset() {
    sc = sd = E = F = 0.0;
    n_pairs = 0;
    aa_ = af_ = ff_ = 0.0;
  }
  void add(double f0, double f1, double a0, double a1) {
    sc += f0 * a1 - f1 * a0;
    sd += f0 * a0 + f1 * a1;
    E += a0 * a0 + a1 * a1;
    F += f0 * f0 + f1 * f1;
    if (n_pairs < kMaxPairs) {
      pf_[2 * n_pairs] = f0;
      pf_[2 * n_pairs + 1] = f1;
      pa_[2 * n_pairs] = a0;
      pa_[2 * n_pairs + 1] = a1;
    }
    aa_ += a0 * a0 + a1 * a1;  // moments for the (rare) case of more than kMaxPairs pairs
    af_ += f0 * a0 + f1 * a1;
    ff_ += f0 * f0 + f1 * f1;
    ++n_pairs;
  }
  bool ready() const {
    return n_pairs >= static_cast<std::size_t>(min_pairs) && E >= min_energy && F >= min_energy;
  }
  void solve(double& alpha, double& sig_alpha) {
    alpha = std::atan2(sc, sd);
    const double c = std::cos(alpha), s = std::sin(alpha);
    double ss;
    if (n_pairs <= kMaxPairs) {
      for (std::size_t k = 0; k < n_pairs; ++k) {
        const double f0 = pf_[2 * k], f1 = pf_[2 * k + 1];
        const double r0 = pa_[2 * k] - (c * f0 + (-s) * f1);
        const double r1 = pa_[2 * k + 1] - (s * f0 + c * f1);
        res_[2 * k] = r0 * r0;
        res_[2 * k + 1] = r1 * r1;
      }
      ss = np_pairwise_sum(res_, 2 * n_pairs);
    } else {  // sum |a - R f|^2 = |a|^2 - 2 a.(R f) + |f|^2 for a pure rotation R (algebraic, not bit-identical)
      ss = aa_ - 2.0 * (c * af_ + s * (sc)) + ff_;
    }
    const double denom = static_cast<double>(2 * n_pairs - 1 > 1 ? 2 * n_pairs - 1 : 1);
    const double sig_r = std::sqrt(ss / denom);
    sig_alpha = sig_r / std::sqrt(F);
  }

 private:
  double pf_[2 * kMaxPairs] = {};
  double pa_[2 * kMaxPairs] = {};
  double res_[2 * kMaxPairs] = {};
  double aa_ = 0.0, af_ = 0.0, ff_ = 0.0;
};

class Navigator {
 public:
  static constexpr std::size_t kBuf = 256;      // IMU samples between processed boundaries (>= tick + 2)
  static constexpr std::size_t kMaxPending = 64;
  static constexpr std::size_t kMaxLate = 16;
  static constexpr std::size_t kMaxTick = 64;

  using RecordFn = void (*)(void* ctx, const Navigator& nav);
  using UpdateFn = void (*)(void* ctx, const NavUpdate& u);
  using TickFn = void (*)(void* ctx, Navigator& nav);  // Python Navigator.hooks: after the constraints, before record

  NavConfig cfg;
  NavOptions opts;
  double fs, dt;
  StationaryDetector det;
  MountEstimator mount;
  NavMode mode = NavMode::Init;
  bool has_eskf = false;
  Eskf eskf;
  double t = 0.0;
  bool nhc_applied = false;
  int n_resets = 0;
  bool has_last_fix = false;
  GnssFix last_fix{};
  bool recovering = false;
  long tick = 0;
  double align_t = NAN, align_alpha = NAN, align_sigma_alpha = NAN;
  long n_late_applied = 0, n_late_dropped = 0, n_overflow = 0;
  double last_gnss_accept_t = -INFINITY;

  RecordFn on_record = nullptr;
  UpdateFn on_update = nullptr;
  void* cb_ctx = nullptr;
  TickFn on_tick = nullptr;
  void* tick_ctx = nullptr;
  MlFeatureExtractor features;  // fed only when opts.features

  Navigator(const NavConfig& c, const NavOptions& o)
      : cfg(c),
        opts(o),
        fs(c.imu_rate_hz),
        dt(1.0 / c.imu_rate_hz),
        det(c.constraints, c.imu_rate_hz),
        mount(c.mount_est, c.imu_rate_hz),
        eskf(c.eskf, NominalState{}, MatN{}, gravity_n(cfg::gravity_up_mps2)) {
    start_stream(0);
  }

  // ------------------------------------------------------------------------------------- mount
  bool external_mount(Mat3& C, double& sig) const {
    if (opts.mount == MountSource::Given) {
      C = opts.C_db_given;
      sig = opts.given_sigma_rad;
      return true;
    }
    if (opts.mount == MountSource::Nominal) {
      for (std::size_t k = 0; k < 9; ++k) C.a[k] = cfg::c_d2b_nominal[k];
      sig = radians(5.0);
      return true;
    }
    bool ok = false;
    const bool have = mount.best(C, ok);
    const double s = mount.has_refined ? cfg.eskf.mount_sigma0_deg : 2.0 * cfg.eskf.mount_sigma0_deg;
    sig = radians(s);
    return ok && have;
  }

  bool mount_C_db(Mat3& C) {
    if (mount.n_resets != mount_resets_seen_) {  // re-mount detected: drop the filter's mount
      mount_resets_seen_ = mount.n_resets;
      eskf.clear_mount();
    }
    if (!eskf.has_C_db) {
      Mat3 Ce;
      double sig;
      if (!external_mount(Ce, sig)) return false;
      eskf.set_mount(Ce, sig);
    }
    C = eskf.C_db;
    return true;
  }

  // The mount the constraints would use now, without side effects.
  bool mount_snapshot(Mat3& C) const {
    if (has_eskf && eskf.has_C_db) {
      C = eskf.C_db;
      return true;
    }
    double sig;
    return external_mount(C, sig);
  }

  // Python mount_snapshot() before its (C, ok) pair is collapsed: returns whether any mount matrix exists and sets
  // ``ok`` to whether it is usable. The ML aider down-weights on an existing but unconverged mount.
  bool mount_snapshot_ml(Mat3& C, bool& ok) const {
    if (has_eskf && eskf.has_C_db) {
      C = eskf.C_db;
      ok = true;
      return true;
    }
    if (opts.mount != MountSource::Estimate) {
      double sig;
      ok = external_mount(C, sig);
      return true;
    }
    bool conv = false;
    const bool have = mount.best(C, conv);
    ok = conv && have;
    return have;
  }

  // Causal navigator state for the ML features (Navigator.context()).
  MlContext ml_context() const {
    MlContext c;
    const double since = t - last_gnss_accept_t;
    c.t_since_gnss_loss_s = pymin(since, mlc::t_since_loss_cap_s);
    c.last_gnss_speed_mps = last_accept_speed_;
    c.zupt_active = det.stationary;
    bool ok = false;
    c.has_C_db = mount_snapshot_ml(c.C_db, ok);
    c.mount_ok = ok;
    return c;
  }

  double last_accept_speed() const { return last_accept_speed_; }

  // Report an update applied by a hook (Python nav._log).
  void log_update(const UpdateResult& r) { log(r); }

  // ------------------------------------------------------------------------------------- alignment
  void align_imu(const Vec3* f, const Vec3* w, std::size_t n_samples) {
    if (!has_q_rel_) {
      if (det.stationary && n_samples >= 2) {
        Vec3 sf = f[1], sw = w[1];
        for (std::size_t k = 2; k < n_samples; ++k) {
          sf = sf + f[k];
          sw = sw + w[k];
        }
        lvl_f_ = lvl_f_ + sf;
        lvl_w_ = lvl_w_ + sw;
        lvl_n_ += static_cast<long>(n_samples - 1);
      }
      if (static_cast<double>(lvl_n_) >= 2.0 * fs) {
        Vec3 fm;
        for (int i = 0; i < 3; ++i) {
          fm[i] = lvl_f_[i] / static_cast<double>(lvl_n_);
          bg0_[i] = lvl_w_[i] / static_cast<double>(lvl_n_);
        }
        q_rel_ = level_quaternion(fm);
        has_q_rel_ = true;
      }
      return;
    }
    // attitude-only propagation of q_d^n' while waiting for the heading
    NominalState x;
    x.q = q_rel_;
    x.bg = bg0_;
    NominalState x1;
    propagate_block(x, f, w, n_samples, dt, Vec3{}, x1, cs_);
    q_rel_ = x1.q;
    if (n_samples < 2) return;
    Vec3 s{};
    for (std::size_t k = 0; k + 1 < n_samples; ++k) {
      const Mat3 Cm = 0.5 * (cs_[k] + cs_[k + 1]);
      const Vec3 fn = Cm * (0.5 * (f[k] + f[k + 1]));
      s = (k == 0) ? fn : s + fn;
    }
    int_fn_ = int_fn_ + s;
    int_n_ += static_cast<long>(n_samples - 1);
  }

  void align_gnss(const GnssFix& fix) {
    const bool had_prev = has_prev_fix_;
    const GnssFix prev = prev_fix_;
    prev_fix_ = fix;
    has_prev_fix_ = true;
    const Vec3 int_fn = int_fn_;
    const long int_n = int_n_;
    int_fn_ = Vec3{};
    int_n_ = 0;
    if (!has_q_rel_ || !had_prev || !std::isfinite(fix.course_deg) || !std::isfinite(prev.course_deg) || int_n == 0)
      return;
    const double dtg = fix.t - prev.t;
    if (!(0.5 <= dtg && dtg <= 1.5)) return;
    double ve1, vn1, ve0, vn0;
    course_to_ven(fix.speed, fix.course_deg, ve1, vn1);
    course_to_ven(prev.speed, prev.course_deg, ve0, vn0);
    const double a0 = (ve1 - ve0) / dtg, a1 = (vn1 - vn0) / dtg;
    const double nd = static_cast<double>(int_n);
    aligner_.add(int_fn[0] / nd, int_fn[1] / nd, a0, a1);
    if (aligner_.ready()) start_eskf(fix);
  }

  void start_eskf(const GnssFix& fix) {
    double alpha, sig_alpha;
    aligner_.solve(alpha, sig_alpha);
    const Quat q_rot{std::cos(0.5 * alpha), 0.0, 0.0, std::sin(0.5 * alpha)};
    const Quat q = qmul(q_rot, q_rel_);
    double sh, sv;
    gnss_sigmas(cfg.eskf, fix.acc_h, fix.acc_v, sh, sv);
    double ve, vn;
    course_to_ven(fix.speed, fix.course_deg, ve, vn);
    NominalState x0;
    x0.p = fix.p;
    x0.v = vec3(ve, vn, 0.0);
    x0.q = q;
    x0.ba = Vec3{};
    x0.bg = opts.estimate_biases ? bg0_ : Vec3{};
    x0.t = t;
    const EskfConfig& c = cfg.eskf;
    MatN P0 = Eskf::default_P0(c);
    P0(0, 0) = sh * sh;
    P0(1, 1) = sh * sh;
    P0(2, 2) = sv * sv;
    P0(3, 3) = c.gnss_vel_sigma_mps * c.gnss_vel_sigma_mps;
    P0(4, 4) = c.gnss_vel_sigma_mps * c.gnss_vel_sigma_mps;
    P0(5, 5) = 0.5 * 0.5;
    const double m1 = pymax(sig_alpha, radians(1.0));
    P0(8, 8) = m1 * m1 + radians(1.0) * radians(1.0);
    if (opts.estimate_biases)
      for (std::size_t i = 12; i < 15; ++i) P0(i, i) = 5e-4 * 5e-4;
    double bh, wh, bv, wv;
    split_gnss_sigma(c, sh, bh, wh);
    split_gnss_sigma(c, sv, bv, wv);
    const double sb2[3] = {bh * bh, bh * bh, bv * bv};
    for (std::size_t i = 0; i < 3; ++i) {
      P0(kIgb + i, kIgb + i) = sb2[i];
      P0(i, kIgb + i) = -sb2[i];
      P0(kIgb + i, i) = -sb2[i];
    }
    eskf = Eskf(c, x0, P0, gravity_n(cfg::gravity_up_mps2));
    eskf.freeze_biases = !opts.estimate_biases;
    eskf.set_gnss_bias_sigma(bh, bv);
    has_eskf = true;
    align_t = t;
    align_alpha = alpha;
    align_sigma_alpha = sig_alpha;
    mode = NavMode::Aided;
    last_gnss_accept_t = t;
  }

  // ------------------------------------------------------------------------------------- main steps
  // Samples f[0..N] (f[0] = last sample of the previous block); ``ts``: times of f[1..N] (default: the dt grid).
  void imu_block(const Vec3* f, const Vec3* w, std::size_t n_samples, double t_end, const double* ts = nullptr) {
    if (opts.features) {
      const std::size_t nn = n_samples > 0 ? n_samples - 1 : 0;
      for (std::size_t i = 0; i < nn; ++i)
        features.push(ts ? ts[i] : t_end - static_cast<double>(nn - 1 - i) * dt, f[1 + i], w[1 + i]);
    }
    const bool has_speed = has_last_speed_ && (t_end - last_fix_t_ < 1.5);
    const std::size_t n_new = n_samples > 0 ? n_samples - 1 : 0;
    const bool stationary = det.update(f + 1, w + 1, n_new, has_speed, last_speed_);
    mount.add_imu(f + 1, w + 1, n_new, stationary);
    t = t_end;
    if (!has_eskf) {
      align_imu(f, w, n_samples);
      return;
    }
    eskf.predict_block(f, w, n_samples, dt, cs_);
    eskf.x.t = t_end;
  }

  void constraints_tick(const Vec3* w_block, std::size_t n) {
    if (!has_eskf || n == 0) return;
    Eskf& e = eskf;
    const ConstraintConfig& c = cfg.constraints;
    nhc_applied = false;
    Vec3 ws = w_block[0];
    for (std::size_t k = 1; k < n; ++k) ws = ws + w_block[k];
    Vec3 w_mean;
    for (int i = 0; i < 3; ++i) w_mean[i] = ws[i] / static_cast<double>(n);
    if (det.stationary) {
      stat_time_ += static_cast<double>(n) * dt;
      if (opts.zupt && c.enable_zupt && stat_time_ >= c.zupt_delay_s) {
        // end-of-braking creep: no ZUPT until it has decayed (MATH.md section 8)
        const double creep = c.zupt_creep_sigma_mps * std::exp(-stat_time_ / c.zupt_creep_tau_s);
        log(zupt(e, std::hypot(c.sigma_zupt_mps, creep), stat_time_ >= c.zupt_force_after_s));
      }
      if (opts.zaru && c.enable_zaru) {
        const double arw = cfg.eskf.gyro_arw_rps_per_rthz;
        const double sig = pymax(c.sigma_zaru_floor_rps, arw / std::sqrt(static_cast<double>(n) * dt));
        log(zaru(e, w_mean, sig));
      }
      return;
    }
    stat_time_ = 0.0;
    const bool aided = t - last_gnss_accept_t <= cfg.fusion.t_aid_s;
    if (aided && opts.mount == MountSource::Estimate) mount.add_aided(e.C, e.x.v, w_mean - e.x.bg);
    if (!(opts.nhc && c.enable_nhc) || (c.nhc_when_dr && aided)) return;
    Mat3 C_db;
    if (!mount_C_db(C_db)) return;
    if (std::sqrt(e.x.v[0] * e.x.v[0] + e.x.v[1] * e.x.v[1]) < c.nhc_v_min_mps) return;
    const double omega_z = (C_db * (w_mean - e.x.bg))[2];
    log(nhc(e, C_db, omega_z, c));
    nhc_applied = true;
  }

  void gnss(const GnssFix& fix, double t_sample, double extra_var) {
    last_fix = fix;
    has_last_fix = true;
    if (last_fix_t_ > -INFINITY && fix.t - last_fix_t_ > 1.5) mount.gnss_gap();
    last_fix_t_ = fix.t;
    last_speed_ = fix.speed;
    has_last_speed_ = true;
    mount.add_gnss_speed(fix.t, fix.speed);
    if (opts.mount == MountSource::Estimate) mount.estimate(fix.t);
    if (!has_eskf) {
      align_gnss(fix);
      return;
    }
    Eskf& e = eskf;
    const EskfConfig& c = cfg.eskf;
    if (!opts.gnss_aiding) return;
    double sh, sv, bh, wh, bv, wv;
    gnss_sigmas(c, fix.acc_h, fix.acc_v, sh, sv);
    split_gnss_sigma(c, sh, bh, wh);
    split_gnss_sigma(c, sv, bv, wv);
    e.set_gnss_bias_sigma(bh, bv);
    const Vec3 p_at = fix.p + e.x.v * (t_sample - fix.t);  // fix time -> filter sample time
    const FusionConfig& fc = cfg.fusion;
    const bool after_dr = last_gnss_accept_t > -INFINITY && fix.t - last_gnss_accept_t > fc.t_aid_s;
    if (fc.recovery && !recovering && after_dr) {
      recovering = true;
      rec_i_ = 0;
      rec_good_ = 0;
    }
    double r_rec = 1.0;
    if (recovering)
      r_rec = pymax(1.0, fc.r_rec0 - (fc.r_rec0 - 1.0) * static_cast<double>(rec_i_) / static_cast<double>(fc.n_rec));
    double r_scale = 1.0;
    if (c.gnss_adaptive_r) {
      const double v = nis_ema_ / 3.0;
      r_scale = v < 1.0 ? 1.0 : (v > c.gnss_adaptive_max ? c.gnss_adaptive_max : v);
    }
    if (extra_var > 0.0) {
      wh = std::hypot(wh, std::sqrt(extra_var));
      wv = std::hypot(wv, std::sqrt(extra_var));
    }
    const UpdateResult r = e.gnss_position(p_at, wh, wv, r_scale * r_rec);
    if (std::isfinite(r.nis)) {
      const double a = c.gnss_adaptive_alpha;
      nis_ema_ = (1 - a) * nis_ema_ + a * pymin(r.nis * r_scale * r_rec, 50.0);
    }
    if (recovering) {
      ++rec_i_;
      const bool good = r.accepted && kNis3Lo <= r.nis && r.nis <= kNis3Hi;
      rec_good_ = good ? rec_good_ + 1 : 0;
      const double sig_h = std::sqrt(max_eig_sym2(e.P(0, 0), e.P(0, 1), e.P(1, 1)));
      if (rec_good_ >= fc.n_rec && sig_h < fc.sigma_rec_m) recovering = false;
    }
    log(r);
    if (r.accepted) {
      last_gnss_accept_t = fix.t;
      last_accept_speed_ = fix.speed;
      if (opts.gnss_velocity && c.use_gnss_velocity && std::isfinite(fix.course_deg)) {
        double ve, vn;
        course_to_ven(fix.speed, fix.course_deg, ve, vn);
        log(e.gnss_velocity_h(ve, vn, c.gnss_vel_sigma_mps));
      }
    } else if (e.consecutive_rejects[static_cast<int>(Meas::GnssPos)] >= c.reject_reset_k) {
      Vec3 v;
      const Vec3* vp = nullptr;
      if (std::isfinite(fix.course_deg)) {
        double ve, vn;
        course_to_ven(fix.speed, fix.course_deg, ve, vn);
        v = vec3(ve, vn, e.x.v[2]);
        vp = &v;
      }
      e.reset_position(p_at, wh, wv, vp, 1.0);
      e.consecutive_rejects[static_cast<int>(Meas::GnssPos)] = 0;
      ++n_resets;
      if (on_update) on_update(cb_ctx, NavUpdate{fix.t, "gnss_reset", NAN, 3, true});
      last_gnss_accept_t = fix.t;
    }
  }

  void record() {
    const double t_aid = cfg.fusion.t_aid_s;
    if (!has_eskf) {
      mode = NavMode::Init;
    } else if (t - last_gnss_accept_t > t_aid) {
      mode = NavMode::Dr;
    } else {
      mode = recovering ? NavMode::Recovering : NavMode::Aided;
    }
    if (has_eskf) {
      mount_ok = eskf.has_C_db;
    } else {
      Mat3 C;
      double sig;
      mount_ok = external_mount(C, sig);
    }
    stationary_at_record = det.stationary;
    ++tick;
    if (on_record) on_record(cb_ctx, *this);
  }
  bool mount_ok = false;
  bool stationary_at_record = false;

  // ------------------------------------------------------------------------------------- incremental driver
  // Causal incremental processing: a block boundary at sample b is decided once sample b+1 has arrived, so every
  // fix with t_b <= t_fix < t_b+1 is applied at sample b, exactly as a whole-recording replay does.
  void start_stream(int tick_samples) {
    if (tick_samples > 0) {
      tick_n_ = static_cast<std::size_t>(tick_samples);
    } else {
      const double r = std::nearbyint(fs / cfg.fusion.output_rate_hz);
      tick_n_ = r < 1.0 ? 1 : static_cast<std::size_t>(r);
    }
    if (tick_n_ > kMaxTick) tick_n_ = kMaxTick;
    k0_ = 0;
    n_ = 0;
    nb_ = 0;
    nwtail_ = 0;
    npend_ = 0;
    seq_ = 0;
    nlate_ = 0;
    next_tick_ = static_cast<long>(tick_n_);
  }

  Status feed_gnss(const GnssFix& fix) {
    if (!std::isfinite(fix.t) || !all_finite3(fix.p)) return Status::BadInput;
    if (k0_ >= 1 && nb_ >= 2 && fix.t < bt_[1]) {  // late: its sample was already processed
      const double lag = pymax(0.0, bt_[nb_ - 1] - fix.t);
      if (lag <= cfg.fusion.late_max_s && nlate_ < kMaxLate) {
        late_[nlate_++] = fix;
        ++n_late_applied;
        return Status::Ok;
      }
      ++n_late_dropped;
      return Status::Rejected;
    }
    if (npend_ >= kMaxPending) {
      ++n_overflow;
      return Status::Overflow;
    }
    // bisect.insort on (t, seq): after every pending fix with t <= fix.t
    std::size_t pos = npend_;
    while (pos > 0 && pend_[pos - 1].t > fix.t) {
      pend_[pos] = pend_[pos - 1];
      pend_seq_[pos] = pend_seq_[pos - 1];
      --pos;
    }
    pend_[pos] = fix;
    pend_seq_[pos] = seq_++;
    ++npend_;
    return Status::Ok;
  }

  Status feed_imu(double ts, const Vec3& f, const Vec3& w) {
    if (!std::isfinite(ts) || !all_finite3(f) || !all_finite3(w)) return Status::BadInput;
    if (nb_ > 0 && !(ts > bt_[nb_ - 1])) return Status::BadInput;  // strictly increasing time
    if (nb_ >= kBuf) {
      ++n_overflow;
      return Status::Overflow;
    }
    bt_[nb_] = ts;
    bf_[nb_] = f;
    bw_[nb_] = w;
    ++nb_;
    ++n_;
    process(false);
    return Status::Ok;
  }

  void finish() { process(true); }

  long samples_received() const { return n_; }

 private:
  // alignment state
  Vec3 lvl_f_{}, lvl_w_{};
  long lvl_n_ = 0;
  bool has_q_rel_ = false;
  Quat q_rel_{};
  Vec3 bg0_{};
  HeadingAligner aligner_;
  Vec3 int_fn_{};
  long int_n_ = 0;
  bool has_prev_fix_ = false;
  GnssFix prev_fix_{};
  double last_fix_t_ = -INFINITY;
  bool has_last_speed_ = false;
  double last_speed_ = NAN;
  double last_accept_speed_ = NAN;
  double stat_time_ = 0.0;
  int mount_resets_seen_ = 0;
  double nis_ema_ = 3.0;
  int rec_i_ = 0, rec_good_ = 0;
  // stream state
  std::size_t tick_n_ = 10;
  long k0_ = 0, n_ = 0, next_tick_ = 10;
  double bt_[kBuf] = {};
  Vec3 bf_[kBuf];
  Vec3 bw_[kBuf];
  std::size_t nb_ = 0;
  Vec3 wtail_[kMaxTick];
  std::size_t nwtail_ = 0;
  GnssFix pend_[kMaxPending];
  long pend_seq_[kMaxPending] = {};
  std::size_t npend_ = 0;
  long seq_ = 0;
  GnssFix late_[kMaxLate];
  std::size_t nlate_ = 0;
  Mat3 cs_[kBuf];
  Vec3 whist_[kBuf + kMaxTick];

  void log(const UpdateResult& r) {
    if (on_update) on_update(cb_ctx, NavUpdate{r.t, meas_name(r.name), r.nis, r.m, r.accepted});
  }

  long fix_sample(double t_fix) const {  // k0 + searchsorted(bt, t_fix, 'right') - 1
    std::size_t lo = 0, hi = nb_;
    while (lo < hi) {
      const std::size_t mid = (lo + hi) / 2;
      if (bt_[mid] <= t_fix) {
        lo = mid + 1;
      } else {
        hi = mid;
      }
    }
    return k0_ + static_cast<long>(lo) - 1;
  }
  long next_multiple() const {
    const long k = k0_ + 1;
    const long tn = static_cast<long>(tick_n_);
    return ((k + tn - 1) / tn) * tn;
  }
  void pop_pending_front() {
    for (std::size_t i = 1; i < npend_; ++i) {
      pend_[i - 1] = pend_[i];
      pend_seq_[i - 1] = pend_seq_[i];
    }
    --npend_;
  }

  void process(bool final) {
    const long last = n_ - 1;
    while (n_ - k0_ >= 2) {
      const long decidable = final ? last : last - 1;
      const long lo = k0_ > 1 ? k0_ : 1;
      while (npend_ > 0 && fix_sample(pend_[0].t) < lo) pop_pending_front();  // before the first sample
      const bool have_fix = npend_ > 0;
      const long b_fix = have_fix ? fix_sample(pend_[0].t) : 0;
      const long nt = next_multiple();
      bool have = false;
      long b = 0;
      if (nt <= decidable) {
        b = nt;
        have = true;
      }
      if (have_fix && b_fix <= decidable && (!have || b_fix < b)) {
        b = b_fix;
        have = true;
      }
      if (final && !have && last > k0_) {
        b = last;
        have = true;
      }
      if (!have) return;
      GnssFix fixes[kMaxPending];
      std::size_t nf = 0;
      while (npend_ > 0 && fix_sample(pend_[0].t) == b) {
        fixes[nf++] = pend_[0];
        pop_pending_front();
      }
      block(b, fixes, nf, final && b == last);
    }
  }

  void block(long b, const GnssFix* fixes, std::size_t nf, bool is_last) {
    const std::size_t r = static_cast<std::size_t>(b - k0_);
    imu_block(bf_, bw_, r + 1, bt_[r], bt_ + 1);
    for (std::size_t i = 0; i < nlate_; ++i) {  // extrapolated by the filter velocity; R inflated by (|v| lag)^2
      const double lag = bt_[r] - late_[i].t;
      const double sp = has_eskf ? norm3(eskf.x.v) : 0.0;
      const double ev = sp * lag;
      gnss(late_[i], bt_[r], ev * ev);
    }
    nlate_ = 0;
    for (std::size_t i = 0; i < nf; ++i) gnss(fixes[i], bt_[r], 0.0);
    // w history = wtail + bw[1..r] (or bw[0..r] before the first boundary)
    std::size_t nh = 0;
    if (k0_ > 0) {
      for (std::size_t i = 0; i < nwtail_; ++i) whist_[nh++] = wtail_[i];
      for (std::size_t i = 1; i <= r; ++i) whist_[nh++] = bw_[i];
    } else {
      for (std::size_t i = 0; i <= r; ++i) whist_[nh++] = bw_[i];
    }
    const std::size_t ntail = nh < tick_n_ ? nh : tick_n_;
    const Vec3* tail = whist_ + (nh - ntail);
    if (b >= next_tick_ || is_last) {
      constraints_tick(tail, ntail);
      if (on_tick) on_tick(tick_ctx, *this);
      record();
      next_tick_ = b + static_cast<long>(tick_n_);
    }
    for (std::size_t i = 0; i < ntail; ++i) wtail_[i] = tail[i];
    nwtail_ = ntail;
    // drop the processed samples, keep sample b as the new buffer start
    const std::size_t keep = nb_ - r;
    for (std::size_t i = 0; i < keep; ++i) {
      bt_[i] = bt_[r + i];
      bf_[i] = bf_[r + i];
      bw_[i] = bw_[r + i];
    }
    nb_ = keep;
    k0_ = b;
  }
};

}  // namespace abraxas
