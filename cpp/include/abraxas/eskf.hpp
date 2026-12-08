// Error-state Kalman filter (PLAYBOOK 6.2; port of abraxas/nav/eskf.py, MATH.md §7).
//
// Error state (20): [dp, dv, dθ, dba, dbg | db_gnss (3, Gauss-Markov) | dε_mount y,z (2, random constant)],
// local attitude error q = q̂ ⊗ Exp(dθ). Everything is in the IMU (device) frame d; the vehicle frame only enters
// through the filter-owned mount C_db used by the constraints. Taylor discretization only (the parity reference).
// Statement order follows the Python code so that the two can be diffed side by side.
#pragma once

#include <cmath>
#include <cstddef>

#include "abraxas/chi2_table.hpp"
#include "abraxas/config.hpp"
#include "abraxas/ins.hpp"
#include "abraxas/types.hpp"

namespace abraxas {

inline constexpr std::size_t kNx = 20;    // error-state dimension
inline constexpr std::size_t kNnav = 15;  // navigation block
inline constexpr std::size_t kIgb = 15;   // GNSS-error states
inline constexpr std::size_t kImt = 18;   // mount-misalignment states (y, z)
static_assert(kImt + 2 == kNx && kIgb + 3 == kImt, "state layout");

using MatN = Mat<kNx, kNx>;
using Mat15 = Mat<kNnav, kNnav>;

enum class Meas : int { GnssPos = 0, GnssVel = 1, Zupt = 2, Zaru = 3, Nhc = 4, MlSpeed = 5, Count = 6 };
inline const char* meas_name(Meas m) {
  switch (m) {
    case Meas::GnssPos: return "gnss_pos";
    case Meas::GnssVel: return "gnss_vel";
    case Meas::Zupt: return "zupt";
    case Meas::Zaru: return "zaru";
    case Meas::Nhc: return "nhc";
    case Meas::MlSpeed: return "ml_speed";
    default: return "?";
  }
}

enum class UpdateMode : int { Normal = 0, ConsiderBiases = 1 };

struct UpdateResult {
  Meas name = Meas::GnssPos;
  double t = 0.0;
  int m = 0;
  double nis = NAN;
  double threshold = NAN;
  bool accepted = false;
  Status status = Status::Ok;
};

class Eskf {
 public:
  static constexpr std::size_t kNisRing = 64;

  EskfConfig cfg;
  NominalState x;
  MatN P;
  Vec3 g;
  bool freeze_biases = false;  // ablation R0: biases never estimated (considered in P)
  Mat3 C;
  double gqg_diag[kNnav] = {};
  Vec3 gb{};
  Vec3 sig_gb{};
  Mat3 C_db{};
  bool has_C_db = false;
  int consecutive_rejects[static_cast<int>(Meas::Count)] = {};
  long n_predict = 0;
  UpdateResult nis_ring[kNisRing];
  std::size_t nis_count = 0;

  // Python Eskf.__init__ (P0 must be 20x20).
  Eskf(const EskfConfig& c, const NominalState& x0, const MatN& P0, const Vec3& g_n) : cfg(c), x(x0), P(P0), g(g_n) {
    C = q2dcm(x.q);
    const double qc_a = cfg.q_accel_inflation * (cfg.accel_vrw_mps2_per_rthz * cfg.accel_vrw_mps2_per_rthz);
    const double qc_g = cfg.q_gyro_inflation * (cfg.gyro_arw_rps_per_rthz * cfg.gyro_arw_rps_per_rthz);
    const double qc_ba = 2 * (cfg.accel_bias_gm_sigma_mps2 * cfg.accel_bias_gm_sigma_mps2) / cfg.accel_bias_tau_s;
    const double qc_bg = 2 * (cfg.gyro_bias_gm_sigma_rps * cfg.gyro_bias_gm_sigma_rps) / cfg.gyro_bias_tau_s;
    for (int i = 0; i < 3; ++i) {
      gqg_diag[i] = 0.0;
      gqg_diag[3 + i] = qc_a;
      gqg_diag[6 + i] = qc_g;
      gqg_diag[9 + i] = qc_ba;
      gqg_diag[12 + i] = qc_bg;
    }
    sig_gb = vec3(cfg.init_pos_sigma_m, cfg.init_pos_sigma_m, cfg.init_pos_sigma_m);
  }

  // Eskf.default_P0
  static MatN default_P0(const EskfConfig& c) {
    MatN P0{};
    const double rp = radians(c.init_rollpitch_sigma_deg), yw = radians(c.init_yaw_sigma_deg);
    for (int i = 0; i < 3; ++i) {
      P0(i, i) = c.init_pos_sigma_m * c.init_pos_sigma_m;
      P0(3 + i, 3 + i) = c.init_vel_sigma_mps * c.init_vel_sigma_mps;
      P0(9 + i, 9 + i) = c.init_accel_bias_sigma_mps2 * c.init_accel_bias_sigma_mps2;
      P0(12 + i, 12 + i) = c.init_gyro_bias_sigma_rps * c.init_gyro_bias_sigma_rps;
      P0(kIgb + i, kIgb + i) = c.init_pos_sigma_m * c.init_pos_sigma_m;
    }
    P0(6, 6) = rp * rp;
    P0(7, 7) = rp * rp;
    P0(8, 8) = yw * yw;
    const double m0 = radians(c.mount_sigma0_deg);
    P0(kImt, kImt) = m0 * m0;
    P0(kImt + 1, kImt + 1) = m0 * m0;
    return P0;
  }

  void set_gnss_bias_sigma(double sigma_h, double sigma_v) { sig_gb = vec3(sigma_h, sigma_h, sigma_v); }

  // Adopt a mount estimate; the misalignment states restart at zero with the given uncertainty.
  void set_mount(const Mat3& Cdb, double sigma_rad) {
    C_db = Cdb;
    has_C_db = true;
    for (std::size_t i = kImt; i < kImt + 2; ++i)
      for (std::size_t j = 0; j < kNx; ++j) {
        P(i, j) = 0.0;
        P(j, i) = 0.0;
      }
    P(kImt, kImt) = sigma_rad * sigma_rad;
    P(kImt + 1, kImt + 1) = sigma_rad * sigma_rad;
  }
  void clear_mount() { has_C_db = false; }

  // ------------------------------------------------------------------------------------- propagation
  void propagate_cov(const Mat15& Phi, const Mat15& Qd, double T) {
    double d[5] = {1.0, 1.0, 1.0, 1.0, 1.0};
    double q[5] = {0.0, 0.0, 0.0, 0.0, 0.0};
    const double phi = std::exp(-T / cfg.gnss_bias_tau_s);
    for (int i = 0; i < 3; ++i) {
      d[i] = phi;
      q[i] = (sig_gb[i] * sig_gb[i]) * (1.0 - phi * phi);
    }
    gb = gb * phi;
    const double rw = radians(cfg.mount_rw_deg_per_rt_s);
    q[3] = rw * rw * T;
    q[4] = rw * rw * T;
    const Mat15 P15 = P.block<kNnav, kNnav>(0, 0);
    const Mat15 P15n = mul_bt(Phi * P15, Phi) + Qd;
    const Mat<kNnav, 5> Pc = P.block<kNnav, 5>(0, kNnav);
    Mat<kNnav, 5> Pcn = Phi * Pc;
    for (std::size_t i = 0; i < kNnav; ++i)
      for (std::size_t j = 0; j < 5; ++j) Pcn(i, j) = Pcn(i, j) * d[j];
    Mat<5, 5> Pe = P.block<5, 5>(kNnav, kNnav);
    for (std::size_t i = 0; i < 5; ++i)
      for (std::size_t j = 0; j < 5; ++j) Pe(i, j) = d[i] * Pe(i, j) * d[j] + (i == j ? q[i] : 0.0);
    P.set_block(0, 0, P15n);
    P.set_block(0, kNnav, Pcn);
    P.set_block(kNnav, 0, Pcn.T());
    P.set_block(kNnav, kNnav, Pe);
    symmetrize(P);
  }

  // error_jacobian_F
  static Mat15 error_jacobian_F(const Mat3& Cn, const Vec3& f_hat, const Vec3& w_hat) {
    Mat15 F{};
    F.set_block(0, 3, Mat3::identity());
    F.set_block(3, 6, -(Cn * skew3(f_hat)));
    F.set_block(3, 9, -Cn);
    F.set_block(6, 6, -skew3(w_hat));
    F.set_block(6, 12, -Mat3::identity());
    return F;
  }

  // Taylor Phi and the diagonal-G Qc G^T discretization shared by predict and predict_block.
  void discretize(const Mat15& F, double T, Mat15& Phi, Mat15& Qd) const {
    const Mat15 Fdt = F * T;
    Phi = Mat15::identity() + Fdt + 0.5 * (Fdt * Fdt);
    Mat15 PhiG = Phi;
    for (std::size_t i = 0; i < kNnav; ++i)
      for (std::size_t j = 0; j < kNnav; ++j) PhiG(i, j) = Phi(i, j) * gqg_diag[j];
    Mat15 A = mul_bt(PhiG, Phi);
    for (std::size_t i = 0; i < kNnav; ++i) A(i, i) = A(i, i) + gqg_diag[i];
    Qd = 0.5 * A * T;
  }

  Vec3 scale_q(const Vec3& w_hat, double T) const {  // (s_g w)^2 tau_c T
    Vec3 r;
    for (int i = 0; i < 3; ++i) {
      const double s = cfg.gyro_scale_q * w_hat[i];
      r[i] = s * s * cfg.scale_corr_s * T;
    }
    return r;
  }
  Vec3 accel_scale_q(const Vec3& a_n, double T) const {
    Vec3 r;
    for (int i = 0; i < 3; ++i) {
      const double s = cfg.accel_scale_q * a_n[i];
      r[i] = s * s * cfg.scale_corr_s * T;
    }
    return r;
  }

  // Eskf.predict (one IMU interval, Taylor).
  Status predict(const Vec3& f0, const Vec3& w0, const Vec3& f1, const Vec3& w1, double dt) {
    if (!(dt > 0.0) || !all_finite3(f0) || !all_finite3(w0) || !all_finite3(f1) || !all_finite3(w1))
      return Status::BadInput;
    const Vec3 f_hat = 0.5 * (f0 + f1) - x.ba;
    const Vec3 w_hat = 0.5 * (w0 + w1) - x.bg;
    Mat15 F = error_jacobian_F(C, f_hat, w_hat);
#ifdef ABRAXAS_PARITY_PERTURB
    F(3, 6) += 1e-6;  // PAR-04: deliberate Jacobian bug, the parity test must fail
#endif
    Mat15 Phi, Qd;
    discretize(F, dt, Phi, Qd);
    const Vec3 sq = scale_q(w_hat, dt);
    for (int i = 0; i < 3; ++i) Qd(6 + i, 6 + i) += sq[i];
    propagate_cov(Phi, Qd, dt);
    NominalState xn;
    Mat3 C1;
    const Status st = ins_step(x, f0, w0, f1, w1, dt, g, C, xn, C1);
    if (st != Status::Ok) return st;
    x = xn;
    C = C1;
    ++n_predict;
    return Status::Ok;
  }

  // Eskf.predict_block: samples f[0..n] (n_samples = n + 1), one covariance step of length n dt with the
  // block-averaged Jacobian. Cs must hold n_samples DCMs (caller-owned scratch; no allocation).
  Status predict_block(const Vec3* f, const Vec3* w, std::size_t n_samples, double dt, Mat3* Cs) {
    if (n_samples < 2) return Status::Ok;
    if (!(dt > 0.0)) return Status::BadInput;
    const std::size_t n = n_samples - 1;
    const double T = static_cast<double>(n) * dt;
    const NominalState x0 = x;
    NominalState xn;
    const Status st = propagate_block(x0, f, w, n_samples, dt, g, xn, Cs);
    if (st != Status::Ok) return st;
    x = xn;
    C = Cs[n];
    Vec3 w_sum{}, cf_sum{};
    Mat3 cm_sum{}, fvt_sum{};
    for (std::size_t k = 0; k < n; ++k) {
      const Mat3 Cm = 0.5 * (Cs[k] + Cs[k + 1]);
      const Vec3 fm = 0.5 * (f[k] + f[k + 1]) - x0.ba;
      w_sum = w_sum + 0.5 * (w[k] + w[k + 1]);
      const Vec3 Cf = Cm * fm;
      // -[Cf x] Cm, column j = -(Cf x Cm[:, j]); accumulated in sample order as np.cross(...).sum(axis=0)
      for (std::size_t j = 0; j < 3; ++j) {
        const Vec3 c = cross3(Cf, vec3(Cm(0, j), Cm(1, j), Cm(2, j)));
        for (std::size_t i = 0; i < 3; ++i) fvt_sum(i, j) = fvt_sum(i, j) + (-c[i]);
      }
      cm_sum = cm_sum + Cm;
      cf_sum = cf_sum + Cf;
    }
    const double nd = static_cast<double>(n);
    Vec3 w_mean;
    Vec3 cf_mean;
    Mat3 fvt, cm_mean;
    for (std::size_t i = 0; i < 3; ++i) {
      w_mean[i] = w_sum[i] / nd;
      cf_mean[i] = cf_sum[i] / nd;
      for (std::size_t j = 0; j < 3; ++j) {
        fvt(i, j) = fvt_sum(i, j) / nd;
        cm_mean(i, j) = cm_sum(i, j) / nd;
      }
    }
    const Vec3 wh = w_mean - x0.bg;
    Mat15 F{};
    F.set_block(0, 3, Mat3::identity());
    F.set_block(3, 6, fvt);
    F.set_block(3, 9, -cm_mean);
    F.set_block(6, 6, -skew3(wh));
    F.set_block(6, 12, -Mat3::identity());
#ifdef ABRAXAS_PARITY_PERTURB
    F(3, 6) += 1e-6;  // PAR-04: deliberate Jacobian bug, the parity test must fail
#endif
    Mat15 Phi, Qd;
    discretize(F, T, Phi, Qd);
    const Vec3 sq = scale_q(wh, T);
    const Vec3 aq = accel_scale_q(cf_mean + g, T);
    for (int i = 0; i < 3; ++i) {
      Qd(6 + i, 6 + i) += sq[i];
      Qd(3 + i, 3 + i) += aq[i];
    }
    propagate_cov(Phi, Qd, T);
    n_predict += static_cast<long>(n);
    return Status::Ok;
  }

  // ------------------------------------------------------------------------------------- update
  // Eskf.update: Joseph form, chi-square gate (prob = cfg.gate_prob), optional consider-bias gain.
  template <std::size_t M>
  UpdateResult update(Meas name, const Mat<M, 1>& nu, const Mat<M, kNx>& H, const Mat<M, M>& R,
                      UpdateMode mode = UpdateMode::Normal, bool force = false) {
    static_assert(M >= 1 && M <= 3, "measurement dimension must be 1..3");
    UpdateResult res;
    res.name = name;
    res.t = x.t;
    res.m = static_cast<int>(M);
    for (std::size_t i = 0; i < M; ++i)
      if (!std::isfinite(nu[i])) {
        res.status = Status::BadInput;
        return res;
      }
    const Mat<kNx, M> PHt = mul_bt(P, H);
    Mat<M, M> S = H * PHt + R;
    symmetrize(S);
    Mat<M, M> L;
    if (cholesky(S, L) != Status::Ok) {
      res.status = Status::NotSPD;
      return res;
    }
    const Mat<M, 1> y = solve_lower(L, nu);
    double nis = 0.0;
    for (std::size_t i = 0; i < M; ++i) nis += y[i] * y[i];
    const double thr = chi2_threshold(cfg.gate_prob, static_cast<int>(M));
    res.nis = nis;
    res.threshold = thr;
    const int ni = static_cast<int>(name);
    if (nis > thr && !force) {
      consecutive_rejects[ni] += 1;
      res.accepted = false;
      res.status = Status::Rejected;
      log(res);
      return res;
    }
    consecutive_rejects[ni] = 0;
    const Mat<kNx, M> K = solve_upper_t(L, solve_lower(L, PHt.T())).T();  // P H^T S^-1
    Mat<kNx, M> Kc = K;
    if (mode == UpdateMode::ConsiderBiases || freeze_biases)
      for (std::size_t i = 9; i < 15; ++i)
        for (std::size_t j = 0; j < M; ++j) Kc(i, j) = 0.0;
    const Mat<kNx, 1> dx = Kc * nu;
    const MatN IKH = MatN::identity() - Kc * H;
    P = mul_bt(IKH * P, IKH) + mul_bt(Kc * R, Kc);
    symmetrize(P);
    inject(dx);
    res.accepted = true;
    res.status = Status::Ok;
    log(res);
    return res;
  }

  void inject(const Mat<kNx, 1>& dx) {
    x.p = x.p + vec3(dx[0], dx[1], dx[2]);
    x.v = x.v + vec3(dx[3], dx[4], dx[5]);
    const Vec3 dth = vec3(dx[6], dx[7], dx[8]);
    x.q = qnormalize(qmul(x.q, qexp(dth)));
    x.ba = x.ba + vec3(dx[9], dx[10], dx[11]);
    x.bg = x.bg + vec3(dx[12], dx[13], dx[14]);
    gb = gb + vec3(dx[kIgb], dx[kIgb + 1], dx[kIgb + 2]);
    if (has_C_db) {  // C_db_true = (I + [ε×]) C_db_hat: fold the estimate into the filter-owned mount
      const Vec3 eps = vec3(0.0, dx[kImt], dx[kImt + 1]);
      C_db = q2dcm(qexp(eps)) * C_db;
    }
    C = q2dcm(x.q);
    if (std::sqrt(dot3(dth, dth)) > 0.0) {
      const Mat3 Gm = Mat3::identity() - 0.5 * skew3(dth);
      Mat<3, kNx> rows = P.block<3, kNx>(6, 0);
      P.set_block(6, 0, Gm * rows);
      Mat<kNx, 3> cols = P.block<kNx, 3>(0, 6);
      P.set_block(0, 6, mul_bt(cols, Gm));
      symmetrize(P);
    }
  }

  // ------------------------------------------------------------------------------------- GNSS
  // z = p + b_gnss + white; sigma_* are the white-noise parts.
  UpdateResult gnss_position(const Vec3& p_meas, double sigma_h, double sigma_v, double r_scale = 1.0,
                             bool force = false) {
    Mat<3, kNx> H{};
    Vec3 pred = x.p;
    for (std::size_t i = 0; i < 3; ++i) {
      H(i, i) = 1.0;
      H(i, kIgb + i) = 1.0;
    }
    pred = pred + gb;
    Mat3 R = diag3(sigma_h * sigma_h, sigma_h * sigma_h, sigma_v * sigma_v) * r_scale;
    return update<3>(Meas::GnssPos, p_meas - pred, H, R, UpdateMode::Normal, force);
  }

  UpdateResult gnss_velocity_h(double ve, double vn, double sigma, double r_scale = 1.0) {
    Mat<2, kNx> H{};
    H(0, 3) = 1.0;
    H(1, 4) = 1.0;
    Mat<2, 1> nu;
    nu[0] = ve - x.v[0];
    nu[1] = vn - x.v[1];
    Mat<2, 2> R = Mat<2, 2>::identity() * (sigma * sigma) * r_scale;
    return update<2>(Meas::GnssVel, nu, H, R);
  }

  // Hard re-initialisation of position (and optionally velocity) with honest covariance.
  void reset_position(const Vec3& p, double sigma_h, double sigma_v, const Vec3* v, double sigma_v_vel) {
    x.p = p;
    for (std::size_t i = 0; i < 3; ++i)
      for (std::size_t j = 0; j < kNx; ++j) {
        P(i, j) = 0.0;
        P(j, i) = 0.0;
      }
    P(0, 0) = sigma_h * sigma_h;
    P(1, 1) = sigma_h * sigma_h;
    P(2, 2) = sigma_v * sigma_v;
    // the new fix's own GNSS error is unknown: e_p = -(b + w)
    double sb2[3];
    for (int i = 0; i < 3; ++i) sb2[i] = sig_gb[i] * sig_gb[i];
    gb = Vec3{};
    for (std::size_t i = kIgb; i < kIgb + 3; ++i)
      for (std::size_t j = 0; j < kNx; ++j) {
        P(i, j) = 0.0;
        P(j, i) = 0.0;
      }
    for (std::size_t i = 0; i < 3; ++i) {
      P(kIgb + i, kIgb + i) = sb2[i];
      P(i, kIgb + i) = -sb2[i];
      P(kIgb + i, i) = -sb2[i];
      P(i, i) += sb2[i];
    }
    if (v != nullptr) {
      x.v = *v;
      for (std::size_t i = 3; i < 6; ++i)
        for (std::size_t j = 0; j < kNx; ++j) {
          P(i, j) = 0.0;
          P(j, i) = 0.0;
        }
      for (std::size_t i = 3; i < 6; ++i) P(i, i) = sigma_v_vel * sigma_v_vel;
    }
  }

 private:
  void log(const UpdateResult& r) {
    nis_ring[nis_count % kNisRing] = r;
    ++nis_count;
  }
};

}  // namespace abraxas
