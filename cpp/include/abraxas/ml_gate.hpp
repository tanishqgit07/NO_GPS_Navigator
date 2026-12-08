// Uncertainty and chi-square gate for the ML forward-speed pseudo-measurement and the navigator hook that applies it
// (port of abraxas/ml/gate.py MlGate / MlAider, MATH.md §10).
//
// During GNSS denial (DR), at most ml.rate_hz times per second, the calibrated quantiles become z = q50, h = v_b,x
// with sigma = (q90' - q10') / (2 z90) * r_inflation. The update reuses the body-velocity Jacobian of the NHC.
#pragma once

#include <cmath>
#include <cstddef>
#include <memory>

#include "abraxas/chi2_table.hpp"
#include "abraxas/config.hpp"
#include "abraxas/constraints.hpp"
#include "abraxas/ml_constants.hpp"
#include "abraxas/ml_features.hpp"
#include "abraxas/ml_model.hpp"
#include "abraxas/navigator.hpp"

namespace abraxas {

enum class MlDecision : int { Accept = 0, Downweight = 1, Reject = 2 };
enum class MlReason : int { Ok = 0, Version = 1, Nan = 2, Spread = 3, Nis = 4, Mount = 5 };

inline const char* ml_decision_name(MlDecision d) {
  switch (d) {
    case MlDecision::Accept: return "accept";
    case MlDecision::Downweight: return "downweight";
    default: return "reject";
  }
}
inline const char* ml_reason_name(MlReason r) {
  switch (r) {
    case MlReason::Ok: return "ok";
    case MlReason::Version: return "version";
    case MlReason::Nan: return "nan";
    case MlReason::Spread: return "spread";
    case MlReason::Nis: return "nis";
    default: return "mount";
  }
}

// Gaussian-equivalent 1-sigma of the calibrated 10-90 % interval.
inline double interval_sigma(const double* q, double r_inflation) { return (q[2] - q[0]) / (2.0 * mlc::z90) * r_inflation; }

// Accept, down-weight or reject one prediction (GT-01..04).
struct MlGate {
  MlConfig cfg;
  double t95 = chi2_threshold(0.95, 1), t99 = chi2_threshold(0.99, 1);

  void decide(const double* q, double nis, bool mount_ok, MlDecision& d, MlReason& r) const {
    if (!(std::isfinite(q[0]) && std::isfinite(q[1]) && std::isfinite(q[2])) || !std::isfinite(nis)) {
      d = MlDecision::Reject, r = MlReason::Nan;
      return;
    }
    const double spread = q[2] - q[0];
    if (spread > cfg.spread_reject_mps) {
      d = MlDecision::Reject, r = MlReason::Spread;
    } else if (nis > t99) {
      d = MlDecision::Reject, r = MlReason::Nis;
    } else if (spread > cfg.spread_downweight_mps) {
      d = MlDecision::Downweight, r = MlReason::Spread;
    } else if (nis > t95) {
      d = MlDecision::Downweight, r = MlReason::Nis;
    } else if (!mount_ok) {
      d = MlDecision::Downweight, r = MlReason::Mount;
    } else {
      d = MlDecision::Accept, r = MlReason::Ok;
    }
  }
};

// One logged prediction (MlLog row): t, q10, q50, q90, sigma, nis, decision, reason.
struct MlRow {
  double t = NAN;
  double q[3] = {NAN, NAN, NAN};
  double sigma = NAN, nis = NAN;
  MlDecision decision = MlDecision::Reject;
  MlReason reason = MlReason::Ok;
};

// Navigator hook: ML speed updates in DR mode, rate-limited, gated and logged (MlAider). The navigator must keep a
// feature extractor (NavOptions::features).
class MlAider {
 public:
  using RowFn = void (*)(void* ctx, const MlRow& row);

  MlConfig cfg;
  MlGate gate;
  double t_aid_s = cfg::fusion_t_aid_s;
  std::shared_ptr<const SpeedModel> model;
  bool enabled = false;
  long n_pred = 0, n_accept = 0, n_downweight = 0, n_reject = 0;
  bool has_last = false;
  MlRow last{};
  RowFn on_row = nullptr;
  void* row_ctx = nullptr;

  MlAider() = default;
  MlAider(const MlConfig& c, std::shared_ptr<const SpeedModel> m, double t_aid) { reset(c, std::move(m), t_aid); }

  void reset(const MlConfig& c, std::shared_ptr<const SpeedModel> m, double t_aid) {
    cfg = c;
    gate = MlGate{};
    gate.cfg = c;
    t_aid_s = t_aid;
    model = std::move(m);
    enabled = cfg.enabled && model != nullptr;
    last_t_ = -INFINITY;
    n_pred = n_accept = n_downweight = n_reject = 0;
    has_last = false;
    last = MlRow{};
  }

  void step(Navigator& nav) {
    if (!enabled || !nav.has_eskf || !nav.opts.features || !nav.features.ready()) return;
    if (nav.t - nav.last_gnss_accept_t <= t_aid_s) return;  // aided: GNSS observes speed directly
    if (nav.t - last_t_ < 1.0 / cfg.rate_hz - 1e-6) return;
    last_t_ = nav.t;
    MlRow row;
    row.t = nav.t;
    const MlContext ctx = nav.ml_context();
    double x[kNFeatures];
    nav.features.compute(ctx, x);
    model->interval(x, row.q);
    Mat3 C_db;
    bool ok = false;
    if (!nav.mount_snapshot_ml(C_db, ok)) {
      row.decision = MlDecision::Reject;
      row.reason = MlReason::Mount;
      log(row);
      return;
    }
    Eskf& e = nav.eskf;
    Mat<3, kNx> Hb;
    const Vec3 v_b = body_velocity_jacobian(e, C_db, Hb);
    Mat<1, kNx> H;
    for (std::size_t j = 0; j < kNx; ++j) H(0, j) = Hb(0, j);
    row.sigma = interval_sigma(row.q, cfg.r_inflation);
    const double sg = pymax(row.sigma, 1e-3);
    Mat<1, 1> R;
    R(0, 0) = sg * sg;
    Mat<1, 1> nu;
    nu[0] = row.q[1] - v_b[0];
    const Mat<1, kNx> HP = H * e.P;
    double hph = 0.0;
    for (std::size_t j = 0; j < kNx; ++j) hph += HP(0, j) * H(0, j);
    const double S = hph + R(0, 0);
    row.nis = nu[0] * nu[0] / S;
    gate.decide(row.q, row.nis, ok, row.decision, row.reason);
    if (row.decision != MlDecision::Reject) {
      if (row.decision == MlDecision::Downweight) R(0, 0) = R(0, 0) * cfg.k_downweight;
      nav.log_update(e.update<1>(Meas::MlSpeed, nu, H, R, UpdateMode::Normal, true));
    }
    log(row);
  }

 private:
  double last_t_ = -INFINITY;

  void log(const MlRow& row) {
    ++n_pred;
    if (row.decision == MlDecision::Accept) {
      ++n_accept;
    } else if (row.decision == MlDecision::Downweight) {
      ++n_downweight;
    } else {
      ++n_reject;
    }
    last = row;
    has_last = true;
    if (on_row) on_row(row_ctx, row);
  }
};

}  // namespace abraxas
