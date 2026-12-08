// Engine facade for the JNI bridge (PLAYBOOK 6.4): owns the Navigator (INS + 20-state ESKF + constraints + online
// mount + mode logic), the ML speed aider, the local tangent plane and the output record, and mirrors
// abraxas/fusion.py FusionEngine for FusionFlags.rung(0..3). Rung 3 = rung 2 + the ML speed pseudo-measurement; it
// runs only with a valid speed model (set_model), otherwise rung 3 behaves exactly like rung 2 ("ML: off").
// Flat double arrays with the layouts below are the whole ABI; JniBridge.kt mirrors them and a JVM unit test parses
// this header to check that the Kotlin constants are equal (AND-03).
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <new>
#include <utility>

#include "abraxas/geodesy.hpp"
#include "abraxas/ml_gate.hpp"
#include "abraxas/ml_model.hpp"
#include "abraxas/navigator.hpp"
#include "abraxas/types.hpp"

namespace abraxas {

namespace layout {
// ---- params (nativeCreate) ----
inline constexpr int PARAMS_VERSION = 1;
inline constexpr int P_VERSION = 0;          // must equal PARAMS_VERSION
inline constexpr int P_FS_HZ = 1;            // IMU rate the engine assumes (samples must be on this uniform grid)
inline constexpr int P_RUNG = 2;             // FusionFlags rung: 0, 1, 2 or 3 (3 = 2 + ML speed, if a model is set)
inline constexpr int P_MOUNT_SOURCE = 3;     // 0 online estimate, 1 nominal cradle mount, 2 given C_db
inline constexpr int P_CDB0 = 4;             // 9 entries, row-major C_d^b for mount source 2
inline constexpr int P_MOUNT_SIGMA_DEG = 13; // 1-sigma of a given C_db [deg]
inline constexpr int P_ANCHOR_MODE = 14;     // 0 first GNSS fix anchors ENU, 1 use P_LAT0/P_LON0/P_H0
inline constexpr int P_LAT0 = 15;
inline constexpr int P_LON0 = 16;
inline constexpr int P_H0 = 17;
inline constexpr int P_TICK_SAMPLES = 18;    // 0 = fs / output_rate_hz
inline constexpr int P_ML_OFF = 19;         // 0: rung 3 uses the speed model when one is set; 1: ML off
inline constexpr int N_PARAMS = 20;
// ---- state (nativeGetState) ----
inline constexpr int S_T = 0;          // s since the first event
inline constexpr int S_LAT = 1;        // deg (NaN without an anchor)
inline constexpr int S_LON = 2;
inline constexpr int S_H = 3;          // m
inline constexpr int S_PE = 4;         // ENU position, 3 entries
inline constexpr int S_VE = 7;         // ENU velocity, 3 entries (NaN in INIT)
inline constexpr int S_HEADING = 10;   // deg from North, clockwise
inline constexpr int S_PPOS = 11;      // 3x3 position covariance, row-major, 9 entries
inline constexpr int S_MODE = 20;      // -1 no output yet, 0 INIT, 1 GNSS-AIDED, 2 GNSS-DENIED (DR), 3 RECOVERING
inline constexpr int S_BA = 21;        // accel bias, 3 entries
inline constexpr int S_BG = 24;        // gyro bias, 3 entries
inline constexpr int S_SIGMA_H = 27;   // sqrt(largest eigenvalue of the horizontal position covariance) [m]
inline constexpr int S_RECORDS = 28;   // number of 10 Hz outputs so far (reserved slot 1)
inline constexpr int S_MOUNT_OK = 29;  // 1 if a usable mount is available (reserved slot 2)
inline constexpr int N_STATE = 30;
// ---- diagnostics (nativeGetDiag) ----
inline constexpr int D_IMU = 0;
inline constexpr int D_FIXES = 1;
inline constexpr int D_GNSS_ACCEPT = 2;
inline constexpr int D_GNSS_REJECT = 3;
inline constexpr int D_RESETS = 4;
inline constexpr int D_LATE_APPLIED = 5;
inline constexpr int D_LATE_DROPPED = 6;
inline constexpr int D_BAD_INPUT = 7;
inline constexpr int D_ALIGN_T = 8;
inline constexpr int D_NHC = 9;
inline constexpr int D_STATIONARY = 10;
inline constexpr int D_OVERFLOW = 11;
inline constexpr int N_DIAG = 12;
// ---- ML speed aider (nativeGetMl) ----
inline constexpr int M_STATUS = 0;          // ML_* below
inline constexpr int M_MODEL = 1;           // MODEL_* below: result of the last model hand-over
inline constexpr int M_N_PRED = 2;          // predictions made (at most ml.rate_hz in DR)
inline constexpr int M_N_ACCEPT = 3;
inline constexpr int M_N_DOWNWEIGHT = 4;
inline constexpr int M_N_REJECT = 5;
inline constexpr int M_LAST_T = 6;          // s, engine clock (NaN before the first prediction)
inline constexpr int M_LAST_Q = 7;          // calibrated q10, q50, q90 [m/s], 3 entries
inline constexpr int M_LAST_SIGMA = 10;     // pseudo-measurement 1-sigma before down-weighting [m/s]
inline constexpr int M_LAST_NIS = 11;
inline constexpr int M_LAST_DECISION = 12;  // -1 none, 0 accept, 1 down-weight, 2 reject
inline constexpr int M_LAST_REASON = 13;    // 0 ok, 1 version, 2 nan, 3 spread, 4 nis, 5 mount
inline constexpr int M_FEATURES_READY = 14; // 1 once the 2 s feature window is full
inline constexpr int M_MODEL_NODES = 15;    // tree nodes of the loaded model (0 without one)
inline constexpr int N_ML = 16;
// ML status (M_STATUS)
inline constexpr int ML_OFF_RUNG = 0;       // rung < 3
inline constexpr int ML_OFF_NO_MODEL = 1;   // rung 3 without a valid model: runs as rung 2
inline constexpr int ML_OFF_FLAG = 2;       // P_ML_OFF = 1
inline constexpr int ML_OFF_RATE = 3;       // the model is trained at 100 Hz; other IMU rates keep ML off
inline constexpr int ML_ON = 4;
// model hand-over result (M_MODEL, nativeLoadModel / nativeSetModel); equals abraxas::MlModelStatus
inline constexpr int MODEL_NONE = 0;
inline constexpr int MODEL_OK = 1;
inline constexpr int MODEL_BAD_FORMAT = 2;
inline constexpr int MODEL_CHECKSUM = 3;
inline constexpr int MODEL_FEATURE_VERSION = 4;
inline constexpr int MODEL_FEATURE_NAMES = 5;
// ---- GNSS flags (nativePushGnss) ----
inline constexpr int G_HAS_SPEED = 1;
inline constexpr int G_HAS_BEARING = 2;
inline constexpr int G_HAS_VACC = 4;
// ---- return codes of the JNI entry points: Status values (0 Ok, 1 Rejected, 2 NotSPD, 3 BadInput, 4 NotReady,
// 5 Overflow) or R_INVALID_HANDLE
inline constexpr int R_INVALID_HANDLE = -1;
inline constexpr int R_INTERNAL_ERROR = -2;
}  // namespace layout

struct EngineOutput {
  bool valid = false;
  double t = NAN, lat = NAN, lon = NAN, h = NAN;
  Vec3 p{}, v{};
  double heading_deg = NAN;
  Mat3 P_pos{};
  int mode = -1;
  Vec3 ba{}, bg{};
  bool mount_ok = false;
  int ml_status = layout::ML_OFF_RUNG;  // ML speed aider state and decision counts at this record
  long ml_n_pred = 0, ml_n_accept = 0, ml_n_downweight = 0, ml_n_reject = 0;
};

class Engine {
 public:
  using HookFn = void (*)(void* ctx, const Engine& eng);

  Navigator nav;
  EngineOutput out{};
  long n_records = 0, n_imu = 0, n_fixes = 0, n_accept = 0, n_reject = 0, n_bad = 0;
  bool has_ltp = false;
  LocalTangentPlane ltp{};
  HookFn record_hook = nullptr;
  Navigator::UpdateFn update_hook = nullptr;
  void* hook_ctx = nullptr;
  bool last_record_had_output = false;  // for record_hook: whether this 10 Hz record produced an output
  MlAider ml;
  MlAider::RowFn ml_hook = nullptr;  // every ML prediction (shares hook_ctx)

  Engine() : nav(NavConfig{}, NavOptions{}) {}

  // Hand over the speed model (shared, immutable). ``status`` is what loading it gave; a null model or a status
  // other than Ok keeps ML off. May be called before or after configure().
  void set_model(std::shared_ptr<const SpeedModel> m, MlModelStatus status) {
    model_status_ = m ? status : (status == MlModelStatus::Ok ? MlModelStatus::None : status);
    model_ = model_status_ == MlModelStatus::Ok ? std::move(m) : nullptr;
    refresh_ml();
  }
  // Parse an ABXM asset and hand it over; returns the load status.
  MlModelStatus load_model(const std::uint8_t* data, std::size_t n) {
    auto m = std::make_shared<SpeedModel>();
    const MlModelStatus st = SpeedModel::parse(data, n, *m);
    set_model(st == MlModelStatus::Ok ? std::shared_ptr<const SpeedModel>(std::move(m)) : nullptr, st);
    return st;
  }
  MlModelStatus model_status() const { return model_status_; }
  int ml_status() const { return ml_status_; }

  // Validate and apply a params array (layout above). Returns BadInput on any inconsistency.
  Status configure(const double* params, std::size_t n) {
    using namespace layout;
    if (params == nullptr || n != static_cast<std::size_t>(N_PARAMS)) return Status::BadInput;
    for (std::size_t i = 0; i < n; ++i)
      if (!std::isfinite(params[i])) return Status::BadInput;
    if (params[P_VERSION] != PARAMS_VERSION) return Status::BadInput;
    const double fs = params[P_FS_HZ];
    if (!(fs >= 10.0 && fs <= 1000.0)) return Status::BadInput;
    const int rung = static_cast<int>(params[P_RUNG]);
    if (rung != params[P_RUNG]) return Status::BadInput;
    NavOptions o;
    if (!nav_options_for_rung(rung, o)) return Status::BadInput;
    const int ms = static_cast<int>(params[P_MOUNT_SOURCE]);
    if (ms < 0 || ms > 2 || ms != params[P_MOUNT_SOURCE]) return Status::BadInput;
    if (rung >= 2) o.mount = static_cast<MountSource>(ms);
    const double ml_off = params[P_ML_OFF];
    if (ml_off != 0.0 && ml_off != 1.0) return Status::BadInput;
    if (ms == 2) {
      for (std::size_t k = 0; k < 9; ++k) o.C_db_given.a[k] = params[P_CDB0 + k];
      const double sig = params[P_MOUNT_SIGMA_DEG];
      if (!(sig > 0.0)) return Status::BadInput;
      o.given_sigma_rad = radians(sig);
      Mat3 R;
      if (nearest_rotation(o.C_db_given, R) != Status::Ok) return Status::BadInput;
      for (std::size_t k = 0; k < 9; ++k)
        if (std::fabs(R.a[k] - o.C_db_given.a[k]) > 1e-6) return Status::BadInput;  // must be a rotation
    }
    const int am = static_cast<int>(params[P_ANCHOR_MODE]);
    if (am != 0 && am != 1) return Status::BadInput;
    const double tick = params[P_TICK_SAMPLES];
    if (!(tick >= 0.0 && tick <= static_cast<double>(Navigator::kMaxTick)) || tick != std::floor(tick))
      return Status::BadInput;
    NavConfig c;
    c.imu_rate_hz = fs;
    rung_ = rung;
    ml_off_ = ml_off == 1.0;
    rate_ok_ = fs == mlc::fs_nominal;
    o.features = rung == 3 && !ml_off_ && rate_ok_;  // fed even before a model arrives, so set_model can switch on
    nav.~Navigator();
    new (&nav) Navigator(c, o);
    nav.start_stream(static_cast<int>(tick));
    nav.on_record = &Engine::on_record_cb;
    nav.on_update = &Engine::on_update_cb;
    nav.cb_ctx = this;
    nav.on_tick = &Engine::on_tick_cb;
    nav.tick_ctx = this;
    ml.reset(c.ml, nullptr, c.fusion.t_aid_s);
    refresh_ml();
    has_ltp = false;
    if (am == 1) {
      ltp = LocalTangentPlane(params[P_LAT0], params[P_LON0], params[P_H0]);
      has_ltp = true;
    }
    out = EngineOutput{};
    n_records = n_imu = n_fixes = n_accept = n_reject = n_bad = 0;
    has_t0_ = false;
    return Status::Ok;
  }

  // ------------------------------------------------------------------------------------- inputs
  // IMU sample (device frame, m/s^2 and rad/s) at t seconds on the engine clock.
  Status push_imu_s(double t, const Vec3& f, const Vec3& w) {
    const Status st = nav.feed_imu(t, f, w);
    if (st == Status::Ok) {
      ++n_imu;
    } else {
      ++n_bad;
    }
    return st;
  }
  // GNSS fix already in the engine's ENU frame.
  Status push_gnss_enu(const GnssFix& fix) {
    if (!(std::isfinite(fix.acc_h) || std::isnan(fix.acc_h))) return bad();
    const Status st = nav.feed_gnss(fix);
    if (st == Status::Ok) {
      ++n_fixes;
    } else if (st == Status::BadInput) {
      ++n_bad;
    }
    return st;
  }
  // Android clock (elapsedRealtimeNanos for both sensors and Location): converted to seconds relative to the first
  // event inside the engine so doubles keep sub-microsecond precision.
  Status push_imu_ns(std::int64_t t_ns, const Vec3& f, const Vec3& w) {
    return push_imu_s(to_seconds(t_ns), f, w);
  }
  Status push_gnss_llh_ns(std::int64_t t_ns, double lat, double lon, double alt, double acc_h, double acc_v,
                          double speed, double bearing_deg, int flags) {
    using namespace layout;
    if (!std::isfinite(lat) || !std::isfinite(lon) || !std::isfinite(alt) || lat < -90.0 || lat > 90.0 ||
        lon < -180.0 || lon > 180.0)
      return bad();
    if (!has_ltp) {  // live: anchor the local frame at the first fix
      ltp = LocalTangentPlane(lat, lon, alt);
      has_ltp = true;
    }
    GnssFix fx;
    fx.t = to_seconds(t_ns);
    fx.p = ltp.to_enu(lat, lon, alt);
    fx.acc_h = acc_h > 0.0 ? acc_h : NAN;
    fx.acc_v = (flags & G_HAS_VACC) && acc_v > 0.0 ? acc_v : NAN;
    fx.speed = (flags & G_HAS_SPEED) ? speed : NAN;
    fx.course_deg = (flags & G_HAS_BEARING) && (flags & G_HAS_SPEED) ? bearing_deg : NAN;
    return push_gnss_enu(fx);
  }
  void finish() { nav.finish(); }

  // ------------------------------------------------------------------------------------- outputs
  Status get_state(double* s, std::size_t n) const {
    using namespace layout;
    if (s == nullptr || n != static_cast<std::size_t>(N_STATE)) return Status::BadInput;
    for (std::size_t i = 0; i < n; ++i) s[i] = NAN;
    s[S_RECORDS] = static_cast<double>(n_records);
    s[S_MODE] = -1.0;
    s[S_MOUNT_OK] = 0.0;
    if (!out.valid) return Status::NotReady;
    s[S_T] = out.t;
    s[S_LAT] = out.lat;
    s[S_LON] = out.lon;
    s[S_H] = out.h;
    for (int i = 0; i < 3; ++i) {
      s[S_PE + i] = out.p[i];
      s[S_VE + i] = out.v[i];
      s[S_BA + i] = out.ba[i];
      s[S_BG + i] = out.bg[i];
    }
    s[S_HEADING] = out.heading_deg;
    for (int k = 0; k < 9; ++k) s[S_PPOS + k] = out.P_pos.a[k];
    s[S_MODE] = static_cast<double>(out.mode);
    s[S_SIGMA_H] = std::sqrt(pymax(0.0, max_eig_sym2(out.P_pos(0, 0), out.P_pos(0, 1), out.P_pos(1, 1))));
    s[S_MOUNT_OK] = out.mount_ok ? 1.0 : 0.0;
    return Status::Ok;
  }

  Status get_ml(double* m, std::size_t n) const {
    using namespace layout;
    if (m == nullptr || n != static_cast<std::size_t>(N_ML)) return Status::BadInput;
    for (std::size_t i = 0; i < n; ++i) m[i] = NAN;
    m[M_STATUS] = static_cast<double>(ml_status_);
    m[M_MODEL] = static_cast<double>(static_cast<int>(model_status_));
    m[M_N_PRED] = static_cast<double>(ml.n_pred);
    m[M_N_ACCEPT] = static_cast<double>(ml.n_accept);
    m[M_N_DOWNWEIGHT] = static_cast<double>(ml.n_downweight);
    m[M_N_REJECT] = static_cast<double>(ml.n_reject);
    m[M_LAST_DECISION] = -1.0;
    if (ml.has_last) {
      m[M_LAST_T] = ml.last.t;
      for (int i = 0; i < 3; ++i) m[M_LAST_Q + i] = ml.last.q[i];
      m[M_LAST_SIGMA] = ml.last.sigma;
      m[M_LAST_NIS] = ml.last.nis;
      m[M_LAST_DECISION] = static_cast<double>(static_cast<int>(ml.last.decision));
      m[M_LAST_REASON] = static_cast<double>(static_cast<int>(ml.last.reason));
    }
    m[M_FEATURES_READY] = (nav.opts.features && nav.features.ready()) ? 1.0 : 0.0;
    m[M_MODEL_NODES] = model_ ? static_cast<double>(model_->n_nodes()) : 0.0;
    return Status::Ok;
  }

  Status get_diag(double* d, std::size_t n) const {
    using namespace layout;
    if (d == nullptr || n != static_cast<std::size_t>(N_DIAG)) return Status::BadInput;
    d[D_IMU] = static_cast<double>(n_imu);
    d[D_FIXES] = static_cast<double>(n_fixes);
    d[D_GNSS_ACCEPT] = static_cast<double>(n_accept);
    d[D_GNSS_REJECT] = static_cast<double>(n_reject);
    d[D_RESETS] = static_cast<double>(nav.n_resets);
    d[D_LATE_APPLIED] = static_cast<double>(nav.n_late_applied);
    d[D_LATE_DROPPED] = static_cast<double>(nav.n_late_dropped);
    d[D_BAD_INPUT] = static_cast<double>(n_bad);
    d[D_ALIGN_T] = nav.align_t;
    d[D_NHC] = nav.nhc_applied ? 1.0 : 0.0;
    d[D_STATIONARY] = nav.det.stationary ? 1.0 : 0.0;
    d[D_OVERFLOW] = static_cast<double>(nav.n_overflow);
    return Status::Ok;
  }

 private:
  bool has_t0_ = false;
  std::int64_t t0_ns_ = 0;
  std::shared_ptr<const SpeedModel> model_;
  MlModelStatus model_status_ = MlModelStatus::None;
  int rung_ = 2;
  bool ml_off_ = false, rate_ok_ = true;
  int ml_status_ = layout::ML_OFF_RUNG;

  void refresh_ml() {
    using namespace layout;
    if (rung_ < 3) {
      ml_status_ = ML_OFF_RUNG;
    } else if (ml_off_) {
      ml_status_ = ML_OFF_FLAG;
    } else if (!rate_ok_) {
      ml_status_ = ML_OFF_RATE;
    } else if (!model_) {
      ml_status_ = ML_OFF_NO_MODEL;
    } else {
      ml_status_ = ML_ON;
    }
    ml.model = ml_status_ == ML_ON ? model_ : nullptr;
    ml.enabled = ml_status_ == ML_ON && ml.cfg.enabled;
    ml.on_row = ml_hook;
    ml.row_ctx = hook_ctx;
  }

  static void on_tick_cb(void* ctx, Navigator& nav) {
    Engine* self = static_cast<Engine*>(ctx);
    self->ml.on_row = self->ml_hook;
    self->ml.row_ctx = self->hook_ctx;
    self->ml.step(nav);
  }

  Status bad() {
    ++n_bad;
    return Status::BadInput;
  }
  double to_seconds(std::int64_t t_ns) {
    if (!has_t0_) {
      t0_ns_ = t_ns;
      has_t0_ = true;
    }
    return static_cast<double>(t_ns - t0_ns_) * 1e-9;
  }

  static void on_update_cb(void* ctx, const NavUpdate& u) {
    Engine* self = static_cast<Engine*>(ctx);
    if (u.name[0] == 'g' && u.name[5] == 'p') {  // "gnss_pos"
      if (u.accepted) {
        ++self->n_accept;
      } else {
        ++self->n_reject;
      }
    }
    if (self->update_hook) self->update_hook(self->hook_ctx, u);
  }

  // FusionEngine._on_record
  static void on_record_cb(void* ctx, const Navigator& nav) {
    Engine* self = static_cast<Engine*>(ctx);
    EngineOutput o;
    Vec3 p;
    if (!nav.has_eskf) {
      const GnssFix& fx = nav.last_fix;
      if (!nav.has_last_fix || !all_finite3(fx.p)) {  // no output yet (Python appends nothing either)
        self->last_record_had_output = false;
        if (self->record_hook) self->record_hook(self->hook_ctx, *self);
        return;
      }
      const double sh = std::isfinite(fx.acc_h) ? pymax(fx.acc_h / cfg::acc68, 1.0) : 10.0;
      const double sv = std::isfinite(fx.acc_v) ? fx.acc_v : 2.0 * sh;
      p = fx.p;
      o.v = vec3(NAN, NAN, NAN);
      o.P_pos = diag3(sh * sh, sh * sh, sv * sv);
      o.ba = Vec3{};
      o.bg = Vec3{};
      o.heading_deg = std::isfinite(fx.course_deg) ? fx.course_deg : NAN;
    } else {
      const Eskf& e = nav.eskf;
      p = e.x.p;
      o.v = e.x.v;
      Mat3 P = e.P.block<3, 3>(0, 0);
      symmetrize(P);
      o.P_pos = P;
      o.ba = e.x.ba;
      o.bg = e.x.bg;
      Mat3 C_db;
      if (nav.mount_snapshot(C_db)) {  // vehicle heading: body x axis in ENU
        const Vec3 xb = e.C * row3(C_db, 0);
        o.heading_deg = py_mod(degrees(std::atan2(xb[0], xb[1])), 360.0);
      } else {
        o.heading_deg = py_mod(degrees(std::atan2(o.v[0], o.v[1])), 360.0);
      }
    }
    o.p = p;
    if (self->has_ltp) {
      self->ltp.to_geodetic(p, o.lat, o.lon, o.h);
    }
    o.t = nav.t;
    o.mode = static_cast<int>(nav.mode);
    Mat3 Cm;
    o.mount_ok = nav.mount_snapshot(Cm);
    o.ml_status = self->ml_status_;
    o.ml_n_pred = self->ml.n_pred;
    o.ml_n_accept = self->ml.n_accept;
    o.ml_n_downweight = self->ml.n_downweight;
    o.ml_n_reject = self->ml.n_reject;
    o.valid = true;
    self->out = o;
    self->last_record_had_output = true;
    ++self->n_records;
    if (self->record_hook) self->record_hook(self->hook_ctx, *self);
  }
};

}  // namespace abraxas
