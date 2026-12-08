// JNI-03/04/05 (facade side) and the live-style LLH / nanosecond-clock path. JNI-02 lives in test_parity.
#include <cmath>
#include <cstdint>

#include "abraxas/config_defaults.hpp"
#include "abraxas/engine.hpp"
#include "abraxas/handles.hpp"
#include "harness.hpp"

using namespace abraxas;
using namespace abraxas::layout;

static void default_params(double* p) {
  for (int i = 0; i < N_PARAMS; ++i) p[i] = 0.0;
  p[P_VERSION] = PARAMS_VERSION;
  p[P_FS_HZ] = cfg::sim_imu_rate_hz;
  p[P_RUNG] = 2;
  p[P_MOUNT_SOURCE] = 0;
}

TEST(jni03_bad_params_rejected) {
  static Engine e;
  double p[N_PARAMS + 1];
  default_params(p);
  CHECK(e.configure(p, N_PARAMS) == Status::Ok);
  CHECK(e.configure(p, N_PARAMS - 1) == Status::BadInput);
  CHECK(e.configure(p, N_PARAMS + 1) == Status::BadInput);
  CHECK(e.configure(nullptr, N_PARAMS) == Status::BadInput);
  p[P_VERSION] = 99;
  CHECK(e.configure(p, N_PARAMS) == Status::BadInput);
  default_params(p);
  p[P_RUNG] = 4;  // map matching is Python-only
  CHECK(e.configure(p, N_PARAMS) == Status::BadInput);
  p[P_RUNG] = 3;  // ML speed: ok without a model (runs as rung 2, ML off)
  CHECK(e.configure(p, N_PARAMS) == Status::Ok);
  CHECK(e.ml_status() == ML_OFF_NO_MODEL);
  p[P_ML_OFF] = 2;
  CHECK(e.configure(p, N_PARAMS) == Status::BadInput);
  p[P_ML_OFF] = 1;
  CHECK(e.configure(p, N_PARAMS) == Status::Ok);
  CHECK(e.ml_status() == ML_OFF_FLAG);
  default_params(p);
  p[P_MOUNT_SOURCE] = 2;
  p[P_MOUNT_SIGMA_DEG] = 1.0;  // C_db all zero: not a rotation
  CHECK(e.configure(p, N_PARAMS) == Status::BadInput);
  for (int k = 0; k < 9; ++k) p[P_CDB0 + k] = cfg::c_d2b_nominal[k];
  CHECK(e.configure(p, N_PARAMS) == Status::Ok);
  default_params(p);
  p[P_FS_HZ] = NAN;
  CHECK(e.configure(p, N_PARAMS) == Status::BadInput);
}

TEST(jni04_state_layout_is_contiguous_and_complete) {
  CHECK(S_PE + 3 == S_VE && S_VE + 3 == S_HEADING && S_HEADING + 1 == S_PPOS && S_PPOS + 9 == S_MODE);
  CHECK(S_MODE + 1 == S_BA && S_BA + 3 == S_BG && S_BG + 3 == S_SIGMA_H && S_SIGMA_H + 1 == S_RECORDS);
  CHECK(S_RECORDS + 1 == S_MOUNT_OK && S_MOUNT_OK + 1 == N_STATE && N_STATE == 30);
  CHECK(P_CDB0 + 9 == P_MOUNT_SIGMA_DEG && P_ML_OFF + 1 == N_PARAMS);
  static Engine e;
  double p[N_PARAMS];
  default_params(p);
  CHECK(e.configure(p, N_PARAMS) == Status::Ok);
  double s[N_STATE];
  CHECK(e.get_state(s, N_STATE) == Status::NotReady);
  CHECK(s[S_MODE] == -1.0);
  CHECK(e.get_state(s, N_STATE - 1) == Status::BadInput);
  double d[N_DIAG];
  CHECK(e.get_diag(d, N_DIAG) == Status::Ok);
  CHECK(e.get_diag(d, 3) == Status::BadInput);
}

TEST(engine_live_path_llh_and_ns_clock) {
  static Engine e;
  double p[N_PARAMS];
  default_params(p);
  CHECK(e.configure(p, N_PARAMS) == Status::Ok);
  const std::int64_t t0 = 123456789012345LL;
  const Vec3 f = vec3(0.0, 0.0, cfg::gravity_up_mps2), w{};
  int fixes = 0;
  for (int k = 0; k < 500; ++k) {
    const std::int64_t tn = t0 + static_cast<std::int64_t>(k) * 10000000LL;
    if (k % 100 == 50) {
      CHECK(e.push_gnss_llh_ns(tn, 28.6, 77.2, 216.0, 4.0, 6.0, 0.0, 0.0, G_HAS_SPEED | G_HAS_VACC) == Status::Ok);
      ++fixes;
    }
    CHECK(e.push_imu_ns(tn, f, w) == Status::Ok);
  }
  CHECK(e.push_imu_ns(t0, f, w) == Status::BadInput);  // time went backwards
  double s[N_STATE];
  CHECK(e.get_state(s, N_STATE) == Status::Ok);
  CHECK(s[S_MODE] == 0.0);  // INIT: not aligned while standing still (no heading yet)
  CHECK_NEAR(s[S_LAT], 28.6, 1e-9);
  CHECK_NEAR(s[S_LON], 77.2, 1e-9);
  CHECK_NEAR(s[S_T], 4.9, 1e-12);  // last 10 Hz boundary (sample 490); 4.99 needs the next sample or finish()
  CHECK(s[S_RECORDS] == 45.0);      // outputs from the first fix (0.5 s) on: records 5..49
  double d[N_DIAG];
  e.get_diag(d, N_DIAG);
  CHECK(d[D_IMU] == 500.0 && d[D_FIXES] == fixes && d[D_BAD_INPUT] == 1.0);
  CHECK(e.push_gnss_llh_ns(t0, 95.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0) == Status::BadInput);
}

TEST(jni05_handle_registry_destroy_twice_and_null) {
  HandleRegistry<int, 2> reg;
  int* a = new int(1);
  const std::int64_t h = reg.add(a);
  CHECK(h != 0);
  std::unique_lock<std::mutex> lk;
  CHECK(reg.acquire(0, lk) == nullptr);
  CHECK(reg.acquire(-5, lk) == nullptr);
  CHECK(reg.acquire(h, lk) == a);
  lk.unlock();
  int* got = reg.remove(h);
  CHECK(got == a);
  delete got;
  CHECK(reg.remove(h) == nullptr);  // destroy twice: no crash, error
  std::unique_lock<std::mutex> lk2;
  CHECK(reg.acquire(h, lk2) == nullptr);  // stale handle
  int* b = new int(2);
  const std::int64_t h2 = reg.add(b);
  CHECK(h2 != h);  // the slot is reused with a new generation
  int* c = new int(3);
  const std::int64_t h3 = reg.add(c);
  int* d = new int(4);
  CHECK(reg.add(d) == 0);  // full
  delete d;
  delete reg.remove(h2);
  delete reg.remove(h3);
}
