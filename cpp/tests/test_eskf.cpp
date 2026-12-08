// CPP-08..13 and EKF analogues: 20-state ESKF predict / update / gate / reset.
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <new>

#include "abraxas/config_defaults.hpp"
#include "abraxas/eskf.hpp"
#include "harness.hpp"
#include "test_util.hpp"

using namespace abraxas;

// ---- CPP-11: count every heap allocation made by this test executable
static long g_allocs = 0;
void* operator new(std::size_t n) {
  ++g_allocs;
  void* p = std::malloc(n ? n : 1);
  if (!p) throw std::bad_alloc();
  return p;
}
void* operator new[](std::size_t n) {
  ++g_allocs;
  void* p = std::malloc(n ? n : 1);
  if (!p) throw std::bad_alloc();
  return p;
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }

static Eskf make_filter() {
  EskfConfig c;
  NominalState x0;
  x0.q = qexp(vec3(0.01, -0.02, 0.8));
  x0.v = vec3(5.0, 3.0, 0.0);
  return Eskf(c, x0, Eskf::default_P0(c), gravity_n(cfg::gravity_up_mps2));
}

TEST(ekf_predict_grows_position_variance_and_keeps_symmetry) {
  Eskf e = make_filter();
  const double p0 = e.P(0, 0);
  const Vec3 f = vec3(0.1, 0.2, cfg::gravity_up_mps2), w = vec3(0.0, 0.0, 0.05);
  for (int k = 0; k < 100; ++k) CHECK(e.predict(f, w, f, w, 0.01) == Status::Ok);
  CHECK(e.P(0, 0) > p0);
  CHECK(testutil::asymmetry(e.P) == 0.0);
  CHECK(testutil::is_psd(e.P, 0.0));
  CHECK(e.n_predict == 100);
}

TEST(ekf10_gnss_error_states_decay) {
  Eskf e = make_filter();
  e.gb = vec3(1.0, -1.0, 2.0);
  const Vec3 f = vec3(0.0, 0.0, cfg::gravity_up_mps2), w{};
  Vec3 fs[11], ws[11];
  for (int k = 0; k < 11; ++k) {
    fs[k] = f;
    ws[k] = w;
  }
  Mat3 Cs[11];
  CHECK(e.predict_block(fs, ws, 11, 0.01, Cs) == Status::Ok);
  const double phi = std::exp(-0.1 / cfg::eskf_gnss_bias_tau_s);
  CHECK_NEAR(e.gb[0], 1.0 * phi, 1e-15);
  CHECK(e.n_predict == 10);
}

TEST(cpp08_joseph_psd_with_consider_gain) {
  testutil::Lcg r(5);
  for (int trial = 0; trial < 50; ++trial) {
    Eskf e = make_filter();
    Mat<kNx, kNx> A;
    for (double& v : A.a) v = r.normal();
    e.P = mul_bt(A, A) * 0.1 + MatN::identity() * 1e-6;
    Mat<2, kNx> H;
    for (double& v : H.a) v = r.normal();
    Mat<2, 2> R{};
    R(0, 0) = 0.5;
    R(1, 1) = 0.7;
    Mat<2, 1> nu;
    nu[0] = 1e-3 * r.normal();
    nu[1] = 1e-3 * r.normal();
    const UpdateResult res = e.update<2>(Meas::Nhc, nu, H, R, UpdateMode::ConsiderBiases, true);
    CHECK(res.accepted);
    CHECK(testutil::asymmetry(e.P) == 0.0);
    CHECK(testutil::is_psd(e.P, 1e-12));
  }
}

TEST(ekf05_consider_mode_freezes_biases) {
  Eskf e = make_filter();
  e.P(3, 9) = e.P(9, 3) = 1e-4;  // correlation that would move the accel bias
  const Vec3 ba0 = e.x.ba;
  Mat<3, kNx> H{};
  for (int i = 0; i < 3; ++i) H(i, 3 + i) = 1.0;
  e.update<3>(Meas::Zupt, vec3(0.1, 0.1, 0.1), H, Mat3::identity() * 0.01, UpdateMode::ConsiderBiases, true);
  for (int i = 0; i < 3; ++i) CHECK(e.x.ba[i] == ba0[i]);
}

TEST(cpp09_gate_rejects_50m_jump) {
  Eskf e = make_filter();
  const NominalState before = e.x;
  const MatN P_before = e.P;
  const UpdateResult r = e.gnss_position(e.x.p + vec3(50.0, 0.0, 0.0), 1.0, 1.5);
  CHECK(!r.accepted);
  CHECK(r.status == Status::Rejected);
  CHECK(r.nis > r.threshold);
  for (int i = 0; i < 3; ++i) CHECK(e.x.p[i] == before.p[i]);
  CHECK(e.P.a == P_before.a);
  CHECK(e.consecutive_rejects[static_cast<int>(Meas::GnssPos)] == 1);
}

TEST(ekf08_measurement_reduces_uncertainty) {
  Eskf e = make_filter();
  const double p0 = e.P(0, 0);
  const UpdateResult r = e.gnss_position(e.x.p + vec3(1.0, -1.0, 0.5), 1.0, 1.5);
  CHECK(r.accepted && r.status == Status::Ok);
  CHECK(e.P(0, 0) < p0);
  CHECK(testutil::is_psd(e.P, 0.0));
}

TEST(ekf07_non_spd_innovation_returns_status) {
  Eskf e = make_filter();
  e.P = MatN{};
  Mat<2, kNx> H{};
  H(0, 3) = 1.0;
  H(1, 4) = 1.0;
  Mat<2, 1> nu;
  const UpdateResult r = e.update<2>(Meas::GnssVel, nu, H, Mat<2, 2>{});
  CHECK(r.status == Status::NotSPD);
  CHECK(!r.accepted);
}

TEST(ekf06_reset_jacobian_applied) {
  Eskf e = make_filter();
  const double p66 = e.P(6, 6);
  Mat<kNx, 1> dx{};
  dx[8] = 0.05;
  e.inject(dx);
  CHECK(e.P(6, 6) != p66 || e.P(6, 7) != 0.0 || e.P(7, 6) != 0.0);
  CHECK(testutil::asymmetry(e.P) == 0.0);
}

TEST(ekf13_reset_position_restores_bias_block) {
  Eskf e = make_filter();
  e.set_gnss_bias_sigma(2.0, 3.0);
  const Vec3 v = vec3(1, 2, 0);
  e.reset_position(vec3(10, 20, 30), 1.0, 1.5, &v, 1.0);
  CHECK(e.x.p[0] == 10.0 && e.x.v[1] == 2.0);
  CHECK(e.P(kIgb, kIgb) == 4.0);
  CHECK(e.P(0, kIgb) == -4.0);
  CHECK(e.P(0, 0) == 1.0 + 4.0);
  CHECK(e.P(2, 2) == 1.5 * 1.5 + 9.0);
  CHECK(e.P(3, 3) == 1.0);
}

TEST(cpp12_bad_dt_is_bad_input) {
  Eskf e = make_filter();
  const Vec3 f = vec3(0, 0, 9.8), w{};
  CHECK(e.predict(f, w, f, w, 0.0) == Status::BadInput);
  CHECK(e.predict(f, w, f, w, -1.0) == Status::BadInput);
  CHECK(e.predict(vec3(NAN, 0, 0), w, f, w, 0.01) == Status::BadInput);
  Vec3 fs[2] = {f, f}, ws[2] = {w, w};
  Mat3 Cs[2];
  CHECK(e.predict_block(fs, ws, 2, 0.0, Cs) == Status::BadInput);
  CHECK(e.n_predict == 0);
}

TEST(cpp11_no_heap_allocation_in_step_path) {
  Eskf e = make_filter();
  e.set_mount(Mat3::identity(), 0.01);
  const Vec3 f = vec3(0.1, 0.0, cfg::gravity_up_mps2), w = vec3(0.0, 0.0, 0.01);
  Vec3 fs[11], ws[11];
  for (int k = 0; k < 11; ++k) {
    fs[k] = f;
    ws[k] = w;
  }
  Mat3 Cs[11];
  Mat<2, kNx> H{};
  H(0, 3) = 1.0;
  H(1, 4) = 1.0;
  Mat<2, 2> R = Mat<2, 2>::identity() * 0.04;
  const long before = g_allocs;
  for (int k = 0; k < 10000; ++k) {
    e.predict(f, w, f, w, 0.01);
    if (k % 10 == 0) e.predict_block(fs, ws, 11, 0.01, Cs);
    Mat<2, 1> nu;
    nu[0] = 1e-3;
    nu[1] = -1e-3;
    e.update<2>(Meas::GnssVel, nu, H, R);
    e.gnss_position(e.x.p, 1.0, 1.5);
  }
  CHECK(g_allocs - before == 0);
}

TEST(cpp13_step_time_measured) {
  Eskf e = make_filter();
  const Vec3 f = vec3(0.1, 0.0, cfg::gravity_up_mps2), w = vec3(0.0, 0.0, 0.01);
  const int n = 100000;
  const auto t0 = std::chrono::steady_clock::now();
  for (int k = 0; k < n; ++k) e.predict(f, w, f, w, 0.01);
  const auto t1 = std::chrono::steady_clock::now();
  const double ns = std::chrono::duration<double, std::nano>(t1 - t0).count() / n;
  std::printf("  CPP-13: %.0f ns per 20-state predict (this machine, Release; no claim)\n", ns);
  CHECK(std::isfinite(e.P(0, 0)));
}
