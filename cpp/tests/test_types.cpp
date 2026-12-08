// CPP-02/03/04 and the chi-square table check (CPP-10): fixed-size algebra and rotations.
#include <cmath>

#include "abraxas/chi2_table.hpp"
#include "abraxas/types.hpp"
#include "harness.hpp"
#include "test_util.hpp"

using namespace abraxas;

TEST(cpp02_dcm_orthonormal_and_det) {  // FR-02 analogue
  testutil::Lcg g(2);
  double worst = 0.0, worst_det = 0.0;
  for (int n = 0; n < 1000; ++n) {
    const Mat3 C = q2dcm(testutil::rand_quat(g));
    const Mat3 E = mul_bt(C, C) - Mat3::identity();
    for (double v : E.a) worst = std::fmax(worst, std::fabs(v));
    const double det = C(0, 0) * (C(1, 1) * C(2, 2) - C(1, 2) * C(2, 1)) -
                       C(0, 1) * (C(1, 0) * C(2, 2) - C(1, 2) * C(2, 0)) +
                       C(0, 2) * (C(1, 0) * C(2, 1) - C(1, 1) * C(2, 0));
    worst_det = std::fmax(worst_det, std::fabs(det - 1.0));
  }
  CHECK(worst < 1e-12);
  CHECK(worst_det < 1e-12);
}

TEST(cpp02_quat_dcm_roundtrip_incl_180) {  // FR-03 analogue
  testutil::Lcg g(3);
  Quat qs[1003];
  for (int n = 0; n < 1000; ++n) qs[n] = testutil::rand_quat(g);
  qs[1000] = Quat{0, 1, 0, 0};
  qs[1001] = Quat{0, 0, 0, 1};
  qs[1002] = qexp(vec3(kPi - 1e-9, 0, 0));
  double worst = 0.0;
  for (const Quat& q : qs) {
    const Mat3 D = q2dcm(dcm2q(q2dcm(q))) - q2dcm(q);
    for (double v : D.a) worst = std::fmax(worst, std::fabs(v));
  }
  CHECK(worst < 1e-12);
}

TEST(cpp02_product_matches_dcm_product) {  // FR-05 analogue
  testutil::Lcg g(4);
  double worst = 0.0;
  for (int n = 0; n < 500; ++n) {
    const Quat p = testutil::rand_quat(g), q = testutil::rand_quat(g);
    const Mat3 D = q2dcm(qmul(p, q)) - q2dcm(p) * q2dcm(q);
    for (double v : D.a) worst = std::fmax(worst, std::fabs(v));
  }
  CHECK(worst < 1e-12);
}

TEST(cpp02_exp_log_inverse) {
  const double mags[] = {0.0, 1e-12, 1e-8, 1e-3, 1.0, kPi - 1e-6};
  const Vec3 d = vec3(0.3, -0.5, 0.81);
  for (double m : mags) {
    const Vec3 phi = d * (m / norm3(d));
    const Vec3 back = qlog(qexp(phi));
    for (int i = 0; i < 3; ++i) CHECK_NEAR(back[i], phi[i], 1e-12 * std::fmax(1.0, m));
  }
}

TEST(cpp03_small_angle_exp_branch) {
  const double mags[] = {0.0, 1e-12, 1e-8};
  for (double m : mags) {
    const Quat q = qexp(vec3(m, 0.0, 0.0));
    CHECK(std::isfinite(q.w) && std::isfinite(q.x) && std::isfinite(q.y) && std::isfinite(q.z));
    CHECK_NEAR(std::sqrt(q.w * q.w + q.x * q.x + q.y * q.y + q.z * q.z), 1.0, 1e-15);
  }
}

TEST(cpp04_cholesky_rejects_non_spd) {
  Mat<2, 2> S;
  S(0, 0) = 1.0;
  S(0, 1) = S(1, 0) = 2.0;
  S(1, 1) = 1.0;  // eigenvalues 3 and -1
  Mat<2, 2> L;
  CHECK(cholesky(S, L) == Status::NotSPD);
  Mat<2, 1> b, x;
  CHECK(spd_solve(S, b, x) == Status::NotSPD);
  Mat<2, 2> Z{};
  CHECK(cholesky(Z, L) == Status::NotSPD);
}

TEST(cpp04_cholesky_solve_spd) {
  Mat3 S;
  const double v[9] = {4, 1, 0.5, 1, 3, 0.2, 0.5, 0.2, 2};
  for (int k = 0; k < 9; ++k) S.a[k] = v[k];
  Vec3 b = vec3(1, -2, 0.5), x;
  CHECK(spd_solve(S, b, x) == Status::Ok);
  const Vec3 r = S * x - b;
  for (int i = 0; i < 3; ++i) CHECK_NEAR(r[i], 0.0, 1e-14);
}

// CPP-10: the generated thresholds satisfy the closed-form chi-square CDFs (m = 1, 2, 3).
TEST(cpp10_chi2_thresholds_match_cdf) {
  for (int i = 0; i < kChi2NumProbs; ++i) {
    const double p = kChi2Probs[i];
    const double x1 = kChi2[i][0], x2 = kChi2[i][1], x3 = kChi2[i][2];
    CHECK_NEAR(std::erf(std::sqrt(x1 / 2.0)), p, 1e-12);
    CHECK_NEAR(1.0 - std::exp(-x2 / 2.0), p, 1e-12);
    CHECK_NEAR(std::erf(std::sqrt(x3 / 2.0)) - std::sqrt(2.0 * x3 / kPi) * std::exp(-x3 / 2.0), p, 1e-12);
    CHECK(chi2_threshold(p, 1) == x1 && chi2_threshold(p, 3) == x3);
  }
  CHECK(chi2_threshold(0.5, 2) < 0.0);
  CHECK(chi2_threshold(0.99, 4) < 0.0);
  const double lo = kNis3Lo, hi = kNis3Hi;
  CHECK_NEAR(std::erf(std::sqrt(lo / 2.0)) - std::sqrt(2.0 * lo / kPi) * std::exp(-lo / 2.0), 0.025, 1e-12);
  CHECK_NEAR(std::erf(std::sqrt(hi / 2.0)) - std::sqrt(2.0 * hi / kPi) * std::exp(-hi / 2.0), 0.975, 1e-12);
}

TEST(numpy_pairwise_sum_and_py_mod) {
  double a[200];
  for (int i = 0; i < 200; ++i) a[i] = 1.0 / (i + 1);
  double seq = 0.0;
  for (int i = 0; i < 200; ++i) seq += a[i];
  CHECK_NEAR(np_pairwise_sum(a, 200), seq, 1e-13);
  CHECK(np_pairwise_sum(a, 0) == 0.0);
  CHECK(py_mod(-30.0, 360.0) == 330.0);
  CHECK(py_mod(370.0, 360.0) == 10.0);
  CHECK(pymax(NAN, 1.0) != pymax(NAN, 1.0));  // Python max(nan, 1) is nan
  CHECK(pymax(1.0, NAN) == 1.0);
}

TEST(nearest_rotation_of_rotation_is_identity_map) {
  testutil::Lcg g(9);
  for (int n = 0; n < 100; ++n) {
    const Mat3 C = q2dcm(testutil::rand_quat(g));
    Mat3 R;
    CHECK(nearest_rotation(C, R) == Status::Ok);
    for (int k = 0; k < 9; ++k) CHECK_NEAR(R.a[k], C.a[k], 1e-15);
  }
  Mat3 P = Mat3::identity() * 1.1;  // scaled identity -> identity
  Mat3 R;
  CHECK(nearest_rotation(P, R) == Status::Ok);
  CHECK_NEAR(R(0, 0), 1.0, 1e-15);
  CHECK(nearest_rotation(-Mat3::identity(), R) == Status::BadInput);  // det < 0 is refused
}
