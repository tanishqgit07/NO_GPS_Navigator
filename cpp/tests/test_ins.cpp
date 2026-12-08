// CPP-07 and INS-02/09 analogues: strapdown mechanization.
#include <cmath>

#include "abraxas/config_defaults.hpp"
#include "abraxas/ins.hpp"
#include "harness.hpp"
#include "test_util.hpp"

using namespace abraxas;

TEST(cpp07_stationary_hold_60000_steps) {  // INS-01
  NominalState x;
  const Vec3 f = vec3(0.0, 0.0, cfg::gravity_up_mps2), w{};
  const Vec3 g = gravity_n(cfg::gravity_up_mps2);
  Mat3 C = q2dcm(x.q);
  for (int k = 0; k < 60000; ++k) {
    NominalState xn;
    Mat3 C1;
    CHECK(ins_step(x, f, w, f, w, 0.01, g, C, xn, C1) == Status::Ok);
    x = xn;
    C = C1;
  }
  CHECK(norm3(x.p) < 1e-9);
}

TEST(ins02_constant_rate_rotation_exact) {
  NominalState x;
  const Vec3 w = vec3(0.01, -0.02, 0.3), z{};
  Mat3 C = q2dcm(x.q);
  for (int k = 0; k < 1000; ++k) {
    NominalState xn;
    Mat3 C1;
    ins_step(x, z, w, z, w, 0.01, z, C, xn, C1);
    x = xn;
    C = C1;
  }
  const Vec3 err = qlog(qmul(qconj(x.q), qexp(w * 10.0)));
  CHECK(norm3(err) < 1e-12);
}

TEST(ins_constant_acceleration_is_exact) {  // trapezoid integration is exact for constant acceleration
  NominalState x;
  const Vec3 a = vec3(0.5, -0.2, 0.0);
  const Vec3 f = a + vec3(0.0, 0.0, cfg::gravity_up_mps2), w{};
  const Vec3 g = gravity_n(cfg::gravity_up_mps2);
  Mat3 C = q2dcm(x.q);
  for (int k = 0; k < 1000; ++k) {
    NominalState xn;
    Mat3 C1;
    ins_step(x, f, w, f, w, 0.01, g, C, xn, C1);
    x = xn;
    C = C1;
  }
  for (int i = 0; i < 3; ++i) CHECK_NEAR(x.p[i], 0.5 * a[i] * 100.0, 1e-9);
}

TEST(ins09_block_equals_steps) {
  testutil::Lcg r(11);
  Vec3 f[11], w[11];
  for (int k = 0; k < 11; ++k) {
    f[k] = vec3(r.normal(), r.normal(), 9.8 + r.normal());
    w[k] = vec3(0.1 * r.normal(), 0.1 * r.normal(), 0.1 * r.normal());
  }
  NominalState x0;
  x0.q = qexp(vec3(0.1, -0.2, 0.3));
  x0.v = vec3(3, 4, 0);
  x0.bg = vec3(1e-3, 0, -1e-3);
  x0.ba = vec3(0.01, 0.02, -0.01);
  const Vec3 g = gravity_n(cfg::gravity_up_mps2);
  NominalState xs = x0;
  Mat3 C = q2dcm(x0.q);
  for (int k = 0; k < 10; ++k) {
    NominalState xn;
    Mat3 C1;
    ins_step(xs, f[k], w[k], f[k + 1], w[k + 1], 0.01, g, C, xn, C1);
    xs = xn;
    C = C1;
  }
  NominalState xb;
  Mat3 Cs[11];
  CHECK(propagate_block(x0, f, w, 11, 0.01, g, xb, Cs) == Status::Ok);
  for (int i = 0; i < 3; ++i) {
    CHECK_NEAR(xb.p[i], xs.p[i], 1e-12);
    CHECK_NEAR(xb.v[i], xs.v[i], 1e-12);
  }
  CHECK_NEAR(xb.q.w, xs.q.w, 1e-15);
  CHECK_NEAR(xb.t, xs.t, 1e-15);
}

TEST(ins_bad_dt_rejected) {
  NominalState x, xn;
  Mat3 C = q2dcm(x.q), C1;
  const Vec3 z{};
  CHECK(ins_step(x, z, z, z, z, 0.0, z, C, xn, C1) == Status::BadInput);
  CHECK(ins_step(x, z, z, z, z, -0.01, z, C, xn, C1) == Status::BadInput);
  CHECK(ins_step(x, z, z, z, z, NAN, z, C, xn, C1) == Status::BadInput);
}
