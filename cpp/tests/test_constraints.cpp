// ZUPT / ZARU / NHC, stationary detector and mount estimator (stretch goal of 6.2, ported in full).
#include <cmath>

#include "abraxas/config_defaults.hpp"
#include "abraxas/constraints.hpp"
#include "abraxas/mount.hpp"
#include "harness.hpp"
#include "test_util.hpp"

using namespace abraxas;

static Eskf make_filter(const Vec3& v) {
  EskfConfig c;
  NominalState x0;
  x0.v = v;
  return Eskf(c, x0, Eskf::default_P0(c), gravity_n(cfg::gravity_up_mps2));
}

TEST(zupt_pulls_velocity_to_zero) {
  Eskf e = make_filter(vec3(0.05, -0.04, 0.01));
  const UpdateResult r = zupt(e, 0.02, false);
  CHECK(r.accepted);
  CHECK(norm3(e.x.v) < 0.01);
}

TEST(zupt_force_bypasses_gate) {
  Eskf e = make_filter(vec3(3.0, 0.0, 0.0));
  e.P(3, 3) = e.P(4, 4) = e.P(5, 5) = 1e-6;
  CHECK(!zupt(e, 0.02, false).accepted);
  CHECK(zupt(e, 0.02, true).accepted);
}

TEST(zaru_observes_gyro_bias) {
  Eskf e = make_filter(Vec3{});
  const Vec3 w = vec3(1e-3, -2e-3, 5e-4);
  for (int k = 0; k < 50; ++k) zaru(e, w, 2e-4);
  for (int i = 0; i < 3; ++i) CHECK_NEAR(e.x.bg[i], w[i], 2e-4);
}

TEST(nhc_reduces_lateral_velocity) {
  Eskf e = make_filter(vec3(10.0, 0.5, 0.0));  // body x = nav x with identity attitude and mount
  e.set_mount(Mat3::identity(), radians(1.0));
  ConstraintConfig c;
  const double lat0 = std::fabs(e.x.v[1]);
  for (int k = 0; k < 20; ++k) nhc(e, Mat3::identity(), 0.0, c);
  CHECK(std::fabs(e.x.v[1]) < lat0);
  CHECK(testutil::is_psd(e.P, 1e-12));
}

TEST(nhc_sigma_grows_with_yaw_rate) {
  ConstraintConfig c;
  CHECK(nhc_sigma_lat(c, 0.2) > nhc_sigma_lat(c, 0.0));
  c.nhc_adaptive = false;
  CHECK(nhc_sigma_lat(c, 0.2) == c.nhc_sigma_lat0_mps);
}

TEST(stationary_detector_enters_and_leaves) {
  ConstraintConfig c;
  StationaryDetector d(c, 100.0);
  CHECK(d.n_win == 50);
  Vec3 f[10], w[10];
  testutil::Lcg r(3);
  for (int tick = 0; tick < 30; ++tick) {  // 3 s at rest with tiny noise
    for (int k = 0; k < 10; ++k) {
      f[k] = vec3(1e-3 * r.normal(), 1e-3 * r.normal(), cfg::gravity_up_mps2);
      w[k] = vec3(1e-4 * r.normal(), 1e-4 * r.normal(), 1e-4 * r.normal());
    }
    d.update(f, w, 10, false, 0.0);
  }
  CHECK(d.stationary);
  for (int tick = 0; tick < 10; ++tick) {  // driving: strong vibration
    for (int k = 0; k < 10; ++k) {
      f[k] = vec3(0.5 * r.normal(), 0.5 * r.normal(), cfg::gravity_up_mps2 + 0.5 * r.normal());
      w[k] = vec3(0.05 * r.normal(), 0.05 * r.normal(), 0.05 * r.normal());
    }
    d.update(f, w, 10, true, 5.0);
  }
  CHECK(!d.stationary);
  CHECK(d.n_transitions == 2);
}

TEST(mount_estimator_recovers_a_known_mount) {
  MountEstConfig c;
  MountEstimator m(c, 100.0);
  const Mat3 C_db = q2dcm(qexp(vec3(0.3, -0.2, 1.1)));  // rows: body axes in d
  const Vec3 down_d = row3(C_db, 2), fwd_d = row3(C_db, 0);
  Vec3 f[100], w[100];
  // a stop: specific force = -down (up) direction, then straight accelerations along body x
  for (int k = 0; k < 100; ++k) {
    f[k] = -cfg::gravity_up_mps2 * down_d;
    w[k] = Vec3{};
  }
  m.add_imu(f, w, 100, true);
  m.add_imu(f, w, 100, true);
  double speed = 2.0, t = 0.0;
  for (int s = 0; s < 40; ++s) {
    const double a = (s % 2 == 0) ? 1.5 : -1.0;
    for (int k = 0; k < 100; ++k) f[k] = -cfg::gravity_up_mps2 * down_d + a * fwd_d;
    m.add_imu(f, w, 100, false);
    speed += a;
    t += 1.0;
    m.add_gnss_speed(t, speed);
    m.estimate(t);
  }
  CHECK(m.n_stops == 1);
  CHECK(m.has_C_db);
  CHECK(rotation_angle(m.C_db, C_db) < 1e-9);
}
