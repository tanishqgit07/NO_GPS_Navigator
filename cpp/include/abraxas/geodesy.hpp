// WGS-84 geodesy and the local ENU tangent plane (port of abraxas/frames.py, MATH.md §3).
#pragma once

#include <cmath>

#include "abraxas/config_defaults.hpp"
#include "abraxas/types.hpp"

namespace abraxas {

inline double wgs84_N(double lat) {
  const double s = std::sin(lat);
  return cfg::wgs84_a / std::sqrt(1.0 - cfg::wgs84_e2 * (s * s));
}

// Radians, radians, metres -> ECEF metres (closed form).
inline Vec3 geodetic_to_ecef(double lat, double lon, double h) {
  const double N = wgs84_N(lat);
  return vec3((N + h) * std::cos(lat) * std::cos(lon), (N + h) * std::cos(lat) * std::sin(lon),
              (N * (1.0 - cfg::wgs84_e2) + h) * std::sin(lat));
}

// Bowring's method iterated to convergence (max 5 iterations, tol 1e-14); height via the pole-stable formula.
inline void ecef_to_geodetic(const Vec3& ecef, double& lat, double& lon, double& h) {
  const double X = ecef[0], Y = ecef[1], Z = ecef[2];
  const double p = std::hypot(X, Y);
  lon = std::atan2(Y, X);
  double beta = std::atan2(cfg::wgs84_a * Z, cfg::wgs84_b * p);
  lat = 0.0;
  for (int it = 0; it < 5; ++it) {
    const double sb = std::sin(beta), cb = std::cos(beta);
    const double lat_new = std::atan2(Z + cfg::wgs84_ep2 * cfg::wgs84_b * (sb * sb * sb),
                                      p - cfg::wgs84_e2 * cfg::wgs84_a * (cb * cb * cb));
    const bool done = std::fabs(lat_new - lat) < 1e-14;
    lat = lat_new;
    beta = std::atan2((1.0 - cfg::wgs84_f) * std::sin(lat), std::cos(lat));
    if (done) break;
  }
  const double N = wgs84_N(lat);
  h = p * std::cos(lat) + Z * std::sin(lat) - (cfg::wgs84_a * cfg::wgs84_a) / N;
}

inline Mat3 R_ecef_to_enu(double lat, double lon) {
  const double sl = std::sin(lat), cl = std::cos(lat), so = std::sin(lon), co = std::cos(lon);
  Mat3 R;
  R(0, 0) = -so;
  R(0, 1) = co;
  R(0, 2) = 0.0;
  R(1, 0) = -sl * co;
  R(1, 1) = -sl * so;
  R(1, 2) = cl;
  R(2, 0) = cl * co;
  R(2, 1) = cl * so;
  R(2, 2) = sl;
  return R;
}

inline double wrap_lon_deg(double lon) {
  lon = py_mod(lon + 180.0, 360.0) - 180.0;
  return lon == -180.0 ? 180.0 : lon;
}

// ENU frame anchored at (lat0, lon0, h0) in degrees, degrees, metres.
class LocalTangentPlane {
 public:
  double lat0_deg = 0.0, lon0_deg = 0.0, h0 = 0.0;
  Mat3 R{};
  Vec3 ecef0{};

  LocalTangentPlane() = default;
  LocalTangentPlane(double lat0, double lon0, double h0_m) : lat0_deg(lat0), lon0_deg(lon0), h0(h0_m) {
    const double la = radians(lat0), lo = radians(lon0);
    R = R_ecef_to_enu(la, lo);
    ecef0 = geodetic_to_ecef(la, lo, h0);
  }
  Vec3 to_enu(double lat_deg, double lon_deg, double h) const {
    const Vec3 d = geodetic_to_ecef(radians(lat_deg), radians(lon_deg), h) - ecef0;
    return R * d;  // (ecef - ecef0) @ R.T
  }
  void to_geodetic(const Vec3& enu, double& lat_deg, double& lon_deg, double& h) const {
    const Vec3 ecef = R.T() * enu + ecef0;  // enu @ R + ecef0
    double la, lo;
    ecef_to_geodetic(ecef, la, lo, h);
    lat_deg = degrees(la);
    lon_deg = wrap_lon_deg(degrees(lo));
  }
};

}  // namespace abraxas
