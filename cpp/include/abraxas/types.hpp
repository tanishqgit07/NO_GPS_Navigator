// Fixed-size linear algebra and SO(3) helpers for the Abraxas DR C++ core (PLAYBOOK Milestone 6.1).
//
// Ports abraxas/nav/_so3.py and the rotation conventions of abraxas/frames.py (MATH.md §2):
//   * matrices are row-major (NumPy C order), value-initialised to zero;
//   * quaternions are Hamilton, scalar first [w, x, y, z]; q2dcm(q) maps the rotated frame to the reference frame;
//   * every product is evaluated left to right in index order. Builds must use -ffp-contract=off (no FMA).
// No heap allocation, no exceptions, no third-party code.
#pragma once

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace abraxas {

// Status codes instead of exceptions (nothing may throw across the JNI boundary).
enum class Status : int { Ok = 0, Rejected = 1, NotSPD = 2, BadInput = 3, NotReady = 4, Overflow = 5 };

template <std::size_t R, std::size_t C>
struct Mat {
  static constexpr std::size_t rows = R;
  static constexpr std::size_t cols = C;
  std::array<double, R * C> a{};

  double& operator()(std::size_t i, std::size_t j) { return a[i * C + j]; }
  const double& operator()(std::size_t i, std::size_t j) const { return a[i * C + j]; }
  double& operator[](std::size_t i) { return a[i]; }
  const double& operator[](std::size_t i) const { return a[i]; }

  static Mat zeros() { return Mat{}; }
  static Mat identity() {
    static_assert(R == C, "identity needs a square matrix");
    Mat m{};
    for (std::size_t i = 0; i < R; ++i) m(i, i) = 1.0;
    return m;
  }
  static Mat filled(double v) {
    Mat m{};
    m.a.fill(v);
    return m;
  }
  Mat<C, R> T() const {
    Mat<C, R> t{};
    for (std::size_t i = 0; i < R; ++i)
      for (std::size_t j = 0; j < C; ++j) t(j, i) = (*this)(i, j);
    return t;
  }
  template <std::size_t BR, std::size_t BC>
  Mat<BR, BC> block(std::size_t i0, std::size_t j0) const {
    Mat<BR, BC> b{};
    for (std::size_t i = 0; i < BR; ++i)
      for (std::size_t j = 0; j < BC; ++j) b(i, j) = (*this)(i0 + i, j0 + j);
    return b;
  }
  template <std::size_t BR, std::size_t BC>
  void set_block(std::size_t i0, std::size_t j0, const Mat<BR, BC>& b) {
    for (std::size_t i = 0; i < BR; ++i)
      for (std::size_t j = 0; j < BC; ++j) (*this)(i0 + i, j0 + j) = b(i, j);
  }
};

using Vec3 = Mat<3, 1>;
using Mat3 = Mat<3, 3>;

template <std::size_t R, std::size_t C>
inline Mat<R, C> operator+(const Mat<R, C>& x, const Mat<R, C>& y) {
  Mat<R, C> r;
  for (std::size_t i = 0; i < R * C; ++i) r.a[i] = x.a[i] + y.a[i];
  return r;
}
template <std::size_t R, std::size_t C>
inline Mat<R, C> operator-(const Mat<R, C>& x, const Mat<R, C>& y) {
  Mat<R, C> r;
  for (std::size_t i = 0; i < R * C; ++i) r.a[i] = x.a[i] - y.a[i];
  return r;
}
template <std::size_t R, std::size_t C>
inline Mat<R, C> operator-(const Mat<R, C>& x) {
  Mat<R, C> r;
  for (std::size_t i = 0; i < R * C; ++i) r.a[i] = -x.a[i];
  return r;
}
template <std::size_t R, std::size_t C>
inline Mat<R, C> operator*(double s, const Mat<R, C>& x) {
  Mat<R, C> r;
  for (std::size_t i = 0; i < R * C; ++i) r.a[i] = s * x.a[i];
  return r;
}
template <std::size_t R, std::size_t C>
inline Mat<R, C> operator*(const Mat<R, C>& x, double s) {
  Mat<R, C> r;
  for (std::size_t i = 0; i < R * C; ++i) r.a[i] = x.a[i] * s;
  return r;
}
// Matrix product, inner index ascending: r_ij = ((x_i0 y_0j + x_i1 y_1j) + x_i2 y_2j) + ...
template <std::size_t R, std::size_t K, std::size_t C>
inline Mat<R, C> operator*(const Mat<R, K>& x, const Mat<K, C>& y) {
  Mat<R, C> r;
  for (std::size_t i = 0; i < R; ++i)
    for (std::size_t j = 0; j < C; ++j) {
      double s = x(i, 0) * y(0, j);
      for (std::size_t k = 1; k < K; ++k) s += x(i, k) * y(k, j);
      r(i, j) = s;
    }
  return r;
}
// x * y^T without forming the transpose.
template <std::size_t R, std::size_t K, std::size_t C>
inline Mat<R, C> mul_bt(const Mat<R, K>& x, const Mat<C, K>& y) {
  Mat<R, C> r;
  for (std::size_t i = 0; i < R; ++i)
    for (std::size_t j = 0; j < C; ++j) {
      double s = x(i, 0) * y(j, 0);
      for (std::size_t k = 1; k < K; ++k) s += x(i, k) * y(j, k);
      r(i, j) = s;
    }
  return r;
}
template <std::size_t N>
inline void symmetrize(Mat<N, N>& P) {  // P <- 0.5 (P + P^T)
  Mat<N, N> s;
  for (std::size_t i = 0; i < N; ++i)
    for (std::size_t j = 0; j < N; ++j) s(i, j) = 0.5 * (P(i, j) + P(j, i));
  P = s;
}

inline Vec3 vec3(double x, double y, double z) {
  Vec3 v;
  v[0] = x;
  v[1] = y;
  v[2] = z;
  return v;
}
inline double dot3(const Vec3& u, const Vec3& v) { return u[0] * v[0] + u[1] * v[1] + u[2] * v[2]; }
inline double norm3(const Vec3& v) { return std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]); }
inline Vec3 cross3(const Vec3& a, const Vec3& b) {
  return vec3(a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]);
}
inline Mat3 skew3(const Vec3& v) {
  Mat3 m;
  m(0, 1) = -v[2];
  m(0, 2) = v[1];
  m(1, 0) = v[2];
  m(1, 2) = -v[0];
  m(2, 0) = -v[1];
  m(2, 1) = v[0];
  return m;
}
inline Mat3 diag3(double a, double b, double c) {
  Mat3 m;
  m(0, 0) = a;
  m(1, 1) = b;
  m(2, 2) = c;
  return m;
}
inline Vec3 row3(const Mat3& m, std::size_t i) { return vec3(m(i, 0), m(i, 1), m(i, 2)); }
inline bool all_finite3(const Vec3& v) { return std::isfinite(v[0]) && std::isfinite(v[1]) && std::isfinite(v[2]); }

// ------------------------------------------------------------------------------------------- quaternions
struct Quat {
  double w = 1.0, x = 0.0, y = 0.0, z = 0.0;
};

inline constexpr double kSmallAngle = 1e-8;  // _so3.SMALL / frames._SMALL

inline Quat qmul(const Quat& p, const Quat& q) {
  return Quat{p.w * q.w - p.x * q.x - p.y * q.y - p.z * q.z, p.w * q.x + p.x * q.w + p.y * q.z - p.z * q.y,
              p.w * q.y - p.x * q.z + p.y * q.w + p.z * q.x, p.w * q.z + p.x * q.y - p.y * q.x + p.z * q.w};
}
inline Quat qconj(const Quat& q) { return Quat{q.w, -q.x, -q.y, -q.z}; }
inline Quat qnormalize(const Quat& q) {
  const double n = std::sqrt(q.w * q.w + q.x * q.x + q.y * q.y + q.z * q.z);
  return Quat{q.w / n, q.x / n, q.y / n, q.z / n};
}
// _so3.qexp: rotation vector -> unit quaternion with the small-angle Taylor branch below kSmallAngle.
inline Quat qexp(const Vec3& phi) {
  const double x = phi[0], y = phi[1], z = phi[2];
  const double th2 = x * x + y * y + z * z;
  const double th = std::sqrt(th2);
  double w, k;
  if (th < kSmallAngle) {
    w = 1.0 - th2 / 8.0;
    k = 0.5 - th2 / 48.0;
  } else {
    w = std::cos(0.5 * th);
    k = std::sin(0.5 * th) / th;
  }
  return Quat{w, k * x, k * y, k * z};
}
// frames.quat_log: unit quaternion -> rotation vector (shortest rotation).
inline Vec3 qlog(Quat q) {
  if (q.w < 0) q = Quat{-q.w, -q.x, -q.y, -q.z};
  const double s = std::sqrt(q.x * q.x + q.y * q.y + q.z * q.z);
  double k;
  if (s < kSmallAngle) {
    k = 2.0 / q.w * (1.0 - s * s / (3.0 * q.w * q.w));
  } else {
    k = 2.0 * std::atan2(s, q.w) / s;
  }
  return vec3(k * q.x, k * q.y, k * q.z);
}
inline Mat3 q2dcm(const Quat& q) {
  const double w = q.w, x = q.x, y = q.y, z = q.z;
  Mat3 m;
  m(0, 0) = 1 - 2 * (y * y + z * z);
  m(0, 1) = 2 * (x * y - w * z);
  m(0, 2) = 2 * (x * z + w * y);
  m(1, 0) = 2 * (x * y + w * z);
  m(1, 1) = 1 - 2 * (x * x + z * z);
  m(1, 2) = 2 * (y * z - w * x);
  m(2, 0) = 2 * (x * z - w * y);
  m(2, 1) = 2 * (y * z + w * x);
  m(2, 2) = 1 - 2 * (x * x + y * y);
  return m;
}
// frames._dcm_to_quat_single: Shepperd's method, canonical w >= 0.
inline Quat dcm2q(const Mat3& C) {
  const double tr = C(0, 0) + C(1, 1) + C(2, 2);
  const double cands[4] = {tr, C(0, 0), C(1, 1), C(2, 2)};
  int i = 0;
  for (int k = 1; k < 4; ++k)
    if (cands[k] > cands[i]) i = k;  // np.argmax: first maximum
  Quat q;
  if (i == 0) {
    const double w = 0.5 * std::sqrt(1.0 + tr);
    q = Quat{w, (C(2, 1) - C(1, 2)) / (4 * w), (C(0, 2) - C(2, 0)) / (4 * w), (C(1, 0) - C(0, 1)) / (4 * w)};
  } else if (i == 1) {
    const double x = 0.5 * std::sqrt(1.0 + 2 * C(0, 0) - tr);
    q = Quat{(C(2, 1) - C(1, 2)) / (4 * x), x, (C(0, 1) + C(1, 0)) / (4 * x), (C(0, 2) + C(2, 0)) / (4 * x)};
  } else if (i == 2) {
    const double y = 0.5 * std::sqrt(1.0 + 2 * C(1, 1) - tr);
    q = Quat{(C(0, 2) - C(2, 0)) / (4 * y), (C(0, 1) + C(1, 0)) / (4 * y), y, (C(1, 2) + C(2, 1)) / (4 * y)};
  } else {
    const double z = 0.5 * std::sqrt(1.0 + 2 * C(2, 2) - tr);
    q = Quat{(C(1, 0) - C(0, 1)) / (4 * z), (C(0, 2) + C(2, 0)) / (4 * z), (C(1, 2) + C(2, 1)) / (4 * z), z};
  }
  return q.w >= 0 ? q : Quat{-q.w, -q.x, -q.y, -q.z};
}
// frames.rotation_angle: angle [rad] of C1^T C2.
inline double rotation_angle(const Mat3& C1, const Mat3& C2) { return norm3(qlog(dcm2q(C1.T() * C2))); }

// Nearest rotation (orthogonal polar factor) of a 3x3 matrix by Newton's iteration X <- (X + X^-T)/2.
// Equals mount.nearest_rotation (SVD) for det(M) > 0, which holds for every caller (rows x, z × x, z).
inline Status nearest_rotation(const Mat3& M, Mat3& out) {
  Mat3 X = M;
  for (int it = 0; it < 30; ++it) {
    const double det = X(0, 0) * (X(1, 1) * X(2, 2) - X(1, 2) * X(2, 1)) -
                       X(0, 1) * (X(1, 0) * X(2, 2) - X(1, 2) * X(2, 0)) +
                       X(0, 2) * (X(1, 0) * X(2, 1) - X(1, 1) * X(2, 0));
    if (!(det > 0.0) || !std::isfinite(det)) return Status::BadInput;
    // inverse transpose = cofactor matrix / det
    Mat3 cof;
    cof(0, 0) = X(1, 1) * X(2, 2) - X(1, 2) * X(2, 1);
    cof(0, 1) = X(1, 2) * X(2, 0) - X(1, 0) * X(2, 2);
    cof(0, 2) = X(1, 0) * X(2, 1) - X(1, 1) * X(2, 0);
    cof(1, 0) = X(0, 2) * X(2, 1) - X(0, 1) * X(2, 2);
    cof(1, 1) = X(0, 0) * X(2, 2) - X(0, 2) * X(2, 0);
    cof(1, 2) = X(0, 1) * X(2, 0) - X(0, 0) * X(2, 1);
    cof(2, 0) = X(0, 1) * X(1, 2) - X(0, 2) * X(1, 1);
    cof(2, 1) = X(0, 2) * X(1, 0) - X(0, 0) * X(1, 2);
    cof(2, 2) = X(0, 0) * X(1, 1) - X(0, 1) * X(1, 0);
    double change = 0.0;
    Mat3 Y;
    for (std::size_t k = 0; k < 9; ++k) {
      Y.a[k] = 0.5 * (X.a[k] + cof.a[k] / det);
      change = std::fmax(change, std::fabs(Y.a[k] - X.a[k]));
    }
    X = Y;
    if (change < 1e-15) break;
  }
  out = X;
  return Status::Ok;
}

// ------------------------------------------------------------------------------------------- solves
// Cholesky factor S = L L^T for small SPD matrices (every measurement here has m <= 3).
template <std::size_t M>
inline Status cholesky(const Mat<M, M>& S, Mat<M, M>& L) {
  static_assert(M >= 1 && M <= 3, "measurement dimension must be 1..3");
  L = Mat<M, M>{};
  for (std::size_t j = 0; j < M; ++j) {
    double d = S(j, j);
    for (std::size_t k = 0; k < j; ++k) d -= L(j, k) * L(j, k);
    if (!(d > 0.0) || !std::isfinite(d)) return Status::NotSPD;
    const double ljj = std::sqrt(d);
    L(j, j) = ljj;
    for (std::size_t i = j + 1; i < M; ++i) {
      double s = S(i, j);
      for (std::size_t k = 0; k < j; ++k) s -= L(i, k) * L(j, k);
      L(i, j) = s / ljj;
    }
  }
  return Status::Ok;
}
// Solve L y = b (forward substitution), column by column.
template <std::size_t M, std::size_t C>
inline Mat<M, C> solve_lower(const Mat<M, M>& L, const Mat<M, C>& b) {
  Mat<M, C> y;
  for (std::size_t c = 0; c < C; ++c)
    for (std::size_t i = 0; i < M; ++i) {
      double s = b(i, c);
      for (std::size_t k = 0; k < i; ++k) s -= L(i, k) * y(k, c);
      y(i, c) = s / L(i, i);
    }
  return y;
}
// Solve L^T x = y (back substitution).
template <std::size_t M, std::size_t C>
inline Mat<M, C> solve_upper_t(const Mat<M, M>& L, const Mat<M, C>& y) {
  Mat<M, C> x;
  for (std::size_t c = 0; c < C; ++c)
    for (std::size_t ii = M; ii-- > 0;) {
      double s = y(ii, c);
      for (std::size_t k = ii + 1; k < M; ++k) s -= L(k, ii) * x(k, c);
      x(ii, c) = s / L(ii, ii);
    }
  return x;
}
// Solve S x = b for SPD S (Cholesky); NotSPD if S is not positive definite.
template <std::size_t M, std::size_t C>
inline Status spd_solve(const Mat<M, M>& S, const Mat<M, C>& b, Mat<M, C>& x) {
  Mat<M, M> L;
  const Status st = cholesky(S, L);
  if (st != Status::Ok) return st;
  x = solve_upper_t(L, solve_lower(L, b));
  return Status::Ok;
}

// ------------------------------------------------------------------------------------------- NumPy sums
// numpy.add.reduce over a contiguous 1-D float64 array (pairwise summation with an 8-way unrolled block),
// reproduced exactly so that np.sum / np.mean / np.std of a window give bit-identical results.
inline double np_pairwise_sum(const double* a, std::size_t n) {
  if (n < 8) {
    double res = 0.0;
    for (std::size_t i = 0; i < n; ++i) res += a[i];
    return res;
  }
  if (n <= 128) {
    double r[8];
    for (int j = 0; j < 8; ++j) r[j] = a[j];
    std::size_t i = 8;
    for (; i < n - (n % 8); i += 8)
      for (int j = 0; j < 8; ++j) r[j] += a[i + j];
    double res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
    for (; i < n; ++i) res += a[i];
    return res;
  }
  std::size_t n2 = n / 2;
  n2 -= n2 % 8;
  return np_pairwise_sum(a, n2) + np_pairwise_sum(a + n2, n - n2);
}

inline double pymax(double a, double b) { return b > a ? b : a; }  // Python max(a, b) (NaN semantics too)
inline double pymin(double a, double b) { return b < a ? b : a; }  // Python min(a, b)

// Python float modulo (result has the sign of the divisor), e.g. heading % 360.
inline double py_mod(double x, double m) {
  double r = std::fmod(x, m);
  if (r != 0.0) {
    if ((m < 0) != (r < 0)) r += m;
  } else {
    r = std::copysign(0.0, m);
  }
  return r;
}

inline constexpr double kPi = 3.141592653589793;  // math.pi / NPY_PI
inline double radians(double deg) { return deg * (kPi / 180.0); }
inline double degrees(double rad) { return rad * (180.0 / kPi); }

}  // namespace abraxas
