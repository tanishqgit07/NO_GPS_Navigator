// Shared helpers for the C++ tests: a deterministic test-only generator (the Python RNG rule G2 does not apply to
// C++ test fixtures; seeds are fixed), symmetric PSD checks and random rotations.
#pragma once

#include <cmath>
#include <cstdint>

#include "abraxas/types.hpp"

namespace testutil {

struct Lcg {  // SplitMix64, fixed seed
  std::uint64_t s;
  explicit Lcg(std::uint64_t seed) : s(seed) {}
  std::uint64_t next() {
    std::uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
  }
  double uniform() { return static_cast<double>(next() >> 11) * (1.0 / 9007199254740992.0); }
  double normal() {  // Box-Muller
    double u1 = uniform();
    if (u1 < 1e-300) u1 = 1e-300;
    return std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * uniform());
  }
};

inline abraxas::Quat rand_quat(Lcg& g) {
  abraxas::Quat q{g.normal(), g.normal(), g.normal(), g.normal()};
  q = abraxas::qnormalize(q);
  return q.w >= 0 ? q : abraxas::Quat{-q.w, -q.x, -q.y, -q.z};
}

// Smallest eigenvalue bound via Cholesky of P + eps I: true if P + eps I is positive definite.
template <std::size_t N>
inline bool is_psd(const abraxas::Mat<N, N>& P, double eps) {
  abraxas::Mat<N, N> L{};
  for (std::size_t j = 0; j < N; ++j) {
    double d = P(j, j) + eps;
    for (std::size_t k = 0; k < j; ++k) d -= L(j, k) * L(j, k);
    if (!(d > 0.0)) return false;
    L(j, j) = std::sqrt(d);
    for (std::size_t i = j + 1; i < N; ++i) {
      double s = P(i, j);
      for (std::size_t k = 0; k < j; ++k) s -= L(i, k) * L(j, k);
      L(i, j) = s / L(j, j);
    }
  }
  return true;
}
template <std::size_t N>
inline double asymmetry(const abraxas::Mat<N, N>& P) {
  double m = 0.0;
  for (std::size_t i = 0; i < N; ++i)
    for (std::size_t j = 0; j < N; ++j) m = std::fmax(m, std::fabs(P(i, j) - P(j, i)));
  return m;
}

}  // namespace testutil
