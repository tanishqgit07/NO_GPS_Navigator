// Strapdown INS mechanization (PLAYBOOK 6.2; port of abraxas/nav/ins.py, MATH.md §6).
//
// One step, attitude first so that a_{k+1} uses q_{k+1}:
//   w_bar = (w_k + w_{k+1})/2 - b_g ;  q_{k+1} = normalize(q_k ⊗ Exp(w_bar dt))
//   a_j   = C(q_j)(f_j - b_a) + g_n ;  v_{k+1} = v_k + (a_k + a_{k+1}) dt / 2
//   p_{k+1} = p_k + (v_k + v_{k+1}) dt / 2
#pragma once

#include <cstddef>

#include "abraxas/types.hpp"

namespace abraxas {

struct NominalState {
  Vec3 p{}, v{};
  Quat q{};
  Vec3 ba{}, bg{};
  double t = 0.0;
};

inline Vec3 gravity_n(double g_up) { return vec3(0.0, 0.0, -g_up); }

// ins.ins_step. C0 = q2dcm(x.q); C1 receives the DCM of the new attitude (the next C0).
inline Status ins_step(const NominalState& x, const Vec3& f0, const Vec3& w0, const Vec3& f1, const Vec3& w1,
                       double dt, const Vec3& g, const Mat3& C0, NominalState& out, Mat3& C1) {
  if (!(dt > 0.0)) return Status::BadInput;
  const Vec3 w_bar = 0.5 * (w0 + w1) - x.bg;
  const Quat q1 = qnormalize(qmul(x.q, qexp(w_bar * dt)));
  const Mat3 C1n = q2dcm(q1);
  const Vec3 a0 = C0 * (f0 - x.ba) + g;
  const Vec3 a1 = C1n * (f1 - x.ba) + g;
  const Vec3 v1 = x.v + 0.5 * (a0 + a1) * dt;
  const Vec3 p1 = x.p + 0.5 * (x.v + v1) * dt;
  out.p = p1;
  out.v = v1;
  out.q = q1;
  out.ba = x.ba;
  out.bg = x.bg;
  out.t = x.t + dt;
  C1 = C1n;
  return Status::Ok;
}

// ins.propagate_block: n = len(f) - 1 steps over samples f[0..n], w[0..n] (f[0] = the previous sample).
// Cs[0..n] receives the DCM history (index 0 = start). Same arithmetic as the vectorised Python routine.
inline Status propagate_block(const NominalState& x, const Vec3* f, const Vec3* w, std::size_t n_samples, double dt,
                              const Vec3& g, NominalState& out, Mat3* Cs) {
  if (!(dt > 0.0)) return Status::BadInput;
  if (n_samples < 2) {
    out = x;
    if (Cs) Cs[0] = q2dcm(x.q);
    return Status::Ok;
  }
  const std::size_t n = n_samples - 1;
  double pw = x.q.w, px = x.q.x, py = x.q.y, pz = x.q.z;
  Cs[0] = q2dcm(x.q);
  for (std::size_t k = 0; k < n; ++k) {
    const Vec3 phi = (0.5 * (w[k] + w[k + 1]) - x.bg) * dt;
    const double th2 = phi[0] * phi[0] + phi[1] * phi[1] + phi[2] * phi[2];
    const double th = std::sqrt(th2);
    const bool small = th < kSmallAngle;
    const double safe = small ? 1.0 : th;
    const double dw = small ? 1.0 - th2 / 8.0 : std::cos(0.5 * th);
    const double dk = small ? 0.5 - th2 / 48.0 : std::sin(0.5 * th) / safe;
    const double qw = dw, qx = dk * phi[0], qy = dk * phi[1], qz = dk * phi[2];
    const double a = pw * qw - px * qx - py * qy - pz * qz;
    const double b = pw * qx + px * qw + py * qz - pz * qy;
    const double c = pw * qy - px * qz + py * qw + pz * qx;
    const double d = pw * qz + px * qy - py * qx + pz * qw;
    const double nrm = std::sqrt(a * a + b * b + c * c + d * d);
    pw = a / nrm;
    px = b / nrm;
    py = c / nrm;
    pz = d / nrm;
    Cs[k + 1] = q2dcm(Quat{pw, px, py, pz});
  }
  Vec3 v = x.v, p = x.p;
  Vec3 a_prev = Cs[0] * (f[0] - x.ba) + g;
  for (std::size_t k = 0; k < n; ++k) {
    const Vec3 a_next = Cs[k + 1] * (f[k + 1] - x.ba) + g;
    const Vec3 v_next = v + 0.5 * (a_prev + a_next) * dt;
    p = p + 0.5 * (v + v_next) * dt;
    v = v_next;
    a_prev = a_next;
  }
  out.p = p;
  out.v = v;
  out.q = Quat{pw, px, py, pz};
  out.ba = x.ba;
  out.bg = x.bg;
  out.t = x.t + static_cast<double>(n) * dt;
  return Status::Ok;
}

}  // namespace abraxas
