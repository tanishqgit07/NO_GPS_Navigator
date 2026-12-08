// Strictly causal multi-scale IMU features for the speed model (port of abraxas/ml/features.py, FEATURE_VERSION
// "2", MATH.md §10). Fixed-capacity ring buffer, no allocation per sample.
//
// Exactness. Statistics (mean, std, min, max, jerk, jitter) use the NumPy pairwise summation order and the linear
// interpolation is numpy.interp's formula, so they reproduce NumPy bit for bit. The spectrum cannot: NumPy removes
// the line with a dense projector (BLAS) and transforms with pocketfft, here the line is removed with the equivalent
// closed form and the transform is a direct real DFT on an exact twiddle table. Band powers, centroid and peak ratios
// therefore differ by rounding (measured in tests/golden/ml, documented in MATH.md §12); the arg-max frequencies
// match unless two bins are equal to ~1e-13.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>

#include "abraxas/ml_constants.hpp"
#include "abraxas/types.hpp"

namespace abraxas {

inline constexpr int kNFeatures = mlc::n_features;

// Causal navigator state at the feature time (abraxas.ml.features.Context).
struct MlContext {
  double t_since_gnss_loss_s = mlc::t_since_loss_cap_s;
  double last_gnss_speed_mps = NAN;
  bool zupt_active = false;
  bool has_C_db = false;
  Mat3 C_db{};
  bool mount_ok = false;
};

// NumPy population std of a contiguous array (mean, then the mean of squared deviations; pairwise sums).
inline double np_std(const double* x, std::size_t n, double* scratch) {
  const double nd = static_cast<double>(n);
  const double m = np_pairwise_sum(x, n) / nd;
  for (std::size_t i = 0; i < n; ++i) {
    const double d = x[i] - m;
    scratch[i] = d * d;
  }
  return std::sqrt(np_pairwise_sum(scratch, n) / nd);
}

// numpy.interp(x, xp, fp) for increasing xp with the default left/right values.
inline double np_interp(double x, const double* xp, const double* fp, std::size_t n) {
  if (x < xp[0]) return fp[0];
  if (x > xp[n - 1]) return fp[n - 1];
  if (x == xp[n - 1]) return fp[n - 1];
  std::size_t lo = 0, hi = n - 1;  // xp[lo] <= x < xp[hi]
  while (hi - lo > 1) {
    const std::size_t mid = (lo + hi) / 2;
    if (xp[mid] <= x) {
      lo = mid;
    } else {
      hi = mid;
    }
  }
  if (xp[lo] == x) return fp[lo];
  const double slope = (fp[lo + 1] - fp[lo]) / (xp[lo + 1] - xp[lo]);
  return slope * (x - xp[lo]) + fp[lo];
}

// Hann window, line detrend, real DFT power and band bookkeeping for an N-point window (features._Spectrum).
template <std::size_t N>
class MlSpectrum {
 public:
  static constexpr std::size_t kBins = N / 2 + 1;
  static constexpr int kBands = 6;
  static constexpr int kPeakBands = 3;
  double freqs[kBins] = {};

  explicit MlSpectrum(double fs) {
    static_assert(N >= 4, "spectrum window too short");
    for (std::size_t i = 0; i < N; ++i) {  // numpy.hanning: 0.5 + 0.5 cos(pi n / (M - 1)), n = 1-M, 3-M, ..., M-1
      const double n = static_cast<double>(2 * static_cast<long>(i) + 1 - static_cast<long>(N));
      win_[i] = 0.5 + 0.5 * std::cos(kPi * n / static_cast<double>(N - 1));
      cos_[i] = std::cos(2.0 * kPi * static_cast<double>(i) / static_cast<double>(N));
      sin_[i] = std::sin(2.0 * kPi * static_cast<double>(i) / static_cast<double>(N));
    }
    const double val = 1.0 / (static_cast<double>(N) * (1.0 / fs));  // numpy.fft.rfftfreq
    for (std::size_t k = 0; k < kBins; ++k) freqs[k] = static_cast<double>(k) * val;
    const double nyq = fs / 2.0;
    for (int b = 0; b < kBands; ++b) {
      const double lo = mlc::bands_hz[b][0], hi = mlc::bands_hz[b][1];
      for (std::size_t k = 0; k < kBins; ++k) {
        bool m = freqs[k] >= lo && freqs[k] < hi;
        if (hi >= nyq) m = m || freqs[k] >= lo;
        mask_[b][k] = k != 0 && m;  // the DC bin carries no vibration information after detrending
      }
    }
    for (int b = 0; b < kPeakBands; ++b) {
      const double lo = mlc::peak_bands_hz[b][0], hi = mlc::peak_bands_hz[b][1];
      npk_[b] = 0;
      for (std::size_t k = 0; k < kBins; ++k) {
        const bool m = hi < nyq ? (freqs[k] >= lo && freqs[k] < hi) : freqs[k] >= lo;
        if (m) pk_idx_[b][npk_[b]++] = k;
      }
    }
  }

  // P = |rfft(detrend(x) * hann)|^2 / N with P[0] = 0.
  void power(const double* x, double* P) const {
    double kc[N], y[N];
    const double kmean = static_cast<double>(N - 1) / 2.0;
    for (std::size_t i = 0; i < N; ++i) kc[i] = static_cast<double>(i) - kmean;
    const double xm = np_pairwise_sum(x, N) / static_cast<double>(N);
    double skx[N], skk[N];
    for (std::size_t i = 0; i < N; ++i) {
      skx[i] = kc[i] * x[i];
      skk[i] = kc[i] * kc[i];
    }
    const double slope = np_pairwise_sum(skx, N) / np_pairwise_sum(skk, N);
    for (std::size_t i = 0; i < N; ++i) y[i] = (x[i] - xm - slope * kc[i]) * win_[i];
    for (std::size_t k = 0; k < kBins; ++k) {
      double re = 0.0, im = 0.0;
      std::size_t j = 0;  // (k * n) mod N, kept incrementally
      for (std::size_t n = 0; n < N; ++n) {
        re += y[n] * cos_[j];
        im -= y[n] * sin_[j];
        j += k;
        if (j >= N) j -= N;
      }
      P[k] = (re * re + im * im) / static_cast<double>(N);
    }
    P[0] = 0.0;
  }

  // Band powers, dominant frequency and spectral centroid (features._Spectrum.__call__): 8 values.
  void bands(const double* P, double* out) const {
    double tmp[kBins];
    for (int b = 0; b < kBands; ++b) {
      std::size_t m = 0;
      for (std::size_t k = 0; k < kBins; ++k)
        if (mask_[b][k]) tmp[m++] = P[k];
      out[b] = np_pairwise_sum(tmp, m);
    }
    const double tot = np_pairwise_sum(P, kBins);
    if (tot <= 1e-20) {
      out[kBands] = 0.0;
      out[kBands + 1] = 0.0;
      return;
    }
    std::size_t am = 0;
    for (std::size_t k = 1; k < kBins; ++k)
      if (P[k] > P[am]) am = k;
    for (std::size_t k = 0; k < kBins; ++k) tmp[k] = freqs[k] * P[k];
    out[kBands] = freqs[am];
    out[kBands + 1] = np_pairwise_sum(tmp, kBins) / tot;
  }

  // Per peak sub-band: log-parabola-interpolated peak frequency and peak-to-median power ratio: 6 values.
  void peaks(const double* P, double* out) const {
    const double df = freqs[1] - freqs[0];
    for (int b = 0; b < kPeakBands; ++b) {
      const std::size_t n = npk_[b];
      double pb[kBins] = {};
      std::size_t j = 0;
      for (std::size_t i = 0; i < n; ++i) {
        pb[i] = P[pk_idx_[b][i]];
        if (pb[i] > pb[j]) j = i;
      }
      const double pj = pb[j];
      std::sort(pb, pb + n);  // numpy.median
      const double med = (n % 2 == 1) ? pb[n / 2] : (pb[n / 2 - 1] + pb[n / 2]) / 2.0;
      if (pj <= 1e-20) {
        out[2 * b] = 0.0;
        out[2 * b + 1] = 0.0;
        continue;
      }
      const std::size_t i = pk_idx_[b][j];
      double d = 0.0;
      if (0 < i && i < kBins - 1 && P[i - 1] > 0 && P[i + 1] > 0) {
        const double a = std::log(P[i - 1]), bb = std::log(P[i]), c = std::log(P[i + 1]);
        const double den = a - 2 * bb + c;
        if (den < 0) d = std::min(std::max(0.5 * (a - c) / den, -0.5), 0.5);
      }
      out[2 * b] = freqs[i] + d * df;
      out[2 * b + 1] = med > 1e-20 ? pj / med : 0.0;
    }
  }

 private:
  double win_[N] = {};
  double cos_[N] = {};
  double sin_[N] = {};
  bool mask_[kBands][kBins] = {};
  std::size_t pk_idx_[kPeakBands][kBins] = {};
  std::size_t npk_[kPeakBands] = {};
};

// Ring-buffered streaming extractor at the nominal 100 Hz (the rate the model was trained at).
class MlFeatureExtractor {
 public:
  static constexpr std::size_t kNLong = 200;            // round(max(WINDOWS_S) * fs)
  static constexpr std::size_t kCap = kNLong + 1;       // the jerk of the first sample needs its predecessor
  static constexpr std::size_t kNSpec0 = 100, kNSpec1 = 200;
  static constexpr std::size_t kNBody = 100;
  double fs = mlc::fs_nominal;

  MlFeatureExtractor() : spec0_(mlc::fs_nominal), spec1_(mlc::fs_nominal) {}

  long n_pushed() const { return n_; }
  double t_last() const { return n_ ? t_[static_cast<std::size_t>((n_ - 1) % kCap)] : NAN; }

  void push(double t, const Vec3& f, const Vec3& w) {
    if (n_ == 0) t_first_ = t;
    const std::size_t i = static_cast<std::size_t>(n_ % static_cast<long>(kCap));
    t_[i] = t;
    f_[i] = f;
    w_[i] = w;
    ++n_;
  }

  bool ready() const { return n_ >= static_cast<long>(kCap) && t_last() - t_first_ >= mlc::windows_s[2] - 1e-9; }

  // The feature row ending at the latest sample; returns false (row untouched) before the window is full.
  bool compute(const MlContext& ctx, double* row) {
    if (!ready()) return false;
    double t[kCap];
    Vec3 f[kCap], w[kCap];
    for (std::size_t i = 0; i < kCap; ++i) {
      const std::size_t j = static_cast<std::size_t>((n_ - static_cast<long>(kCap) + static_cast<long>(i)) %
                                                      static_cast<long>(kCap));
      t[i] = t_[j];
      f[i] = f_[j];
      w[i] = w_[j];
    }
    // _uniform: the nominal grid ending at t[-1]; interpolate only if the timestamps jitter
    double dts[kCap - 1];
    for (std::size_t i = 0; i + 1 < kCap; ++i) dts[i] = t[i + 1] - t[i];
    const double jitter_ms = np_std(dts, kCap - 1, scratch_) * 1e3;
    double grid[kCap];
    double dev = 0.0;
    for (std::size_t i = 0; i < kCap; ++i) {
      grid[i] = t[kCap - 1] - static_cast<double>(kCap - 1 - i) / fs;
      dev = std::fmax(dev, std::fabs(t[i] - grid[i]));
    }
    if (!(dev <= mlc::uniform_tol_s)) {
      double col[kCap], out[kCap];
      for (int a = 0; a < 3; ++a) {
        for (int s = 0; s < 2; ++s) {
          Vec3* src = s == 0 ? f : w;
          for (std::size_t i = 0; i < kCap; ++i) col[i] = src[i][a];
          for (std::size_t i = 0; i < kCap; ++i) out[i] = np_interp(grid[i], t, col, kCap);
          for (std::size_t i = 0; i < kCap; ++i) src[i][a] = out[i];
        }
      }
    }
    double fn[kCap], wn[kCap], jerk[kCap - 1];
    for (std::size_t i = 0; i < kCap; ++i) {
      fn[i] = std::sqrt((f[i][0] * f[i][0] + f[i][1] * f[i][1]) + f[i][2] * f[i][2]);
      wn[i] = std::sqrt((w[i][0] * w[i][0] + w[i][1] * w[i][1]) + w[i][2] * w[i][2]);
    }
    for (std::size_t i = 0; i + 1 < kCap; ++i) jerk[i] = (fn[i + 1] - fn[i]) * fs;
    int k = 0;
    for (int wi = 0; wi < 3; ++wi) {
      const std::size_t m = static_cast<std::size_t>(std::nearbyint(mlc::windows_s[wi] * fs));
      stats(fn + kCap - m, m, row + k);
      k += 5;
      stats(wn + kCap - m, m, row + k);
      k += 5;
      const double* j = jerk + (kCap - 1) - m;
      row[k++] = np_std(j, m, scratch_);
      for (std::size_t i = 0; i < m; ++i) scratch_[i] = j[i] * j[i];
      row[k++] = std::sqrt(np_pairwise_sum(scratch_, m) / static_cast<double>(m));
    }
    double P0[MlSpectrum<kNSpec0>::kBins], P1[MlSpectrum<kNSpec1>::kBins];
    spec0_.power(fn + kCap - kNSpec0, P0);
    spec0_.bands(P0, row + k);
    k += 8;
    spec1_.power(fn + kCap - kNSpec1, P1);
    spec1_.bands(P1, row + k);
    k += 8;
    spec1_.peaks(P1, row + k);  // PEAK_WINDOW_S = 2 s
    k += 6;
    if (ctx.mount_ok && ctx.has_C_db) {
      double fbx[kNBody], fby[kNBody], fbz[kNBody], wbz[kNBody];
      const Mat3& C = ctx.C_db;
      for (std::size_t i = 0; i < kNBody; ++i) {
        const Vec3& fi = f[kCap - kNBody + i];
        const Vec3& wi = w[kCap - kNBody + i];
        fbx[i] = (fi[0] * C(0, 0) + fi[1] * C(0, 1)) + fi[2] * C(0, 2);
        fby[i] = (fi[0] * C(1, 0) + fi[1] * C(1, 1)) + fi[2] * C(1, 2);
        fbz[i] = (fi[0] * C(2, 0) + fi[1] * C(2, 1)) + fi[2] * C(2, 2);
        wbz[i] = (wi[0] * C(2, 0) + wi[1] * C(2, 1)) + wi[2] * C(2, 2);
      }
      const double nb = static_cast<double>(kNBody);
      row[k++] = np_pairwise_sum(fbx, kNBody) / nb;
      row[k++] = np_pairwise_sum(fby, kNBody) / nb;
      row[k++] = np_pairwise_sum(wbz, kNBody) / nb;
      row[k++] = np_std(fbz, kNBody, scratch_);
      row[k++] = 1.0;
    } else {
      for (int i = 0; i < 4; ++i) row[k++] = NAN;
      row[k++] = 0.0;
    }
    const double ts = ctx.t_since_gnss_loss_s;
    row[k++] = std::min(std::max(ts, 0.0), mlc::t_since_loss_cap_s);  // numpy.clip
    row[k++] = ctx.last_gnss_speed_mps;
    row[k++] = ctx.zupt_active ? 1.0 : 0.0;
    row[k++] = jitter_ms;
    return k == kNFeatures;
  }

 private:
  double t_[kCap] = {};
  Vec3 f_[kCap];
  Vec3 w_[kCap];
  long n_ = 0;
  double t_first_ = NAN;
  double scratch_[kCap] = {};
  MlSpectrum<kNSpec0> spec0_;
  MlSpectrum<kNSpec1> spec1_;

  void stats(const double* x, std::size_t n, double* out) {
    double lo = x[0], hi = x[0];
    for (std::size_t i = 1; i < n; ++i) {
      lo = std::fmin(lo, x[i]);
      hi = std::fmax(hi, x[i]);
    }
    out[0] = np_pairwise_sum(x, n) / static_cast<double>(n);
    out[1] = np_std(x, n, scratch_);
    out[2] = lo;
    out[3] = hi;
    out[4] = hi - lo;
  }
};

static_assert(MlFeatureExtractor::kNSpec1 == MlFeatureExtractor::kNLong, "peak window = long window");

}  // namespace abraxas
