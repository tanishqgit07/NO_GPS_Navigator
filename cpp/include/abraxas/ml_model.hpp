// Quantile gradient-boosted speed model: the ABXM asset reader and tree inference (port of
// abraxas/ml/model.py NumpyQuantileModel; asset layout in abraxas/ml/asset.py).
//
// Exactness rules shared with Python: non-finite inputs are replaced by the per-feature impute constant, the input is
// rounded to float32 before every threshold comparison (``x32 <= threshold``), and the tree outputs are accumulated
// in stage order as ``raw += lr * value``. Given identical feature rows the predictions are bit-identical.
//
// The reader validates everything it uses (magic, format version, checksum, feature version, feature-name hash,
// sizes, child and feature indices) and refuses the asset otherwise; a refused model means ML off, never a guess.
// Loading allocates (std::vector); inference does not.
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include "abraxas/ml_constants.hpp"
#include "abraxas/types.hpp"

namespace abraxas {

// Codes mirrored in engine.hpp layout::MODEL_* and EngineLayout.kt.
enum class MlModelStatus : int {
  None = 0,            // no model given
  Ok = 1,
  BadFormat = 2,       // truncated, wrong magic / format version, inconsistent sizes or indices
  Checksum = 3,        // FNV-1a trailer mismatch (corrupted asset)
  FeatureVersion = 4,  // model trained for another FEATURE_VERSION
  FeatureNames = 5,    // feature count or names differ from this build's extractor
};

inline const char* ml_model_status_text(MlModelStatus s) {
  switch (s) {
    case MlModelStatus::None: return "no model";
    case MlModelStatus::Ok: return "ok";
    case MlModelStatus::BadFormat: return "bad model asset format";
    case MlModelStatus::Checksum: return "model asset checksum mismatch";
    case MlModelStatus::FeatureVersion: return "model feature version differs from the extractor";
    case MlModelStatus::FeatureNames: return "model feature names differ from the extractor";
    default: return "?";
  }
}

inline std::uint64_t fnv1a64(const std::uint8_t* p, std::size_t n) {
  std::uint64_t h = 0xcbf29ce484222325ULL;
  for (std::size_t i = 0; i < n; ++i) {
    h ^= p[i];
    h *= 0x100000001b3ULL;
  }
  return h;
}

class SpeedModel {
 public:
  struct Trees {
    double init = 0.0, lr = 0.0;
    std::vector<std::int32_t> offsets, left, right, feature;
    std::vector<double> threshold, value;
  };
  std::vector<double> quantiles, impute;
  double cqr_q = 0.0;
  std::string feature_version, manifest_hash;
  std::vector<Trees> models;

  // Parse an ABXM asset; on failure ``out`` is left empty and the reason returned.
  static MlModelStatus parse(const std::uint8_t* data, std::size_t n, SpeedModel& out) {
    out = SpeedModel{};
    if (data == nullptr || n < 16 || std::memcmp(data, "ABXM", 4) != 0) return MlModelStatus::BadFormat;
    std::uint64_t want;
    std::memcpy(&want, data + n - 8, 8);  // little-endian hosts only (x86_64, arm64; checked below)
    if (fnv1a64(data, n - 8) != want) return MlModelStatus::Checksum;
    Reader r{data, n - 8, 4};
    std::uint32_t fmt = 0, nf = 0, nm = 0;
    std::uint64_t names = 0;
    SpeedModel m;
    if (!r.u32(fmt) || fmt != mlc::asset_format_version) return MlModelStatus::BadFormat;
    if (!r.u32(nf) || !r.u64(names) || !r.str(m.feature_version) || !r.u32(nm)) return MlModelStatus::BadFormat;
    if (m.feature_version != mlc::feature_version) return MlModelStatus::FeatureVersion;
    if (nf != static_cast<std::uint32_t>(mlc::n_features) || names != mlc::feature_names_fnv1a)
      return MlModelStatus::FeatureNames;
    if (nm != 3) return MlModelStatus::BadFormat;  // the gate needs exactly the 10/50/90 % quantiles
    if (!r.f64s(m.quantiles, nm) || !r.f64(m.cqr_q) || !r.f64s(m.impute, nf) || !r.str(m.manifest_hash))
      return MlModelStatus::BadFormat;
    for (std::uint32_t i = 0; i < nm; ++i) {
      Trees t;
      std::uint32_t nt = 0, nn = 0;
      if (!r.f64(t.init) || !r.f64(t.lr) || !r.u32(nt) || !r.u32(nn) || nt == 0 || nn == 0)
        return MlModelStatus::BadFormat;
      if (!r.i32s(t.offsets, nt) || !r.i32s(t.left, nn) || !r.i32s(t.right, nn) || !r.i32s(t.feature, nn) ||
          !r.f64s(t.threshold, nn) || !r.f64s(t.value, nn))
        return MlModelStatus::BadFormat;
      if (!valid(t, nf)) return MlModelStatus::BadFormat;
      m.models.push_back(std::move(t));
    }
    if (r.pos != r.n) return MlModelStatus::BadFormat;
    out = std::move(m);
    return MlModelStatus::Ok;
  }

  // Raw per-quantile outputs (model order), as NumpyQuantileModel.predict_raw.
  void predict_raw(const double* x, double* raw) const {
    double x32[mlc::n_features];
    for (int j = 0; j < mlc::n_features; ++j) {
      const double v = std::isfinite(x[j]) ? x[j] : impute[static_cast<std::size_t>(j)];
      x32[j] = static_cast<double>(static_cast<float>(v));
    }
    for (std::size_t i = 0; i < models.size(); ++i) {
      const Trees& t = models[i];
      double acc = t.init;
      for (std::size_t s = 0; s < t.offsets.size(); ++s) {
        std::size_t node = static_cast<std::size_t>(t.offsets[s]);
        while (t.left[node] >= 0)
          node = static_cast<std::size_t>(x32[t.feature[node]] <= t.threshold[node] ? t.left[node] : t.right[node]);
        acc += t.lr * t.value[node];
      }
      raw[i] = acc;
    }
  }

  // Sorted quantiles with the conformal correction on the outer two: [q10 - Q, q50, q90 + Q] (model.interval).
  void interval(const double* x, double* q) const {
    predict_raw(x, q);
    for (int i = 1; i < 3; ++i)  // numpy.sort of three values
      for (int j = i; j > 0 && q[j] < q[j - 1]; --j) {
        const double tmp = q[j];
        q[j] = q[j - 1];
        q[j - 1] = tmp;
      }
    q[0] -= cqr_q;
    q[2] += cqr_q;
  }

  std::size_t n_nodes() const {
    std::size_t n = 0;
    for (const auto& t : models) n += t.left.size();
    return n;
  }

 private:
  struct Reader {
    const std::uint8_t* d;
    std::size_t n, pos;
    bool raw(void* dst, std::size_t k) {
      if (k > n - pos) return false;
      std::memcpy(dst, d + pos, k);
      pos += k;
      return true;
    }
    bool u32(std::uint32_t& v) { return raw(&v, 4); }
    bool u64(std::uint64_t& v) { return raw(&v, 8); }
    bool f64(double& v) { return raw(&v, 8); }
    bool str(std::string& s) {
      std::uint32_t k;
      if (!u32(k) || k > 256 || k > n - pos) return false;
      s.assign(reinterpret_cast<const char*>(d + pos), k);
      pos += k;
      return true;
    }
    bool f64s(std::vector<double>& v, std::uint32_t k) {
      if (static_cast<std::size_t>(k) > (n - pos) / 8) return false;
      v.resize(k);
      return raw(v.data(), 8 * static_cast<std::size_t>(k));
    }
    bool i32s(std::vector<std::int32_t>& v, std::uint32_t k) {
      if (static_cast<std::size_t>(k) > (n - pos) / 4) return false;
      v.resize(k);
      return raw(v.data(), 4 * static_cast<std::size_t>(k));
    }
  };

  // Every internal node has a valid feature and two children after it (so traversal always terminates).
  static bool valid(const Trees& t, std::uint32_t nf) {
    const std::int64_t nn = static_cast<std::int64_t>(t.left.size());
    for (std::size_t s = 0; s < t.offsets.size(); ++s) {
      const std::int64_t o = t.offsets[s];
      if (o < 0 || o >= nn || (s > 0 && o <= t.offsets[s - 1])) return false;
    }
    for (std::int64_t i = 0; i < nn; ++i) {
      const std::int32_t l = t.left[static_cast<std::size_t>(i)], r = t.right[static_cast<std::size_t>(i)];
      if (l < 0 && r < 0) {
        if (!std::isfinite(t.value[static_cast<std::size_t>(i)])) return false;
        continue;
      }
      const std::int32_t f = t.feature[static_cast<std::size_t>(i)];
      if (l <= i || r <= i || l >= nn || r >= nn || f < 0 || static_cast<std::uint32_t>(f) >= nf) return false;
      if (std::isnan(t.threshold[static_cast<std::size_t>(i)])) return false;
    }
    return std::isfinite(t.init) && std::isfinite(t.lr);
  }
};

static_assert(sizeof(double) == 8 && sizeof(float) == 4, "IEEE-754 binary64 / binary32 expected");
#if defined(__BYTE_ORDER__) && defined(__ORDER_LITTLE_ENDIAN__)
static_assert(__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__, "the ABXM reader assumes a little-endian host");
#endif

}  // namespace abraxas
