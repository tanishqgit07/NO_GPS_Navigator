// ML speed stage (rung 3): model asset validation, gate rules, and golden parity against the Python reference in
// tests/golden/ml (written by `python -m abraxas export-golden`): feature rows, model predictions and a full rung-3
// engine run. Measured maxima are printed and written to <build>/ml_parity_report.txt.
#if defined(__GNUC__) && !defined(__clang__)
// GCC 14 -O3 reports a false maybe-uninitialized in StationaryDetector::update once the whole engine is inlined here.
#pragma GCC diagnostic ignored "-Wmaybe-uninitialized"
#endif
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "abraxas/engine.hpp"
#include "abraxas/ml_constants.hpp"
#include "abraxas/ml_features.hpp"
#include "abraxas/ml_gate.hpp"
#include "abraxas/ml_model.hpp"
#include "golden_io.hpp"
#include "harness.hpp"

#ifndef ABRAXAS_GOLDEN_DIR
#error "ABRAXAS_GOLDEN_DIR must be defined"
#endif
#ifndef ABRAXAS_BINARY_DIR
#define ABRAXAS_BINARY_DIR "."
#endif

using namespace abraxas;
using golden::cmp;
using golden::hexd;
using golden::split;
using golden::Stat;

namespace {

std::string gpath(const char* name) { return std::string(ABRAXAS_GOLDEN_DIR) + "/" + name; }
std::string mlpath(const char* name) { return std::string(ABRAXAS_GOLDEN_DIR) + "/ml/" + name; }

std::vector<unsigned char> golden_asset() {
  std::vector<unsigned char> b;
  golden::read_bytes(mlpath("model.abxm"), b);
  return b;
}
void reseal(std::vector<unsigned char>& b) {  // recompute the FNV-1a trailer after a deliberate edit
  const std::uint64_t h = fnv1a64(b.data(), b.size() - 8);
  std::memcpy(b.data() + b.size() - 8, &h, 8);
}

struct Imu {
  std::vector<Vec3> f, w;
};
Imu load_imu() {
  std::vector<std::string> lines;
  golden::read_lines(gpath("imu.csv"), lines);
  Imu m;
  for (const auto& l : lines) {
    const auto c = split(l);
    m.f.push_back(vec3(hexd(c[0]), hexd(c[1]), hexd(c[2])));
    m.w.push_back(vec3(hexd(c[3]), hexd(c[4]), hexd(c[5])));
  }
  return m;
}

FILE* g_report = nullptr;
void report_open(const char* mode) {
  g_report = std::fopen((std::string(ABRAXAS_BINARY_DIR) + "/ml_parity_report.txt").c_str(), mode);
}
void report(const Stat& s) {
  const char* fmt = "  %-30s max|abs| %.3e  max rel %.3e  (n=%ld, exact=%ld, fail=%ld)\n";
  std::printf(fmt, s.name, s.max_abs, s.max_rel, s.n, s.n_exact, s.n_fail);
  if (g_report) std::fprintf(g_report, fmt, s.name, s.max_abs, s.max_rel, s.n, s.n_exact, s.n_fail);
}
void report_line(const char* line) {
  std::printf("%s", line);
  if (g_report) std::fprintf(g_report, "%s", line);
}
void report_close() {
  if (g_report) std::fclose(g_report);
  g_report = nullptr;
}

}  // namespace

TEST(ml_feature_names_hash_matches_generated_constant) {
  std::string joined;
  for (int i = 0; i < mlc::n_features; ++i) {
    if (i) joined += "\n";
    joined += mlc::feature_names[i];
  }
  CHECK(fnv1a64(reinterpret_cast<const std::uint8_t*>(joined.data()), joined.size()) == mlc::feature_names_fnv1a);
  CHECK(std::strcmp(mlc::feature_names[58], "fbx_mean") == 0 && std::strcmp(mlc::feature_names[66], "dt_jitter_ms") == 0);
}

TEST(ml_asset_is_validated_and_mismatches_are_refused) {
  std::vector<unsigned char> b = golden_asset();
  CHECK(b.size() > 1000);
  if (b.size() < 1000) return;
  SpeedModel m;
  CHECK(SpeedModel::parse(b.data(), b.size(), m) == MlModelStatus::Ok);
  CHECK(m.models.size() == 3 && m.impute.size() == static_cast<std::size_t>(mlc::n_features));
  CHECK(m.feature_version == mlc::feature_version);
  // corrupted byte -> checksum
  std::vector<unsigned char> c = b;
  c[c.size() / 2] ^= 0x40;
  CHECK(SpeedModel::parse(c.data(), c.size(), m) == MlModelStatus::Checksum);
  CHECK(m.models.empty());
  // truncated
  CHECK(SpeedModel::parse(b.data(), b.size() - 100, m) != MlModelStatus::Ok);
  CHECK(SpeedModel::parse(b.data(), 10, m) == MlModelStatus::BadFormat);
  CHECK(SpeedModel::parse(nullptr, 0, m) == MlModelStatus::BadFormat);
  // other feature version (string at offset 24: magic, format, n_features, names hash, length)
  c = b;
  CHECK(c[24] == static_cast<unsigned char>(mlc::feature_version[0]));
  c[24] = static_cast<unsigned char>('9');
  reseal(c);
  CHECK(SpeedModel::parse(c.data(), c.size(), m) == MlModelStatus::FeatureVersion);
  // other feature names
  c = b;
  c[12] ^= 0x01;
  reseal(c);
  CHECK(SpeedModel::parse(c.data(), c.size(), m) == MlModelStatus::FeatureNames);
  // other format version
  c = b;
  c[4] = 2;
  reseal(c);
  CHECK(SpeedModel::parse(c.data(), c.size(), m) == MlModelStatus::BadFormat);
  // a child index pointing backwards would loop: refused (first model, first node's left child at the node itself)
  c = b;
  std::size_t pos = 4 + 4 + 4 + 8 + 4 + std::strlen(mlc::feature_version) + 4 + 3 * 8 + 8 + 8 * mlc::n_features;
  std::uint32_t hl;
  std::memcpy(&hl, c.data() + pos, 4);
  pos += 4 + hl + 16;  // manifest hash, init, lr
  std::uint32_t nt;
  std::memcpy(&nt, c.data() + pos, 4);
  pos += 8 + 4 * static_cast<std::size_t>(nt);  // n_trees, n_nodes, offsets -> left[0]
  const std::int32_t self = 0;
  std::memcpy(c.data() + pos, &self, 4);
  reseal(c);
  CHECK(SpeedModel::parse(c.data(), c.size(), m) == MlModelStatus::BadFormat);
}

TEST(ml_gate_rules_mirror_python) {
  MlGate g;
  MlDecision d;
  MlReason r;
  const double ok_q[3] = {9.0, 10.0, 11.0};
  g.decide(ok_q, 0.5, true, d, r);
  CHECK(d == MlDecision::Accept && r == MlReason::Ok);
  g.decide(ok_q, 0.5, false, d, r);
  CHECK(d == MlDecision::Downweight && r == MlReason::Mount);
  g.decide(ok_q, 5.0, true, d, r);  // chi2(0.95, 1) = 3.84 < 5 < 6.63
  CHECK(d == MlDecision::Downweight && r == MlReason::Nis);
  g.decide(ok_q, 7.0, true, d, r);
  CHECK(d == MlDecision::Reject && r == MlReason::Nis);
  const double wide[3] = {5.0, 10.0, 14.5};  // spread 9.5 > 8
  g.decide(wide, 0.1, true, d, r);
  CHECK(d == MlDecision::Reject && r == MlReason::Spread);
  const double mid[3] = {7.0, 10.0, 12.0};  // spread 5 > 4: down-weight beats the NIS down-weight
  g.decide(mid, 5.0, true, d, r);
  CHECK(d == MlDecision::Downweight && r == MlReason::Spread);
  const double bad[3] = {NAN, 10.0, 11.0};
  g.decide(bad, 0.1, true, d, r);
  CHECK(d == MlDecision::Reject && r == MlReason::Nan);
  CHECK(std::fabs(interval_sigma(ok_q, 4.0) - 2.0 / (2.0 * 1.2815515655446004) * 4.0) < 1e-15);
}

// Feature rows: the C++ extractor fed with the same samples (one at a time) and the same context as each Python row.
TEST(ml_features_and_predictions_match_python) {
  const std::string man = golden::text(mlpath("manifest.json"));
  const double rtol = golden::json_num(man, "feature_rel"), atol = golden::json_num(man, "feature_atol");
  const double dt = hexd(golden::json_str(man, "dt"));
  CHECK(rtol > 0 && atol > 0 && dt > 0);
  std::vector<unsigned char> b = golden_asset();
  SpeedModel model;
  CHECK(SpeedModel::parse(b.data(), b.size(), model) == MlModelStatus::Ok);
  const Imu imu = load_imu();
  std::vector<std::string> lines;
  CHECK(golden::read_lines(mlpath("features.csv"), lines));
  std::vector<double> jitter_t;
  std::vector<std::vector<std::string>> rows;
  for (const auto& l : lines) {
    auto c = split(l);
    if (c[0] == "jitter_t") {
      for (std::size_t i = 1; i < c.size(); ++i) jitter_t.push_back(hexd(c[i]));
    } else {
      rows.push_back(c);
    }
  }
  CHECK(!rows.empty() && jitter_t.size() == static_cast<std::size_t>(golden::json_num(man, "jitter_samples")));
  const int NF = kNFeatures;
  const std::size_t ncol = 2 + 4 + 9 + static_cast<std::size_t>(NF) + 6;
  Stat s_stats{"features: |f|,|w|,jerk stats"}, s_spec{"features: band power, fdom, fcent"},
      s_peak{"features: peak freq / ratio"}, s_body{"features: body (mount)"}, s_ctx{"features: context, jitter"},
      s_jit{"features: jittered stream (all)"}, s_raw{"model raw q (Python rows)"},
      s_int{"model interval (Python rows)"}, s_rawc{"model raw q (C++ rows)"};
  MlFeatureExtractor fx[2];
  long pushed[2] = {0, 0};
  for (const auto& c : rows) {
    CHECK(c.size() == ncol);
    if (c.size() != ncol) continue;
    const int seg = std::atoi(c[0].c_str());
    const long k = std::strtol(c[1].c_str(), nullptr, 10);
    MlContext ctx;
    ctx.mount_ok = hexd(c[2]) != 0.0;
    ctx.zupt_active = hexd(c[3]) != 0.0;
    ctx.t_since_gnss_loss_s = hexd(c[4]);
    ctx.last_gnss_speed_mps = hexd(c[5]);
    ctx.has_C_db = true;
    for (int j = 0; j < 9; ++j) ctx.C_db.a[static_cast<std::size_t>(j)] = hexd(c[6 + static_cast<std::size_t>(j)]);
    while (pushed[seg] <= k) {
      const std::size_t i = static_cast<std::size_t>(pushed[seg]);
      const double t = seg == 0 ? static_cast<double>(pushed[seg]) * dt : jitter_t[i];
      fx[seg].push(t, imu.f[i], imu.w[i]);
      ++pushed[seg];
    }
    double x[kNFeatures], py[kNFeatures];
    CHECK(fx[seg].compute(ctx, x));
    for (int j = 0; j < NF; ++j) py[j] = hexd(c[15 + static_cast<std::size_t>(j)]);
    for (int j = 0; j < NF; ++j) {
      Stat& s = seg == 1 ? s_jit : j < 36 ? s_stats : j < 52 ? s_spec : j < 58 ? s_peak : j < 63 ? s_body : s_ctx;
      const double before = static_cast<double>(s.n_fail);
      cmp(s, x[j], py[j], rtol, atol);
      if (static_cast<double>(s.n_fail) > before)
        std::printf("  seg %d k %ld feature %s: c++ %.17g python %.17g\n", seg, k, mlc::feature_names[j], x[j], py[j]);
    }
    // predictions on the Python row must be bit-identical; on the C++ row they agree unless a float32 rounding flips
    double raw[3], q[3], rawc[3];
    model.predict_raw(py, raw);
    model.interval(py, q);
    model.predict_raw(x, rawc);
    for (int j = 0; j < 3; ++j) {
      const std::size_t o = 15 + static_cast<std::size_t>(NF);
      cmp(s_raw, raw[j], hexd(c[o + static_cast<std::size_t>(j)]), 0.0, 0.0);
      cmp(s_int, q[j], hexd(c[o + 3 + static_cast<std::size_t>(j)]), 0.0, 0.0);
      cmp(s_rawc, rawc[j], hexd(c[o + static_cast<std::size_t>(j)]), 0.0, 0.0);
    }
  }
  report_open("wb");
  char buf[160];
  std::snprintf(buf, sizeof buf, "  feature rows: %zu (rtol %.1e, atol %.1e); model: %zu nodes\n", rows.size(), rtol,
                atol, model.n_nodes());
  report_line(buf);
  for (Stat* s : {&s_stats, &s_spec, &s_peak, &s_body, &s_ctx, &s_jit, &s_raw, &s_int, &s_rawc}) {
    report(*s);
    CHECK(s->n > 0 && s->n_fail == 0);
  }
  report_close();
}

namespace {

struct Capture3 {
  struct Rec {
    double t;
    int mode, stationary, nhc, mount_ok, has_output;
  };
  struct Upd {
    double t, nis;
    std::string name;
    int m, accepted;
  };
  std::vector<Rec> records;
  std::vector<std::vector<double>> states;
  std::vector<Upd> updates;
  std::vector<MlRow> ml;
};

void rec_hook(void* ctx, const Engine& eng) {
  Capture3* c = static_cast<Capture3*>(ctx);
  const Navigator& nav = eng.nav;
  c->records.push_back({nav.t, static_cast<int>(nav.mode), nav.det.stationary ? 1 : 0, nav.nhc_applied ? 1 : 0,
                        nav.mount_ok ? 1 : 0, eng.last_record_had_output ? 1 : 0});
  std::vector<double> s(53, NAN);
  std::size_t k = 0;
  s[k++] = nav.t;
  const EngineOutput& o = eng.out;
  if (eng.last_record_had_output) {
    s[k++] = o.lat;
    s[k++] = o.lon;
    s[k++] = o.h;
    for (int i = 0; i < 3; ++i) s[k++] = o.p[i];
    for (int i = 0; i < 3; ++i) s[k++] = o.v[i];
    s[k++] = o.heading_deg;
    s[k++] = o.P_pos(0, 1);
    s[k++] = o.P_pos(0, 2);
    s[k++] = o.P_pos(1, 2);
  } else {
    k += 13;
  }
  if (nav.has_eskf) {
    const Eskf& e = nav.eskf;
    for (int i = 0; i < 3; ++i) s[k++] = e.x.p[i];
    for (int i = 0; i < 3; ++i) s[k++] = e.x.v[i];
    s[k++] = e.x.q.w;
    s[k++] = e.x.q.x;
    s[k++] = e.x.q.y;
    s[k++] = e.x.q.z;
    for (int i = 0; i < 3; ++i) s[k++] = e.x.ba[i];
    for (int i = 0; i < 3; ++i) s[k++] = e.x.bg[i];
    for (int i = 0; i < 3; ++i) s[k++] = e.gb[i];
    for (std::size_t i = 0; i < kNx; ++i) s[k++] = e.P(i, i);
  }
  c->states.push_back(s);
}
void upd_hook(void* ctx, const NavUpdate& u) {
  static_cast<Capture3*>(ctx)->updates.push_back({u.t, u.nis, u.name, u.m, u.accepted ? 1 : 0});
}
void ml_row_hook(void* ctx, const MlRow& r) { static_cast<Capture3*>(ctx)->ml.push_back(r); }

std::vector<GnssFix> load_fixes() {
  std::vector<std::string> lines;
  golden::read_lines(gpath("gnss.csv"), lines);
  std::vector<GnssFix> out;
  for (const auto& l : lines) {
    const auto c = split(l);
    GnssFix fx;
    fx.t = hexd(c[0]);
    fx.p = vec3(hexd(c[1]), hexd(c[2]), hexd(c[3]));
    fx.acc_h = hexd(c[4]);
    fx.acc_v = hexd(c[5]);
    fx.speed = hexd(c[6]);
    fx.course_deg = hexd(c[7]);
    out.push_back(fx);
  }
  return out;
}

// Push the golden stream in the reference order; ``model`` may be empty (ML off).
void run_stream(Engine& eng, int rung, const std::vector<unsigned char>* model, Capture3* cap) {
  const std::string man = golden::text(mlpath("manifest.json"));
  const auto anchor = golden::json_str_array(man, "anchor_lat_lon_h");
  const double dt = hexd(golden::json_str(man, "dt"));
  double p[layout::N_PARAMS] = {};
  p[layout::P_VERSION] = layout::PARAMS_VERSION;
  p[layout::P_FS_HZ] = golden::json_num(man, "imu_rate_hz");
  p[layout::P_RUNG] = rung;
  p[layout::P_ANCHOR_MODE] = 1;
  p[layout::P_LAT0] = hexd(anchor[0]);
  p[layout::P_LON0] = hexd(anchor[1]);
  p[layout::P_H0] = hexd(anchor[2]);
  CHECK(eng.configure(p, layout::N_PARAMS) == Status::Ok);
  if (model) CHECK(eng.load_model(model->data(), model->size()) == MlModelStatus::Ok);
  if (cap) {
    eng.record_hook = &rec_hook;
    eng.update_hook = &upd_hook;
    eng.ml_hook = &ml_row_hook;
    eng.hook_ctx = cap;
  }
  const Imu imu = load_imu();
  const std::vector<GnssFix> fixes = load_fixes();
  std::size_t fi = 0;
  for (std::size_t k = 0; k < imu.f.size(); ++k) {
    const double tk = static_cast<double>(k) * dt;
    while (fi < fixes.size() && fixes[fi].t < tk) eng.push_gnss_enu(fixes[fi++]);
    CHECK(eng.push_imu_s(tk, imu.f[k], imu.w[k]) == Status::Ok);
  }
  while (fi < fixes.size()) eng.push_gnss_enu(fixes[fi++]);
  eng.finish();
}

}  // namespace

// The full rung-3 pipeline through the Engine facade: records, every update, every ML decision, states.
TEST(ml_rung3_engine_parity) {
  const std::string man = golden::text(mlpath("manifest.json"));
  const double rtol_x = golden::json_num(man, "state_rel"), rtol_p = golden::json_num(man, "P_rel");
  const double atol = golden::json_num(man, "atol"), rtol_q = golden::json_num(man, "ml_q_rel");
  std::vector<std::string> recs, states, upds, mls;
  CHECK(golden::read_lines(mlpath("records.csv"), recs) && golden::read_lines(mlpath("states.csv"), states) &&
        golden::read_lines(mlpath("updates.csv"), upds) && golden::read_lines(mlpath("ml.csv"), mls));
  const std::vector<unsigned char> asset = golden_asset();
  static Engine eng;
  Capture3 cap;
  run_stream(eng, 3, &asset, &cap);
  CHECK(eng.ml_status() == layout::ML_ON);

  CHECK(cap.records.size() == recs.size());
  long rec_mismatch = 0;
  for (std::size_t i = 0; i < recs.size() && i < cap.records.size(); ++i) {
    const auto c = split(recs[i]);
    const auto& r = cap.records[i];
    const bool same = hexd(c[1]) == r.t && std::atoi(c[2].c_str()) == r.mode &&
                      std::atoi(c[3].c_str()) == r.stationary && std::atoi(c[4].c_str()) == r.nhc &&
                      std::atoi(c[5].c_str()) == r.mount_ok && std::atoi(c[6].c_str()) == r.has_output;
    if (!same && rec_mismatch < 5) std::printf("  record %zu differs: python [%s]\n", i, recs[i].c_str());
    if (!same) ++rec_mismatch;
  }
  CHECK(rec_mismatch == 0);

  CHECK(cap.updates.size() == upds.size());
  long gate_mismatch = 0, n_ml_upd = 0;
  Stat nis{"update NIS (incl. ml_speed)"};
  for (std::size_t i = 0; i < upds.size() && i < cap.updates.size(); ++i) {
    const auto c = split(upds[i]);
    const auto& u = cap.updates[i];
    const bool same = c[1] == u.name && std::atoi(c[3].c_str()) == u.m && std::atoi(c[4].c_str()) == u.accepted;
    if (!same && gate_mismatch < 5)
      std::printf("  update %zu differs: python [%s] c++ %s m=%d acc=%d\n", i, upds[i].c_str(), u.name.c_str(), u.m,
                  u.accepted);
    if (!same) ++gate_mismatch;
    if (u.name == "ml_speed") ++n_ml_upd;
    cmp(nis, u.nis, hexd(c[2]), rtol_x, atol);
    cmp(nis, u.t, hexd(c[0]), rtol_x, atol);
  }
  CHECK(gate_mismatch == 0);
  CHECK(n_ml_upd > 0);

  CHECK(cap.ml.size() == mls.size());
  long ml_mismatch = 0;
  Stat s_q{"ML q10/q50/q90"}, s_sn{"ML sigma, NIS"}, s_mt{"ML prediction time"};
  for (std::size_t i = 0; i < mls.size() && i < cap.ml.size(); ++i) {
    const auto c = split(mls[i]);
    const MlRow& r = cap.ml[i];
    const bool same = c[6] == ml_decision_name(r.decision) && c[7] == ml_reason_name(r.reason);
    if (!same && ml_mismatch < 5)
      std::printf("  ML %zu differs: python [%s] c++ %s/%s\n", i, mls[i].c_str(), ml_decision_name(r.decision),
                  ml_reason_name(r.reason));
    if (!same) ++ml_mismatch;
    cmp(s_mt, r.t, hexd(c[0]), 0.0, 0.0);
    for (int j = 0; j < 3; ++j) cmp(s_q, r.q[j], hexd(c[1 + static_cast<std::size_t>(j)]), rtol_q, atol);
    cmp(s_sn, r.sigma, hexd(c[4]), rtol_q, atol);
    cmp(s_sn, r.nis, hexd(c[5]), rtol_q, atol);
  }
  CHECK(ml_mismatch == 0);
  CHECK(eng.ml.n_pred == static_cast<long>(mls.size()));

  Stat s_t{"record time"}, s_ll{"lat/lon [deg]"}, s_out{"output h, p, v"}, s_hd{"heading [deg]"},
      s_x{"filter p,v,q,ba,bg,gb"}, s_pd{"P diagonal + P_pos off-diag"};
  for (const auto& l : states) {
    const auto c = split(l);
    const long tick = std::strtol(c[0].c_str(), nullptr, 10);
    if (tick < 0 || tick >= static_cast<long>(cap.states.size()) || c.size() != 54) {
      harness::fail(__FILE__, __LINE__, "state row");
      continue;
    }
    const auto& s = cap.states[static_cast<std::size_t>(tick)];
    std::vector<double> py;
    for (std::size_t j = 1; j < c.size(); ++j) py.push_back(hexd(c[j]));
    cmp(s_t, s[0], py[0], 0.0, 0.0);
    cmp(s_ll, s[1], py[1], rtol_x, atol);
    cmp(s_ll, s[2], py[2], rtol_x, atol);
    for (int j = 3; j < 10; ++j) cmp(s_out, s[static_cast<std::size_t>(j)], py[static_cast<std::size_t>(j)], rtol_x, atol);
    cmp(s_hd, s[10], py[10], rtol_x, atol, true);
    for (int j = 11; j < 14; ++j) cmp(s_pd, s[static_cast<std::size_t>(j)], py[static_cast<std::size_t>(j)], rtol_p, atol);
    for (int j = 14; j < 33; ++j) cmp(s_x, s[static_cast<std::size_t>(j)], py[static_cast<std::size_t>(j)], rtol_x, atol);
    for (int j = 33; j < 53; ++j) cmp(s_pd, s[static_cast<std::size_t>(j)], py[static_cast<std::size_t>(j)], rtol_p, atol);
  }
  report_open("ab");
  char buf[200];
  std::snprintf(buf, sizeof buf,
                "  rung 3: records %zu, updates %zu (ml_speed %ld), ML predictions %zu (accept %ld, down-weight %ld, "
                "reject %ld); record mismatches %ld, gate mismatches %ld, ML decision mismatches %ld\n",
                cap.records.size(), cap.updates.size(), n_ml_upd, cap.ml.size(), eng.ml.n_accept,
                eng.ml.n_downweight, eng.ml.n_reject, rec_mismatch, gate_mismatch, ml_mismatch);
  report_line(buf);
  for (Stat* st : {&s_mt, &s_q, &s_sn, &nis, &s_t, &s_ll, &s_out, &s_hd, &s_x, &s_pd}) {
    report(*st);
    CHECK(st->n > 0 && st->n_fail == 0);
  }
  report_close();
  // the ML block of the API
  double m[layout::N_ML];
  CHECK(eng.get_ml(m, layout::N_ML) == Status::Ok);
  CHECK(m[layout::M_STATUS] == layout::ML_ON && m[layout::M_MODEL] == layout::MODEL_OK);
  CHECK(m[layout::M_N_PRED] == static_cast<double>(mls.size()));
  CHECK(m[layout::M_N_ACCEPT] + m[layout::M_N_DOWNWEIGHT] + m[layout::M_N_REJECT] == m[layout::M_N_PRED]);
  CHECK(m[layout::M_FEATURES_READY] == 1.0 && m[layout::M_MODEL_NODES] > 0);
  CHECK(eng.out.ml_n_pred == eng.ml.n_pred && eng.out.ml_status == layout::ML_ON);
  CHECK(eng.get_ml(m, 3) == Status::BadInput);
}

// Rung 3 without a model (or with ML switched off, or a refused model) is exactly rung 2.
TEST(ml_rung3_without_model_is_rung2) {
  static Engine e2, e3, e3bad;
  run_stream(e2, 2, nullptr, nullptr);
  run_stream(e3, 3, nullptr, nullptr);
  CHECK(e3.ml_status() == layout::ML_OFF_NO_MODEL && e3.ml.n_pred == 0);
  std::vector<unsigned char> bad = golden_asset();
  bad[100] ^= 1;
  e3bad.load_model(bad.data(), bad.size());
  CHECK(e3bad.model_status() == MlModelStatus::Checksum);
  run_stream(e3bad, 3, nullptr, nullptr);
  CHECK(e3bad.ml_status() == layout::ML_OFF_NO_MODEL);
  double s2[layout::N_STATE], s3[layout::N_STATE], sb[layout::N_STATE];
  CHECK(e2.get_state(s2, layout::N_STATE) == Status::Ok);
  CHECK(e3.get_state(s3, layout::N_STATE) == Status::Ok);
  CHECK(e3bad.get_state(sb, layout::N_STATE) == Status::Ok);
  CHECK(std::memcmp(s2, s3, sizeof s2) == 0);
  CHECK(std::memcmp(s2, sb, sizeof s2) == 0);
  double m[layout::N_ML];
  CHECK(e3bad.get_ml(m, layout::N_ML) == Status::Ok);
  CHECK(m[layout::M_MODEL] == layout::MODEL_CHECKSUM && m[layout::M_LAST_DECISION] == -1.0);
}
