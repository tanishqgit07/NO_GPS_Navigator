// PAR-02/03/05 and JNI-02: golden-file parity between the Python reference (tests/golden, written by
// `python -m abraxas export-golden`) and the C++ engine. Measured maxima are printed and written to
// <build>/parity_report.txt; tolerances come from tests/golden/manifest.json.
#include <cinttypes>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "abraxas/config_defaults.hpp"
#include "abraxas/engine.hpp"
#include "harness.hpp"

#ifndef ABRAXAS_GOLDEN_DIR
#error "ABRAXAS_GOLDEN_DIR must be defined"
#endif
#ifndef ABRAXAS_BINARY_DIR
#define ABRAXAS_BINARY_DIR "."
#endif

using namespace abraxas;

namespace {

std::string path(const char* name) { return std::string(ABRAXAS_GOLDEN_DIR) + "/" + name; }

bool read_lines(const std::string& p, std::vector<std::string>& out) {
  FILE* fp = std::fopen(p.c_str(), "rb");
  if (!fp) return false;
  std::string cur;
  int ch;
  while ((ch = std::fgetc(fp)) != EOF) {
    if (ch == '\n') {
      if (!cur.empty() && cur[0] != '#') out.push_back(cur);
      cur.clear();
    } else if (ch != '\r') {
      cur.push_back(static_cast<char>(ch));
    }
  }
  if (!cur.empty() && cur[0] != '#') out.push_back(cur);
  std::fclose(fp);
  return true;
}

std::vector<std::string> split(const std::string& s) {
  std::vector<std::string> v;
  std::size_t a = 0;
  while (true) {
    const std::size_t b = s.find(',', a);
    v.push_back(s.substr(a, b == std::string::npos ? std::string::npos : b - a));
    if (b == std::string::npos) break;
    a = b + 1;
  }
  return v;
}

double hexd(const std::string& s) {  // C99 hex float (and nan / inf) via strtod
  char* end = nullptr;
  const double v = std::strtod(s.c_str(), &end);
  if (end == s.c_str()) {
    std::printf("  cannot parse '%s'\n", s.c_str());
    harness::fail(__FILE__, __LINE__, "hex float parse");
  }
  return v;
}

std::string manifest_text() {
  std::vector<std::string> lines;
  read_lines(path("manifest.json"), lines);
  std::string all;
  for (auto& l : lines) all += l + "\n";
  return all;
}
std::string json_str(const std::string& txt, const char* key) {  // first "key": "value" or array of strings
  const std::string k = std::string("\"") + key + "\"";
  const std::size_t i = txt.find(k);
  if (i == std::string::npos) return "";
  std::size_t a = txt.find_first_of("\"[0123456789-", i + k.size() + 1);
  if (txt[a] == '"') {
    const std::size_t b = txt.find('"', a + 1);
    return txt.substr(a + 1, b - a - 1);
  }
  const std::size_t b = txt.find_first_of(",\n}", a);
  return txt.substr(a, b - a);
}
double json_num(const std::string& txt, const char* key) { return std::strtod(json_str(txt, key).c_str(), nullptr); }
std::vector<std::string> json_str_array(const std::string& txt, const char* key) {
  std::vector<std::string> v;
  const std::size_t i = txt.find(std::string("\"") + key + "\"");
  if (i == std::string::npos) return v;
  const std::size_t a = txt.find('[', i), b = txt.find(']', a);
  std::size_t p = a;
  while (true) {
    const std::size_t q0 = txt.find('"', p + 1);
    if (q0 == std::string::npos || q0 > b) break;
    const std::size_t q1 = txt.find('"', q0 + 1);
    v.push_back(txt.substr(q0 + 1, q1 - q0 - 1));
    p = q1;
  }
  return v;
}

struct Stat {  // measured parity of one quantity group
  const char* name;
  double max_abs = 0.0, max_rel = 0.0;
  long n = 0, n_fail = 0;
};
void cmp(Stat& s, double a, double b, double rtol, double atol, bool angle_deg = false) {
  ++s.n;
  if (std::isnan(a) || std::isnan(b)) {
    if (std::isnan(a) != std::isnan(b)) ++s.n_fail;
    return;
  }
  double d = std::fabs(a - b);
  if (angle_deg) d = std::fmin(d, 360.0 - d);
  const double m = std::fmax(std::fabs(a), std::fabs(b));
  s.max_abs = std::fmax(s.max_abs, d);
  if (m > 0.0) s.max_rel = std::fmax(s.max_rel, d / m);
  if (!(d <= rtol * m + atol)) ++s.n_fail;
}

struct RecordRow {
  double t;
  int mode, stationary, nhc, mount_ok, has_output;
};
struct StateRow {
  long tick;
  double vals[60];
};
struct UpdateRow {
  double t, nis;
  std::string name;
  int m, accepted;
};

struct Capture {
  std::vector<RecordRow> records;
  std::vector<StateRow> states;  // every record (filtered later)
  std::vector<std::vector<double>> full_p;
  std::vector<UpdateRow> updates;
};

void record_hook(void* ctx, const Engine& eng) {
  Capture* c = static_cast<Capture*>(ctx);
  const Navigator& nav = eng.nav;
  RecordRow r{nav.t, static_cast<int>(nav.mode), nav.det.stationary ? 1 : 0, nav.nhc_applied ? 1 : 0,
              nav.mount_ok ? 1 : 0, eng.last_record_had_output ? 1 : 0};
  c->records.push_back(r);
  StateRow s;
  s.tick = static_cast<long>(c->records.size()) - 1;
  for (double& v : s.vals) v = NAN;
  int k = 0;
  s.vals[k++] = nav.t;
  const EngineOutput& o = eng.out;
  if (eng.last_record_had_output) {
    s.vals[k++] = o.lat;
    s.vals[k++] = o.lon;
    s.vals[k++] = o.h;
    for (int i = 0; i < 3; ++i) s.vals[k++] = o.p[i];
    for (int i = 0; i < 3; ++i) s.vals[k++] = o.v[i];
    s.vals[k++] = o.heading_deg;
    s.vals[k++] = o.P_pos(0, 1);
    s.vals[k++] = o.P_pos(0, 2);
    s.vals[k++] = o.P_pos(1, 2);
  } else {
    k += 13;
  }
  if (nav.has_eskf) {
    const Eskf& e = nav.eskf;
    for (int i = 0; i < 3; ++i) s.vals[k++] = e.x.p[i];
    for (int i = 0; i < 3; ++i) s.vals[k++] = e.x.v[i];
    s.vals[k++] = e.x.q.w;
    s.vals[k++] = e.x.q.x;
    s.vals[k++] = e.x.q.y;
    s.vals[k++] = e.x.q.z;
    for (int i = 0; i < 3; ++i) s.vals[k++] = e.x.ba[i];
    for (int i = 0; i < 3; ++i) s.vals[k++] = e.x.bg[i];
    for (int i = 0; i < 3; ++i) s.vals[k++] = e.gb[i];
    for (std::size_t i = 0; i < kNx; ++i) s.vals[k++] = e.P(i, i);
    c->full_p.push_back(std::vector<double>(e.P.a.begin(), e.P.a.end()));
  } else {
    c->full_p.push_back(std::vector<double>());
  }
  c->states.push_back(s);
}

void update_hook(void* ctx, const NavUpdate& u) {
  Capture* c = static_cast<Capture*>(ctx);
  c->updates.push_back(UpdateRow{u.t, u.nis, u.name, u.m, u.accepted ? 1 : 0});
}

FILE* g_report = nullptr;
#ifdef ABRAXAS_PARITY_PERTURB
const char* kReportName = "/parity_report_perturbed.txt";
#else
const char* kReportName = "/parity_report.txt";
#endif
void report(const char* fmt, double a, double b, long n, long nf, const char* name) {
  std::printf(fmt, name, a, b, n, nf);
  if (g_report) std::fprintf(g_report, fmt, name, a, b, n, nf);
}
const char* kFmt = "  %-26s max|abs| %.3e  max rel %.3e  (n=%ld, fail=%ld)\n";

}  // namespace

// PAR-05: hex-float round trip (Python write -> C++ read -> C++ write -> Python read, checked by test_golden.py).
TEST(par05_hexfloat_roundtrip) {
  std::vector<std::string> lines;
  CHECK(read_lines(path("hexfloat_edges.csv"), lines));
  CHECK(!lines.empty());
  const std::string out = std::string(ABRAXAS_BINARY_DIR) + "/hexfloat_roundtrip.csv";
  FILE* fp = std::fopen(out.c_str(), "wb");
  CHECK(fp != nullptr);
  for (const auto& l : lines) {
    const auto c = split(l);
    const double v = hexd(c[0]);
    std::uint64_t bits;
    std::memcpy(&bits, &v, 8);
    const std::uint64_t want = std::strtoull(c[1].c_str(), nullptr, 16);
    if (bits != want) std::printf("  %s -> %016" PRIx64 " want %016" PRIx64 "\n", c[0].c_str(), bits, want);
    CHECK(bits == want);
    char buf[64];
    std::snprintf(buf, sizeof buf, "%a", v);
    const double back = std::strtod(buf, nullptr);
    std::uint64_t bits2;
    std::memcpy(&bits2, &back, 8);
    CHECK(bits2 == want);
    if (fp) std::fprintf(fp, "%s,%016" PRIx64 "\n", buf, want);
  }
  if (fp) std::fclose(fp);
}

// PAR-02: INS-only segment, per step (<= ins_step_rel) and over the full run (<= ins_run_rel).
TEST(par02_ins_parity) {
  const std::string man = manifest_text();
  const double rtol_step = json_num(man, "ins_step_rel"), rtol_run = json_num(man, "ins_run_rel");
  const double atol = json_num(man, "atol"), dt = hexd(json_str(man, "dt"));
  CHECK(rtol_step > 0 && rtol_run > 0 && dt > 0);
  std::vector<std::string> imu, ins;
  CHECK(read_lines(path("imu.csv"), imu));
  CHECK(read_lines(path("ins.csv"), ins));
  const long start = static_cast<long>(json_num(man, "start_sample"));
  std::vector<Vec3> f(imu.size()), w(imu.size());
  for (std::size_t k = 0; k < imu.size(); ++k) {
    const auto c = split(imu[k]);
    f[k] = vec3(hexd(c[0]), hexd(c[1]), hexd(c[2]));
    w[k] = vec3(hexd(c[3]), hexd(c[4]), hexd(c[5]));
  }
  const auto x0c = split(ins[0]);
  CHECK(x0c[0] == "x0");
  NominalState x0;
  x0.p = vec3(hexd(x0c[1]), hexd(x0c[2]), hexd(x0c[3]));
  x0.v = vec3(hexd(x0c[4]), hexd(x0c[5]), hexd(x0c[6]));
  x0.q = Quat{hexd(x0c[7]), hexd(x0c[8]), hexd(x0c[9]), hexd(x0c[10])};
  x0.ba = vec3(hexd(x0c[11]), hexd(x0c[12]), hexd(x0c[13]));
  x0.bg = vec3(hexd(x0c[14]), hexd(x0c[15]), hexd(x0c[16]));
  struct Row {
    long s;
    double v[10];
  };
  std::vector<Row> rows;
  for (std::size_t i = 1; i < ins.size(); ++i) {
    const auto c = split(ins[i]);
    Row r;
    r.s = std::strtol(c[0].c_str(), nullptr, 10);
    for (int j = 0; j < 10; ++j) r.v[j] = hexd(c[1 + j]);
    rows.push_back(r);
  }
  const Vec3 g = gravity_n(cfg::gravity_up_mps2);
  auto vals = [](const NominalState& x, double* v) {
    for (int i = 0; i < 3; ++i) {
      v[i] = x.p[i];
      v[3 + i] = x.v[i];
    }
    v[6] = x.q.w;
    v[7] = x.q.x;
    v[8] = x.q.y;
    v[9] = x.q.z;
  };
  // free run
  Stat run{"ins free run (p,v,q)"};
  NominalState x = x0;
  Mat3 C = q2dcm(x.q);
  std::size_t ri = 0;
  const long last = rows.back().s;
  for (long s = 0; s <= last; ++s) {
    if (ri < rows.size() && rows[ri].s == s) {
      double v[10];
      vals(x, v);
      for (int j = 0; j < 10; ++j) cmp(run, v[j], rows[ri].v[j], rtol_run, atol);
      ++ri;
    }
    if (s == last) break;
    NominalState xn;
    Mat3 C1;
    ins_step(x, f[start + s], w[start + s], f[start + s + 1], w[start + s + 1], dt, g, C, xn, C1);
    x = xn;
    C = C1;
  }
  // one step from each Python checkpoint
  Stat step{"ins single step (p,v,q)"};
  for (std::size_t i = 0; i + 1 < rows.size(); ++i) {
    if (rows[i + 1].s != rows[i].s + 1) continue;
    NominalState xs = x0;
    xs.p = vec3(rows[i].v[0], rows[i].v[1], rows[i].v[2]);
    xs.v = vec3(rows[i].v[3], rows[i].v[4], rows[i].v[5]);
    xs.q = Quat{rows[i].v[6], rows[i].v[7], rows[i].v[8], rows[i].v[9]};
    const long k = start + rows[i].s;
    NominalState xn;
    Mat3 C1;
    ins_step(xs, f[k], w[k], f[k + 1], w[k + 1], dt, g, q2dcm(xs.q), xn, C1);
    double v[10];
    vals(xn, v);
    for (int j = 0; j < 10; ++j) cmp(step, v[j], rows[i + 1].v[j], rtol_step, atol);
  }
  g_report = std::fopen((std::string(ABRAXAS_BINARY_DIR) + kReportName).c_str(), "wb");
  report(kFmt, step.max_abs, step.max_rel, step.n, step.n_fail, step.name);
  report(kFmt, run.max_abs, run.max_rel, run.n, run.n_fail, run.name);
  if (g_report) {
    std::fclose(g_report);
    g_report = nullptr;
  }
  CHECK(step.n > 0 && step.n_fail == 0);
  CHECK(run.n > 0 && run.n_fail == 0);
}

// PAR-03 + JNI-02: the full rung-2 pipeline through the Engine facade, including the 30 s blackout.
TEST(par03_engine_parity_incl_blackout) {
  const std::string man = manifest_text();
  const double rtol_x = json_num(man, "state_rel"), rtol_p = json_num(man, "P_rel"), atol = json_num(man, "atol");
  const double dt = hexd(json_str(man, "dt"));
  const auto anchor = json_str_array(man, "anchor_lat_lon_h");
  CHECK(anchor.size() == 3);
  if (anchor.size() != 3) return;
  std::vector<std::string> imu, gnss, recs, states, fullp, upds;
  CHECK(read_lines(path("imu.csv"), imu) && read_lines(path("gnss.csv"), gnss) &&
        read_lines(path("records.csv"), recs) && read_lines(path("states.csv"), states) &&
        read_lines(path("full_p.csv"), fullp) && read_lines(path("updates.csv"), upds));

  static Engine eng;
  double params[layout::N_PARAMS] = {};
  params[layout::P_VERSION] = layout::PARAMS_VERSION;
  params[layout::P_FS_HZ] = json_num(man, "imu_rate_hz");
  params[layout::P_RUNG] = json_num(man, "rung");
  params[layout::P_MOUNT_SOURCE] = 0;
  params[layout::P_ANCHOR_MODE] = 1;
  params[layout::P_LAT0] = hexd(anchor[0]);
  params[layout::P_LON0] = hexd(anchor[1]);
  params[layout::P_H0] = hexd(anchor[2]);
  CHECK(eng.configure(params, layout::N_PARAMS) == Status::Ok);
  Capture cap;
  cap.records.reserve(1000);
  cap.states.reserve(1000);
  cap.full_p.reserve(1000);
  cap.updates.reserve(2000);
  eng.record_hook = &record_hook;
  eng.update_hook = &update_hook;
  eng.hook_ctx = &cap;

  std::vector<GnssFix> fixes;
  for (const auto& l : gnss) {
    const auto c = split(l);
    GnssFix fx;
    fx.t = hexd(c[0]);
    fx.p = vec3(hexd(c[1]), hexd(c[2]), hexd(c[3]));
    fx.acc_h = hexd(c[4]);
    fx.acc_v = hexd(c[5]);
    fx.speed = hexd(c[6]);
    fx.course_deg = hexd(c[7]);
    fixes.push_back(fx);
  }
  std::size_t fi = 0;
  for (std::size_t k = 0; k < imu.size(); ++k) {
    const double tk = static_cast<double>(k) * dt;  // numpy.arange(n) * dt
    while (fi < fixes.size() && fixes[fi].t < tk) CHECK(eng.push_gnss_enu(fixes[fi++]) == Status::Ok);
    const auto c = split(imu[k]);
    CHECK(eng.push_imu_s(tk, vec3(hexd(c[0]), hexd(c[1]), hexd(c[2])), vec3(hexd(c[3]), hexd(c[4]), hexd(c[5]))) ==
          Status::Ok);
  }
  while (fi < fixes.size()) eng.push_gnss_enu(fixes[fi++]);
  eng.finish();

  // records: count, time and every discrete decision identical
  CHECK(cap.records.size() == recs.size());
  long rec_mismatch = 0;
  for (std::size_t i = 0; i < recs.size() && i < cap.records.size(); ++i) {
    const auto c = split(recs[i]);
    const RecordRow& r = cap.records[i];
    const bool same = hexd(c[1]) == r.t && std::atoi(c[2].c_str()) == r.mode &&
                      std::atoi(c[3].c_str()) == r.stationary && std::atoi(c[4].c_str()) == r.nhc &&
                      std::atoi(c[5].c_str()) == r.mount_ok && std::atoi(c[6].c_str()) == r.has_output;
    if (!same && rec_mismatch < 5)
      std::printf("  record %zu differs: python [%s] c++ t=%a mode=%d stat=%d nhc=%d mount=%d out=%d\n", i,
                  recs[i].c_str(), r.t, r.mode, r.stationary, r.nhc, r.mount_ok, r.has_output);
    if (!same) ++rec_mismatch;
  }
  CHECK(rec_mismatch == 0);

  // updates: same sequence of names / dimensions / gate decisions; NIS within the state tolerance
  CHECK(cap.updates.size() == upds.size());
  long gate_mismatch = 0;
  Stat nis{"update NIS"};
  for (std::size_t i = 0; i < upds.size() && i < cap.updates.size(); ++i) {
    const auto c = split(upds[i]);
    const UpdateRow& u = cap.updates[i];
    const bool same = c[1] == u.name && std::atoi(c[3].c_str()) == u.m && std::atoi(c[4].c_str()) == u.accepted;
    if (!same) {
      if (gate_mismatch < 5)
        std::printf("  update %zu differs: python [%s] c++ %s m=%d acc=%d nis=%a\n", i, upds[i].c_str(),
                    u.name.c_str(), u.m, u.accepted, u.nis);
      ++gate_mismatch;
    }
    cmp(nis, u.nis, hexd(c[2]), rtol_x, atol);
    cmp(nis, u.t, hexd(c[0]), rtol_x, atol);
  }
  CHECK(gate_mismatch == 0);

  // states: output fields and filter state every 10th record, P diagonal, full P every 20 s
  Stat s_t{"record time"}, s_ll{"lat/lon [deg] (rel)"}, s_h{"height [m]"}, s_out{"output p,v [m, m/s]"},
      s_hd{"heading [deg]"}, s_x{"filter p,v,q,ba,bg,gb"}, s_pd{"P diagonal"}, s_po{"P_pos off-diagonal"},
      s_pf{"full P (20x20)"};
  for (const auto& l : states) {
    const auto c = split(l);
    const long tick = std::strtol(c[0].c_str(), nullptr, 10);
    if (tick < 0 || tick >= static_cast<long>(cap.states.size())) {
      harness::fail(__FILE__, __LINE__, "state tick out of range");
      continue;
    }
    const StateRow& s = cap.states[static_cast<std::size_t>(tick)];
    std::vector<double> py;
    for (std::size_t j = 1; j < c.size(); ++j) py.push_back(hexd(c[j]));
    if (py.size() != 1 + 13 + 19 + 20) {
      harness::fail(__FILE__, __LINE__, "states.csv column count");
      continue;
    }
    cmp(s_t, s.vals[0], py[0], 0.0, 0.0);
    cmp(s_ll, s.vals[1], py[1], rtol_x, atol);
    cmp(s_ll, s.vals[2], py[2], rtol_x, atol);
    cmp(s_h, s.vals[3], py[3], rtol_x, atol);
    for (int j = 4; j < 10; ++j) cmp(s_out, s.vals[j], py[j], rtol_x, atol);
    cmp(s_hd, s.vals[10], py[10], rtol_x, atol, true);
    for (int j = 11; j < 14; ++j) cmp(s_po, s.vals[j], py[j], rtol_p, atol);
    for (int j = 14; j < 33; ++j) cmp(s_x, s.vals[j], py[j], rtol_x, atol);
    for (int j = 33; j < 53; ++j) cmp(s_pd, s.vals[j], py[j], rtol_p, atol);
  }
  for (const auto& l : fullp) {
    const auto c = split(l);
    const long tick = std::strtol(c[0].c_str(), nullptr, 10);
    const auto& P = cap.full_p[static_cast<std::size_t>(tick)];
    CHECK(P.size() == kNx * kNx && c.size() == 1 + kNx * kNx);
    if (P.size() != kNx * kNx) continue;
    for (std::size_t j = 0; j < kNx * kNx; ++j) cmp(s_pf, P[j], hexd(c[1 + j]), rtol_p, atol);
  }
  g_report = std::fopen((std::string(ABRAXAS_BINARY_DIR) + kReportName).c_str(), "ab");
  for (Stat* st : {&s_t, &s_ll, &s_h, &s_out, &s_hd, &s_x, &s_pd, &s_po, &s_pf, &nis}) {
    report(kFmt, st->max_abs, st->max_rel, st->n, st->n_fail, st->name);
    CHECK(st->n > 0 && st->n_fail == 0);
  }
  std::printf("  records %zu, updates %zu (gate mismatches %ld), record mismatches %ld\n", cap.records.size(),
              cap.updates.size(), gate_mismatch, rec_mismatch);
  if (g_report) {
    std::fprintf(g_report, "  records %zu, updates %zu, gate mismatches %ld, record mismatches %ld\n",
                 cap.records.size(), cap.updates.size(), gate_mismatch, rec_mismatch);
    std::fclose(g_report);
    g_report = nullptr;
  }
}
