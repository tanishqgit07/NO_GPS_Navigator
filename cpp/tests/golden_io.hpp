// Golden-file reading helpers shared by the ML parity test (hex floats, CSV lines, the flat manifest JSON) and the
// measured-difference accumulator. test_parity.cpp keeps its own copy (unchanged rung-2 harness).
#pragma once

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "harness.hpp"

namespace golden {

inline bool read_lines(const std::string& p, std::vector<std::string>& out) {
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

inline bool read_bytes(const std::string& p, std::vector<unsigned char>& out) {
  FILE* fp = std::fopen(p.c_str(), "rb");
  if (!fp) return false;
  int ch;
  while ((ch = std::fgetc(fp)) != EOF) out.push_back(static_cast<unsigned char>(ch));
  std::fclose(fp);
  return true;
}

inline std::vector<std::string> split(const std::string& s) {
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

inline double hexd(const std::string& s) {  // C99 hex float (and nan / inf) via strtod
  char* end = nullptr;
  const double v = std::strtod(s.c_str(), &end);
  if (end == s.c_str()) {
    std::printf("  cannot parse '%s'\n", s.c_str());
    harness::fail(__FILE__, __LINE__, "hex float parse");
  }
  return v;
}

inline std::string text(const std::string& p) {
  std::vector<std::string> lines;
  read_lines(p, lines);
  std::string all;
  for (auto& l : lines) all += l + "\n";
  return all;
}
inline std::string json_str(const std::string& txt, const char* key) {  // first "key": value (string or number)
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
inline double json_num(const std::string& txt, const char* key) {
  return std::strtod(json_str(txt, key).c_str(), nullptr);
}
inline std::vector<std::string> json_str_array(const std::string& txt, const char* key) {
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
  long n = 0, n_fail = 0, n_exact = 0;
};
inline void cmp(Stat& s, double a, double b, double rtol, double atol, bool angle_deg = false) {
  ++s.n;
  if (std::isnan(a) || std::isnan(b)) {
    if (std::isnan(a) != std::isnan(b)) {
      ++s.n_fail;
    } else {
      ++s.n_exact;
    }
    return;
  }
  double d = std::fabs(a - b);
  if (angle_deg) d = std::fmin(d, 360.0 - d);
  if (d == 0.0) ++s.n_exact;
  const double m = std::fmax(std::fabs(a), std::fabs(b));
  s.max_abs = std::fmax(s.max_abs, d);
  if (m > 0.0) s.max_rel = std::fmax(s.max_rel, d / m);
  if (!(d <= rtol * m + atol)) ++s.n_fail;
}

}  // namespace golden
