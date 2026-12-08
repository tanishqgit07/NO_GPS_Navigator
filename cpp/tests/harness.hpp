// Minimal assertion-based test runner (no GoogleTest, so no network fetch at configure time).
#pragma once

#include <cmath>
#include <cstdio>

namespace harness {
struct Case {
  const char* name;
  void (*fn)();
  Case* next;
};
Case*& head();
int& failures();
inline void fail(const char* file, int line, const char* expr) {
  std::printf("  FAIL %s:%d: %s\n", file, line, expr);
  ++failures();
}
struct Registrar {
  Case c;
  Registrar(const char* name, void (*fn)()) : c{name, fn, nullptr} {
    c.next = head();
    head() = &c;
  }
};
}  // namespace harness

#define TEST(name)                                                  \
  static void name();                                               \
  static harness::Registrar reg_##name(#name, &name);               \
  static void name()
#define CHECK(cond)                                         \
  do {                                                      \
    if (!(cond)) harness::fail(__FILE__, __LINE__, #cond);  \
  } while (0)
#define CHECK_NEAR(a, b, tol)                                                                           \
  do {                                                                                                  \
    const double va_ = (a), vb_ = (b);                                                                  \
    if (!(std::fabs(va_ - vb_) <= (tol))) {                                                             \
      std::printf("  values: %.17g vs %.17g (|diff| %.3g > %.3g)\n", va_, vb_, std::fabs(va_ - vb_),     \
                  static_cast<double>(tol));                                                            \
      harness::fail(__FILE__, __LINE__, #a " ~ " #b);                                                   \
    }                                                                                                   \
  } while (0)
