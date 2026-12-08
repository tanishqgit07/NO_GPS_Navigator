#include <cstdio>

#include "harness.hpp"

namespace harness {
Case*& head() {
  static Case* h = nullptr;
  return h;
}
int& failures() {
  static int f = 0;
  return f;
}
}  // namespace harness

int main() {
  // registration order is reversed; run in source order
  harness::Case* list[512];
  int n = 0;
  for (harness::Case* c = harness::head(); c != nullptr && n < 512; c = c->next) list[n++] = c;
  int ran = 0;
  for (int i = n - 1; i >= 0; --i) {
    const int before = harness::failures();
    std::printf("[ RUN  ] %s\n", list[i]->name);
    list[i]->fn();
    std::printf("[ %s ] %s\n", harness::failures() == before ? " OK " : "FAIL", list[i]->name);
    ++ran;
  }
  std::printf("%d tests, %d failed checks\n", ran, harness::failures());
  return harness::failures() == 0 ? 0 : 1;
}
