// CPP-06: a translation unit that only includes types.hpp.
#include "abraxas/types.hpp"
#include "harness.hpp"

TEST(cpp06_types_only_tu) {
  const abraxas::Mat3 C = abraxas::q2dcm(abraxas::qexp(abraxas::vec3(0.1, 0.2, 0.3)));
  CHECK(C(0, 0) > 0.0);
  CHECK(abraxas::norm3(abraxas::vec3(3.0, 4.0, 0.0)) == 5.0);
}
