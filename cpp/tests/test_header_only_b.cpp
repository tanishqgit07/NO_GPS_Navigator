// CPP-06: every header in a second translation unit; the inline functions shared with test_header_only_a.cpp
// link without ODR violations.
#include "abraxas/chi2_table.hpp"
#include "abraxas/config.hpp"
#include "abraxas/constraints.hpp"
#include "abraxas/engine.hpp"
#include "abraxas/eskf.hpp"
#include "abraxas/geodesy.hpp"
#include "abraxas/handles.hpp"
#include "abraxas/ins.hpp"
#include "abraxas/ml_constants.hpp"
#include "abraxas/ml_features.hpp"
#include "abraxas/ml_gate.hpp"
#include "abraxas/ml_model.hpp"
#include "abraxas/mount.hpp"
#include "abraxas/navigator.hpp"
#include "abraxas/types.hpp"
#include "harness.hpp"

TEST(cpp06_all_headers_second_tu) {
  const abraxas::Mat3 C = abraxas::q2dcm(abraxas::qexp(abraxas::vec3(0.1, 0.2, 0.3)));
  CHECK(C(0, 0) > 0.0);
  CHECK(abraxas::chi2_threshold(0.99, 3) > 0.0);
}
