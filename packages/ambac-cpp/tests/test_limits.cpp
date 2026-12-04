// Minimal test without external frameworks (GoogleTest can come in M1).
#include <cmath>
#include <cstdio>

#include "ambac/limits.hpp"

static int failures = 0;
#define CHECK(cond)                                                    \
  do {                                                                 \
    if (!(cond)) {                                                     \
      std::fprintf(stderr, "%s:%d: CHECK(%s) failed\n", __FILE__, __LINE__, #cond); \
      ++failures;                                                      \
    }                                                                  \
  } while (0)

int main() {
  ambac::LimitList lim;
  CHECK(lim.add("hinge", 2.0, 10.0));
  CHECK(!lim.add("hinge", 2.0, 10.0));   // duplicate
  CHECK(!lim.add("elbow", 0.0, 10.0));   // non-positive
  CHECK(lim.size() == 1);
  auto h = lim.get("hinge");
  CHECK(h.has_value());
  CHECK(std::abs(h->margin(0.0, 0.0) - 1.0) < 1e-15);
  CHECK(std::abs(h->margin(1.0, 1.0) - 0.5) < 1e-15);    // torque side binds
  CHECK(std::abs(h->margin(-0.2, 9.0) - 0.1) < 1e-15);   // speed side binds
  CHECK(h->margin(3.0, 0.0) < 0.0);                      // beyond the limit
  CHECK(!lim.get("elbow").has_value());
  if (failures == 0) std::puts("test_limits: ok");
  return failures == 0 ? 0 : 1;
}
