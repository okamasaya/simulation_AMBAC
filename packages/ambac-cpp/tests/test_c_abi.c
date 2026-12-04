/* Pure C consumer of the ABI. */
#include <math.h>
#include <stdio.h>
#include <string.h>

#include "ambac/ambac.h"

int main(void) {
  int fail = 0;
  double m = 0.0;
  ambac_limits* lim = ambac_limits_create();
  if (!lim) return 1;
  fail |= ambac_limits_add(lim, "hinge", 2.0, 10.0) != AMBAC_OK;
  fail |= ambac_limits_add(lim, "hinge", 2.0, 10.0) != AMBAC_ERR_DUPLICATE;
  fail |= ambac_limits_add(lim, "elbow", -1.0, 10.0) != AMBAC_ERR_ARG;
  fail |= ambac_limits_count(lim) != 1;
  fail |= ambac_limits_margin(lim, "hinge", 1.0, 1.0, &m) != AMBAC_OK;
  fail |= fabs(m - 0.5) > 1e-15;
  fail |= ambac_limits_margin(lim, "elbow", 0.0, 0.0, &m) != AMBAC_ERR_NOT_FOUND;
  fail |= ambac_limits_margin(NULL, "hinge", 0.0, 0.0, &m) != AMBAC_ERR_ARG;
  fail |= strlen(ambac_version()) == 0;
  ambac_limits_destroy(lim);
  if (!fail) puts("test_c_abi: ok");
  return fail;
}
