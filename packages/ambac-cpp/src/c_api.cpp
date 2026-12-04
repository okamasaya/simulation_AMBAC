#include "ambac/ambac.h"

#include <new>

#include "ambac/limits.hpp"

struct ambac_limits {
  ambac::LimitList impl;
};

extern "C" {

const char* ambac_version(void) { return "0.0.1"; }

ambac_limits* ambac_limits_create(void) { return new (std::nothrow) ambac_limits{}; }

void ambac_limits_destroy(ambac_limits* lim) { delete lim; }

int ambac_limits_add(ambac_limits* lim, const char* joint, double torque_max, double speed_max) {
  if (!lim || !joint || !(torque_max > 0.0) || !(speed_max > 0.0)) return AMBAC_ERR_ARG;
  return lim->impl.add(joint, torque_max, speed_max) ? AMBAC_OK : AMBAC_ERR_DUPLICATE;
}

int ambac_limits_count(const ambac_limits* lim) { return lim ? lim->impl.size() : 0; }

int ambac_limits_margin(const ambac_limits* lim, const char* joint, double torque, double speed,
                        double* margin_out) {
  if (!lim || !joint || !margin_out) return AMBAC_ERR_ARG;
  auto l = lim->impl.get(joint);
  if (!l) return AMBAC_ERR_NOT_FOUND;
  *margin_out = l->margin(torque, speed);
  return AMBAC_OK;
}

}  // extern "C"
