#include "ambac/limits.hpp"

#include <algorithm>
#include <cmath>

namespace ambac {

double JointLimit::margin(double tau, double qd) const {
  return std::min(1.0 - std::abs(tau) / torque, 1.0 - std::abs(qd) / speed);
}

bool LimitList::add(const std::string& joint, double torque, double speed) {
  if (!(torque > 0.0) || !(speed > 0.0)) return false;
  return limits_.emplace(joint, JointLimit{torque, speed}).second;
}

std::optional<JointLimit> LimitList::get(const std::string& joint) const {
  auto it = limits_.find(joint);
  if (it == limits_.end()) return std::nullopt;
  return it->second;
}

}  // namespace ambac
