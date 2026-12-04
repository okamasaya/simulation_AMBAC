// ambac core, C++ side (not part of the ABI; use ambac.h across languages).
#pragma once

#include <map>
#include <optional>
#include <string>

namespace ambac {

struct JointLimit {
  double torque;  // N m
  double speed;   // rad/s

  // Same definition as the Python JointLimit.margin.
  double margin(double tau, double qd) const;
};

class LimitList {
 public:
  // Returns false if the joint is already registered or a limit is not positive.
  bool add(const std::string& joint, double torque, double speed);
  std::optional<JointLimit> get(const std::string& joint) const;
  int size() const { return static_cast<int>(limits_.size()); }

 private:
  std::map<std::string, JointLimit> limits_;
};

}  // namespace ambac
