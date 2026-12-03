// The IMU of a simulated robot, for the tools that put the EKF in the loop.
#pragma once

#include <array>
#include <cmath>
#include <random>

#include "balancio_nmpc/ekf.hpp"

namespace balancio_nmpc {

// IMU noise std [theta, psi, dtheta, dpsi]: what the EKF assumes (its r).
constexpr double IMU_NOISE[4] = {3e-3, 1e-2, 5e-3, 5e-3};

// Orientation (x, y, z, w) of the robot at pitch theta and yaw psi, no roll.
inline std::array<double, 4> imu_quat(double theta, double psi) {
  const double sp = std::sin(theta / 2), cp = std::cos(theta / 2);
  const double sy = std::sin(psi / 2), cy = std::cos(psi / 2);
  return {-sp * sy, sp * cy, cp * sy, cp * cy};
}

// Give the EKF the noisy IMU sample of the robot in state x at time t.
// bias: pitch offset of the IMU [rad].
template <class Rng>
void feed_imu(ImuEkf &ekf, const State &x, double t, Rng &rng, double bias = 0.0) {
  std::normal_distribution<double> normal;
  double n[4];
  for (int i = 0; i < 4; ++i) n[i] = IMU_NOISE[i] * normal(rng);
  ekf.update_imu(imu_quat(x[1] + bias + n[0], x[2] + n[1]),
                 {0.0, x[4] + n[2], (x[5] + n[3]) * std::cos(x[1])}, t);
}

}  // namespace balancio_nmpc
