#include "balancio_nmpc/model.hpp"

#include <yaml-cpp/yaml.h>

#include <limits>

namespace balancio_nmpc {

using casadi::SX;

Params Params::from_yaml(const std::string &path) {
  const YAML::Node y = YAML::LoadFile(path);
  auto get = [&](const char *key) { return y[key].as<double>(); };
  Params p{};
  p.d = get("d");
  p.l = get("l");
  p.r = get("r");
  p.mb = get("mb");
  p.mw = get("mw");
  p.J = get("J");
  p.K = get("K");
  p.I1 = get("I1");
  p.I2 = get("I2");
  p.I3 = get("I3");
  p.calpha = get("calpha");
  p.max_torque = get("max_torque");
  p.motor_no_load_speed = get("motor_no_load_speed");
  p.motor_inertia = get("motor_inertia");
  p.g = y["g"] ? get("g") : 9.81;
  if (y["backlash"]) p.backlash = get("backlash");
  if (y["gear_stiffness"]) p.gear_stiffness = get("gear_stiffness");
  if (y["gear_damping"]) p.gear_damping = get("gear_damping");
  return p;
}

std::pair<SX, SX> wheel_speeds(const SX &state, const Params &p) {
  const SX dx = state(3), dtheta = state(4), dpsi = state(5);
  SX w_l = (dx - p.d / 2 * dpsi) / p.r - dtheta;
  SX w_r = (dx + p.d / 2 * dpsi) / p.r - dtheta;
  return {w_l, w_r};
}

std::pair<SX, SX> motor_torques(const SX &state, const SX &u, const Params &p) {
  auto [w_l, w_r] = wheel_speeds(state, p);
  const double k = p.max_torque / p.motor_no_load_speed;
  return {p.max_torque * u(0) - k * w_l, p.max_torque * u(1) - k * w_r};
}

SX continuous_dynamics(const SX &state, const SX &u, const Params &p) {
  const SX theta = state(1), dx = state(3), dtheta = state(4), dpsi = state(5);

  const SX s = sin(theta);
  const SX c = cos(theta);
  const double k = p.I3 - p.I1 - p.mb * p.l * p.l;
  const double r2 = p.r * p.r;
  const double d2 = p.d * p.d;

  // Mass matrix. The rotors add Jm (dx / r - dtheta)^2 + Jm (d dpsi / 2 r)^2
  // to the kinetic energy (two motors, relative wheel speeds).
  const double jm = p.motor_inertia;
  const double a11 = p.mb + 2 * p.mw + 2 * p.J / r2 + 2 * jm / r2;
  const SX a12 = p.mb * p.l * c - 2 * jm / p.r;
  const double a22 = p.I2 + p.mb * p.l * p.l + 2 * jm;
  const SX a33 = p.I3 + 2 * p.K + p.mw * d2 / 2 + (p.J + jm) * d2 / (2 * r2) - k * s * s;

  // Coriolis matrix
  const SX c12 = -p.mb * p.l * dtheta * s;
  const SX c13 = -p.mb * p.l * dpsi * s;
  const SX c23 = k * dpsi * s * c;
  const SX c31 = p.mb * p.l * dpsi * s;
  const SX c32 = -k * dpsi * s * c;
  const SX c33 = -k * dtheta * s * c;

  // Damping matrix
  const double d11 = 2 * p.calpha / r2;
  const double d12 = -2 * p.calpha / p.r;
  const double d22 = 2 * p.calpha;
  const double d33 = p.calpha * d2 / (2 * r2);

  auto [tau_l, tau_r] = motor_torques(state, u, p);

  // Right-hand side: B u - C q_dot - D q_dot - G
  const SX f1 = (tau_l + tau_r) / p.r - (c12 * dtheta + c13 * dpsi) - (d11 * dx + d12 * dtheta);
  const SX f2 = -(tau_l + tau_r) - c23 * dpsi - (d12 * dx + d22 * dtheta) + p.mb * p.l * p.g * s;
  const SX f3 = p.d / (2 * p.r) * (tau_r - tau_l) - (c31 * dx + c32 * dtheta + c33 * dpsi) -
                d33 * dpsi;

  // M is block diagonal: 2x2 (x, theta) and scalar (psi)
  const SX det = a11 * a22 - a12 * a12;
  const SX ddx = (a22 * f1 - a12 * f2) / det;
  const SX ddtheta = (-a12 * f1 + a11 * f2) / det;
  const SX ddpsi = f3 / a33;

  return SX::vertcat({dx, dtheta, dpsi, ddx, ddtheta, ddpsi});
}

casadi::Function make_dynamics_function(const Params &p) {
  const SX x = SX::sym("x", NX);
  const SX u = SX::sym("u", NU);
  return casadi::Function("f", {x, u}, {continuous_dynamics(x, u, p)}, {"x", "u"}, {"dx"});
}

SX rk4_step(const SX &x, const SX &u, const SX &h, const Params &p) {
  const SX k1 = continuous_dynamics(x, u, p);
  const SX k2 = continuous_dynamics(x + h / 2 * k1, u, p);
  const SX k3 = continuous_dynamics(x + h / 2 * k2, u, p);
  const SX k4 = continuous_dynamics(x + h * k3, u, p);
  return x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4);
}

casadi::Function make_rk4_function(const Params &p, double dt, int substeps) {
  const SX x = SX::sym("x", NX);
  const SX u = SX::sym("u", NU);
  SX xn = x;
  for (int i = 0; i < substeps; ++i) xn = rk4_step(xn, u, dt / substeps, p);
  return casadi::Function("F", {x, u}, {xn}, {"x", "u"}, {"x_next"});
}

namespace {

// dz/dt of the plant with backlash, z = [x; gap; w_m] (see Plant).
SX backlash_dynamics(const SX &z, const SX &u, const Params &p) {
  const SX x = z(casadi::Slice(0, NX));
  const SX gap = z(casadi::Slice(NX, NX + 2)), w_m = z(casadi::Slice(NX + 2, NX + 4));
  const auto [w_l, w_r] = wheel_speeds(x, p);
  const SX slip = w_m - SX::vertcat({w_l, w_r});  // d gap / dt

  // Gear mesh torque on the wheels: zero inside the gap, and the teeth push
  // but don't pull.
  const SX pen = fmax(gap - p.backlash, 0) + fmin(gap + p.backlash, 0);
  const SX mesh = p.gear_stiffness * pen + p.gear_damping * slip;
  const SX tau_c = if_else(pen > 0, fmax(mesh, 0), if_else(pen < 0, fmin(mesh, 0), 0));
  const SX tau_m = p.max_torque * (u - w_m / p.motor_no_load_speed);

  // The robot driven by the mesh torque: the model without its motors, where
  // "duty" is the wheel torque itself and the rotors are no longer part of it.
  Params body = p;
  body.max_torque = 1.0;
  body.motor_no_load_speed = std::numeric_limits<double>::infinity();
  body.motor_inertia = 0.0;
  return SX::vertcat({continuous_dynamics(x, tau_c, body), slip, (tau_m - tau_c) / p.motor_inertia});
}

}  // namespace

Plant::Plant(const Params &p, double dt, int substeps) : p_(p) {
  if (p.backlash > 0.0) {
    const SX z = SX::sym("z", NXP), u = SX::sym("u", NU);
    const double h = dt / substeps;
    SX zn = z;
    for (int i = 0; i < substeps; ++i) {
      const SX k1 = backlash_dynamics(zn, u, p);
      const SX k2 = backlash_dynamics(zn + h / 2 * k1, u, p);
      const SX k3 = backlash_dynamics(zn + h / 2 * k2, u, p);
      const SX k4 = backlash_dynamics(zn + h * k3, u, p);
      zn = zn + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4);
    }
    F_ = casadi::Function("F", {z, u}, {zn});
  } else {
    F_ = make_rk4_function(p, dt, substeps);  // reads and writes z[0..NX) only
  }
  arg_.resize(F_.sz_arg());
  res_.resize(F_.sz_res());
  iw_.resize(F_.sz_iw());
  w_.resize(F_.sz_w());
}

Plant::State Plant::start(const std::array<double, NX> &x, double gap) const {
  const auto [w_l, w_r] = wheel_speeds(SX(std::vector<double>(x.begin(), x.end())), p_);
  State z{};
  std::copy(x.begin(), x.end(), z.begin());
  z[NX] = z[NX + 1] = gap * p_.backlash;
  z[NX + 2] = static_cast<double>(w_l);
  z[NX + 3] = static_cast<double>(w_r);
  return z;
}

void Plant::step(State &z, const std::array<double, NU> &u) {
  State zn = z;
  arg_[0] = z.data();
  arg_[1] = u.data();
  res_[0] = zn.data();
  F_(arg_.data(), res_.data(), iw_.data(), w_.data(), 0);
  z = zn;
}

}  // namespace balancio_nmpc
