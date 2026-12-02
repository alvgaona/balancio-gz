// Monte Carlo comparison of the NMPC and neural-network policies (train_ppo):
// every controller runs the same random episodes (no ROS, no Gazebo).
//
// usage: monte_carlo <balancio.yaml> [option=value...] [policy...]
//
// An episode is 10 s on a plant with every parameter off by up to +-spread:
// start leaning (up to 0.3 rad), a new random command every 2.5 s (the first:
// stand still) and one shove, a jump in pitch rate. Scored on the true state
// with the NMPC stage cost at its default weights, whatever the options.
//
//   episodes=300 seed=1 spread=0.1
//   max_speed=0.3 max_yaw_rate=1.5   command range [m/s, rad/s]: what the motors
//                 deliver on every plant. At 0.4 and 2 (the range the policies
//                 train on) the NMPC falls in a few episodes of a hundred
//   lead=0        how far the reference may lead the robot [m], and 3x that in
//                 heading [rad]; 0: no limit. The node: 0.2 (max_position_lead)
//   push=1        largest shove [rad/s]
//   backlash=0    gearbox free play, half of the total [rad]
//   deadzone=0    duty lost before the motors turn
//   sag=0         fraction of the battery voltage lost
//   ekf=0         1: the controllers get the IMU-only EKF's estimate, not the true state
//   pitch_bias=0  largest IMU pitch offset [rad] (with ekf)
//   delay=0       from the measurement to the duty at the motors [ms], in steps of 5
//   predict=0     1: the controllers get the state predicted for the end of the delay
//   horizon=10 rti=1 r_rate=0.006   the NMPC
//
// None of backlash, dead zone, sag, bias or delay is in any controller's model.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <map>
#include <random>
#include <string>
#include <vector>

#include "balancio_nmpc/ekf.hpp"
#include "balancio_nmpc/model.hpp"
#include "balancio_nmpc/nmpc.hpp"
#include "balancio_nmpc/policy.hpp"

using namespace balancio_nmpc;

namespace {

constexpr int SUB = 4;  // plant steps per control period: the resolution of the delay
constexpr double DURATION = 10.0, COMMAND_PERIOD = 2.5, FALL_ANGLE = 1.0;
// IMU noise std [theta, psi, dtheta, dpsi]: what the EKF assumes (its r).
constexpr double IMU_NOISE[4] = {3e-3, 1e-2, 5e-3, 5e-3};

struct Controller {
  std::string name;
  std::function<void()> reset;
  // state, horizon + 1 reference states, previous duty -> duty
  std::function<Input(const State &, const std::vector<State> &, const Input &)> duty;
  Controller(std::string n, std::function<void()> r, decltype(duty) d)
      : name(std::move(n)), reset(std::move(r)), duty(std::move(d)) {}
  std::vector<double> cost;  // mean stage cost of each episode
  double pitch2 = 0, verr2 = 0, du2 = 0;
  long steps = 0;
  int falls = 0;
};

// Orientation (x, y, z, w) of the robot at pitch theta and yaw psi, no roll.
std::array<double, 4> imu_quat(double theta, double psi) {
  const double sp = std::sin(theta / 2), cp = std::cos(theta / 2);
  const double sy = std::sin(psi / 2), cy = std::cos(psi / 2);
  return {-sp * sy, sp * cy, cp * sy, cp * cy};
}

}  // namespace

int main(int argc, char **argv) {
  const std::map<std::string, double> defaults{
      {"episodes", 300}, {"seed", 1},     {"spread", 0.1},   {"max_speed", 0.3},
      {"max_yaw_rate", 1.5}, {"lead", 0},  {"push", 1},       {"backlash", 0},
      {"deadzone", 0},   {"sag", 0},      {"ekf", 0},        {"pitch_bias", 0},
      {"delay", 0},      {"predict", 0},  {"horizon", 10},   {"rti", 1},
      {"r_rate", 0.006}};
  auto o = defaults;
  std::vector<std::string> files;
  for (int i = 2; i < argc; ++i) {
    const std::string a = argv[i];
    const auto eq = a.find('=');
    if (eq == std::string::npos) {
      files.push_back(a);
    } else if (o.count(a.substr(0, eq))) {
      o[a.substr(0, eq)] = std::atof(a.c_str() + eq + 1);
    } else {
      argc = 1;  // unknown option
    }
  }
  const NmpcConfig score;  // the stage cost every controller is scored on
  const double dt = score.dt, h = dt / SUB;
  const int delay = std::lround(o["delay"] * 1e-3 / h);  // in plant steps
  if (argc < 2 || delay < 0 || delay > SUB || std::fabs(delay * h - o["delay"] * 1e-3) > 1e-9) {
    std::fprintf(stderr, "usage: %s <balancio.yaml> [option=value...] [policy...]\n"
                         "options (delay: 0 to %g ms in steps of %g):",
                 argv[0], dt * 1e3, h * 1e3);
    for (const auto &[key, value] : defaults) std::fprintf(stderr, " %s=%g", key.c_str(), value);
    std::fprintf(stderr, "\n");
    return 2;
  }
  {  // self-check: the EKF must read back the pose the IMU sample is made from
    const auto q = imu_quat(0.3, 1.0);
    const auto e = quat_to_euler(q[0], q[1], q[2], q[3]);
    if (std::fabs(e[0]) + std::fabs(e[1] - 0.3) + std::fabs(e[2] - 1.0) > 1e-12) std::abort();
  }
  Params P = Params::from_yaml(argv[1]);
  P.backlash = 0.0;  // the controllers' model
  const bool use_ekf = o["ekf"], predict = o["predict"];
  const double lead = o["lead"];
  const double ahead = predict ? delay * h : 0.0;
  const auto motor = [&](double u) {  // the duty the motor gets out of duty u
    return (1.0 - o["sag"]) * std::copysign(std::max(std::fabs(u) - o["deadzone"], 0.0), u);
  };

  NmpcConfig cfg;
  cfg.horizon = o["horizon"];
  cfg.rti = o["rti"];
  cfg.r_rate = {o["r_rate"], o["r_rate"]};
  Nmpc mpc(P, cfg);
  int failures = 0;
  std::vector<Mlp> nets;
  for (const std::string &f : files) {
    std::ifstream in(f);
    nets.push_back(Mlp::load(in));
    if (!in) {
      std::fprintf(stderr, "cannot read the policy %s\n", f.c_str());
      return 1;
    }
  }
  std::vector<Controller> controllers;
  controllers.emplace_back("NMPC", [&] { mpc.reset(); },
                           [&](const State &x, const std::vector<State> &ref, const Input &u) {
                             const auto sol = mpc.solve(x, ref, u);
                             failures += !sol.success();
                             return sol.u;
                           });
  for (size_t i = 0; i < nets.size(); ++i)
    controllers.emplace_back(
        files[i], [] {}, [&nets, i](const State &x, const std::vector<State> &ref, const Input &u) {
          return policy_duty(nets[i], x, ref[0], u);
        });

  Plant nominal(P, h, 1);  // the controllers' model, for the prediction over the delay
  const int steps = DURATION / dt;
  std::vector<State> ref(cfg.horizon + 1);
  for (int ep = 0; ep < static_cast<int>(o["episodes"]); ++ep) {
    std::mt19937 rng(static_cast<unsigned>(o["seed"]) * 1000003u + ep);
    auto uni = [&](double a) { return std::uniform_real_distribution<double>(-a, a)(rng); };
    Params p = P;
    for (double *f : {&p.d, &p.l, &p.r, &p.mb, &p.mw, &p.J, &p.K, &p.I1, &p.I2, &p.I3, &p.calpha,
                      &p.max_torque, &p.motor_no_load_speed, &p.motor_inertia})
      *f *= 1.0 + uni(o["spread"]);
    p.backlash = o["backlash"];
    Plant plant(p, h, 5);  // 1 ms per RK4 step, for the gear mesh
    const double pitch0 = uni(0.3), gap = uni(1.0), bias = uni(o["pitch_bias"]);
    const double kick = uni(o["push"]);
    const int kick_step = (5.0 + uni(4.0)) / dt;
    std::array<std::array<double, 2>, static_cast<int>(DURATION / COMMAND_PERIOD)> cmd{};
    for (size_t i = 1; i < cmd.size(); ++i)
      if (uni(1.0) > -0.4) cmd[i] = {uni(o["max_speed"]), uni(o["max_yaw_rate"])};  // else stop
    const unsigned noise_seed = rng();

    for (Controller &c : controllers) {
      c.reset();
      std::mt19937 noise_rng(noise_seed);  // the same noise for every controller
      std::normal_distribution<double> normal;
      auto noise = [&](int i) { return IMU_NOISE[i] * normal(noise_rng); };
      ImuEkf ekf(dt);
      Plant::State z = plant.start({0.0, pitch0, 0.0, 0.0, 0.0, 0.0}, gap);
      Input u{}, u_before{}, u_motor{};  // last duty sent, the one before, the one in force
      double x_ref = 0.0, psi_ref = 0.0, cost = 0.0;
      int k = 0;
      for (; k < steps; ++k) {
        const double t = k * dt;
        if (k == kick_step) z[4] += kick;
        State x;
        std::copy_n(z.begin(), NX, x.begin());
        if (std::fabs(x[1]) > FALL_ANGLE) {
          ++c.falls;
          break;
        }
        const double v = cmd[t / COMMAND_PERIOD][0], w = cmd[t / COMMAND_PERIOD][1];

        // What the controller knows: the state now, or `ahead`, when its duty
        // reaches the motors (until then they keep the last duty sent).
        State xc;
        if (use_ekf) {
          ekf.update_imu(imu_quat(x[1] + bias + noise(0), x[2] + noise(1)),
                         {0.0, x[4] + noise(2), (x[5] + noise(3)) * std::cos(x[1])}, t);
          xc = ekf.step(t + ahead);
        } else {
          Plant::State zp = z;
          for (int s = 0; s < (predict ? delay : 0); ++s) nominal.step(zp, u);
          std::copy_n(zp.begin(), NX, xc.begin());
        }
        if (lead > 0.0) {
          x_ref = std::clamp(x_ref, xc[0] - lead, xc[0] + lead);
          psi_ref = std::clamp(psi_ref, xc[2] - 3 * lead, xc[2] + 3 * lead);
        }
        for (int j = 0; j <= cfg.horizon; ++j) {
          const double tj = ahead + j * dt;
          ref[j] = {x_ref + v * tj, 0.0, psi_ref + w * tj, v, 0.0, w};
        }
        const Input u_new = c.duty(xc, ref, u);

        const State now{x_ref, 0.0, psi_ref, v, 0.0, w};
        for (int j = 0; j < NX; ++j) cost += score.q[j] * (x[j] - now[j]) * (x[j] - now[j]);
        for (int j = 0; j < NU; ++j) {
          const double du = u_new[j] - u[j];
          cost += score.r[j] * u_new[j] * u_new[j] + score.r_rate[j] * du * du;
          c.du2 += du * du / NU;
        }
        c.pitch2 += x[1] * x[1];
        c.verr2 += (x[3] - v) * (x[3] - v);

        if (use_ekf) ekf.set_input(t + delay * h, u_new);
        u_before = u;
        u = u_new;
        for (int s = 0; s < SUB; ++s) {
          if (s == delay % SUB) u_motor = delay < SUB ? u : u_before;
          plant.step(z, {motor(u_motor[0]), motor(u_motor[1])});
        }
        x_ref += v * dt;
        psi_ref += w * dt;
      }
      c.cost.push_back(cost / std::max(k, 1));
      c.steps += k;
    }
  }

  for (const auto &[key, value] : o)
    if (value != defaults.at(key)) std::printf("%s=%g ", key.c_str(), value);
  std::printf("\n| controller | falls | cost median | cost p95 | cost max | RMS pitch [deg] |"
              " speed err [m/s] | RMS duty step |\n|---|---|---|---|---|---|---|---|\n");
  for (Controller &c : controllers) {
    std::sort(c.cost.begin(), c.cost.end());
    const size_t n = c.cost.size();
    std::printf("| %s | %d/%zu | %.3f | %.3f | %.3f | %.2f | %.4f | %.4f |\n", c.name.c_str(),
                c.falls, n, c.cost[n / 2], c.cost[n * 95 / 100], c.cost.back(),
                std::sqrt(c.pitch2 / c.steps) * 180 / M_PI, std::sqrt(c.verr2 / c.steps),
                std::sqrt(c.du2 / c.steps));
  }
  if (failures) std::printf("NMPC solver failures: %d\n", failures);
  return 0;
}
