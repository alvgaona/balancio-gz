// Solve-time benchmark of the NMPC, SQP vs SQP-RTI over horizons, in closed
// loop on a mismatched plant (no ROS, no Gazebo).
//
// usage: bench_nmpc <balancio.yaml> [runs] [initial pitch, rad] [backlash, rad] [policy...]
//
// With policy files (from train_ppo), each neural-network policy runs the
// same scenario as one more row; its "solve" is one forward pass. With
// backlash, the plant gets that much gearbox free play (half of the total),
// which no controller here models.
//
// Scenario (as test_nmpc's closed loop): plant parameters off by +-10 %,
// start leaning (0.3 rad by default), then drive at 0.3 m/s and turn at 0.5 rad/s from
// 3 s to 8 s. Only the solves are timed. Recovery: the first 3 s. Stage cost:
// the mean NMPC stage cost, what every controller here minimizes.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <memory>
#include <vector>

#include "balancio_nmpc/model.hpp"
#include "balancio_nmpc/nmpc.hpp"
#include "balancio_nmpc/policy.hpp"

using namespace balancio_nmpc;
using State = std::array<double, NX>;
using Input = std::array<double, NU>;

namespace {

Params mismatched(Params p) {
  double *f[] = {&p.d, &p.l, &p.r, &p.mb, &p.mw, &p.J, &p.K, &p.I1, &p.I2, &p.I3,
                 &p.calpha, &p.max_torque, &p.motor_no_load_speed, &p.motor_inertia};
  for (int i = 0; i < 14; ++i) *f[i] *= (i % 2) ? 1.1 : 0.9;
  return p;
}

struct Move {
  Input u;
  int iterations;
  bool success;
};
// x, N + 1 reference states, previous duty -> duty
using Controller = std::function<Move(const State &, const std::vector<State> &, const Input &)>;

// One table row: the scenario, `runs` times, each with a fresh controller.
void bench(const char *name, int N, const Params &P, int runs, double pitch0, double backlash,
           const std::function<Controller()> &make) {
  const NmpcConfig c;  // the stage cost both controllers are scored on
  const double dt = c.dt, max_duty = c.max_duty;
  Params plant_params = mismatched(P);
  plant_params.backlash = backlash;
  Plant plant(plant_params, dt, 20);
  std::vector<double> ms;
  double iters = 0, pitch2 = 0, verr2 = 0, rec2 = 0, rec_max = 0, sat = 0, cost = 0, du2 = 0;
  int n_late = 0, n_rec = 0, failures = 0;
  for (int run = 0; run < runs; ++run) {
    const Controller control = make();
    Plant::State z = plant.start({0.0, pitch0, 0.0, 0.0, 0.0, 0.0});
    State x;
    std::copy_n(z.begin(), NX, x.begin());
    Input u{0.0, 0.0};
    double x_ref = 0.0, psi_ref = 0.0;
    for (int i = 0; i < static_cast<int>(8.0 / dt); ++i) {
      const double t = i * dt;
      const double v = t > 3.0 ? 0.3 : 0.0, w = t > 3.0 ? 0.5 : 0.0;
      std::vector<State> ref(N + 1);
      for (int k = 0; k <= N; ++k) ref[k] = {x_ref + v * k * dt, 0.0, psi_ref + w * k * dt, v, 0.0, w};
      const auto t0 = std::chrono::steady_clock::now();
      const Move move = control(x, ref, u);
      ms.push_back(
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
      iters += move.iterations;
      failures += !move.success;
      for (int j = 0; j < NU; ++j) {
        const double du = move.u[j] - u[j];
        cost += c.r[j] * move.u[j] * move.u[j] + c.r_rate[j] * du * du;
        du2 += du * du / NU;
      }
      for (int j = 0; j < NX; ++j) cost += c.q[j] * (x[j] - ref[0][j]) * (x[j] - ref[0][j]);
      u = move.u;
      sat += std::fabs(u[0]) > max_duty - 1e-3;
      plant.step(z, u);
      std::copy_n(z.begin(), NX, x.begin());
      x_ref += v * dt;
      psi_ref += w * dt;
      if (t < 3.0) {  // recovering from the initial lean
        rec2 += x[1] * x[1];
        rec_max = std::max(rec_max, std::fabs(x[3]));
        ++n_rec;
      }
      if (t > 4.0) {  // settled on the drive command
        pitch2 += x[1] * x[1];
        verr2 += (x[3] - v) * (x[3] - v);
        ++n_late;
      }
    }
  }
  std::sort(ms.begin(), ms.end());
  double mean = 0;
  for (double m : ms) mean += m;
  mean /= ms.size();
  std::printf("| %s | %d | %.4f | %.4f | %.4f | %.2f | %.2f | %.4f | %.2f | %.3f | %.1f %% | %.3f | %.4f |%s\n",
              name, N, mean, ms[ms.size() * 99 / 100], ms.back(), iters / ms.size(),
              std::sqrt(pitch2 / n_late) * 180 / M_PI, std::sqrt(verr2 / n_late),
              std::sqrt(rec2 / n_rec) * 180 / M_PI, rec_max, 100.0 * sat / ms.size(),
              cost / ms.size(), std::sqrt(du2 / ms.size()),
              failures ? " solver failures!" : "");
}

}  // namespace

int main(int argc, char **argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: %s <balancio.yaml> [runs] [initial pitch] [backlash] [policy...]\n",
                 argv[0]);
    return 2;
  }
  const Params P = Params::from_yaml(argv[1]);
  const int runs = argc > 2 ? std::atoi(argv[2]) : 5;
  const double pitch0 = argc > 3 ? std::atof(argv[3]) : 0.3;
  const double backlash = argc > 4 ? std::atof(argv[4]) : 0.0;

  std::printf("| solver | N | mean [ms] | p99 [ms] | max [ms] | iters | RMS pitch [deg] |"
              " speed err [m/s] | recovery RMS pitch [deg] | recovery max speed [m/s] |"
              " saturated | stage cost | RMS duty step |\n"
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|\n");
  for (bool rti : {false, true}) {
    for (int N : {25, 15, 10}) {
      NmpcConfig cfg;
      cfg.rti = rti;
      cfg.horizon = N;
      bench(rti ? "RTI" : "SQP", N, P, runs, pitch0, backlash, [&]() -> Controller {
        auto mpc = std::make_shared<Nmpc>(P, cfg);
        return [mpc](const State &x, const std::vector<State> &ref, const Input &u) {
          const auto sol = mpc->solve(x, ref, u);
          return Move{sol.u, sol.iterations, sol.success()};
        };
      });
    }
  }
  for (int i = 5; i < argc; ++i) {
    std::ifstream in(argv[i]);
    Mlp pi = Mlp::load(in);
    if (!in) {
      std::fprintf(stderr, "cannot read the policy %s\n", argv[i]);
      return 1;
    }
    bench(argv[i], 0, P, runs, pitch0, backlash, [&]() -> Controller {
      return [&pi](const State &x, const std::vector<State> &ref, const Input &u) {
        return Move{policy_duty(pi, x, ref[0], u), 0, true};
      };
    });
  }
  return 0;
}
