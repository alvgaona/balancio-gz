// PPO training of the neural-network policy (policy.hpp) on the CasADi model:
// no ROS, no Gazebo, one thread.
//
// usage: train_ppo <balancio.yaml> <policy out> [million steps] [seed] [max backlash, rad] [ekf, 0|1]
//
// With a max backlash, each plant also gets gearbox backlash up to it (several
// times slower to simulate). The policy doesn't see the rotors. With ekf, the
// policy sees the IMU-only EKF's estimate, as in the node, not the true state.
//
// Each environment is the model with every parameter off by up to +-15 %, so
// the policy has to work on a plant it doesn't know exactly. The reward is
// minus the NMPC stage cost (NmpcConfig), plus a cost for falling: the policy
// optimizes what the NMPC optimizes. Score the result with monte_carlo (many
// random episodes) or bench_nmpc (one scenario); runs differ by seed (median
// stage cost 0.30 to 0.45 over eight in monte_carlo, the NMPC 0.21).
#include <casadi/casadi.hpp>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <numeric>
#include <random>
#include <vector>

#include "balancio_nmpc/model.hpp"
#include "balancio_nmpc/nmpc.hpp"
#include "balancio_nmpc/policy.hpp"
#include "imu.hpp"

using namespace balancio_nmpc;

namespace {

constexpr int ENVS = 512, STEPS = 64, EPOCHS = 5, BATCH = 2048, PLANTS = 64;
constexpr float GAMMA = 0.995f, LAMBDA = 0.95f, CLIP = 0.2f, LR = 3e-4f;
// Reward: -(1 - GAMMA) cost, so a return is a discounted mean stage cost and
// falling costs as much as paying FALL_COST per step forever. A fixed reward
// scale breaks at long horizons: falling at once gets cheaper than surviving.
constexpr double REWARD_SCALE = 1.0 - GAMMA, FALL_COST = 10.0;
constexpr double FALL_ANGLE = 1.0;  // as fall_angle in mpc.yaml
// Command range, inside what the motors can deliver on every plant (the node
// allows 0.6 m/s and 3 rad/s): a reference the robot can't follow runs away,
// and those errors drown out the tracking the policy has to learn.
constexpr double MAX_SPEED = 0.4, MAX_YAW_RATE = 2.0;
constexpr double EVENT_RATE = 1.0 / 400;  // new command (and maybe state), per step

struct Env {
  Plant::State z{};  // the robot state x, then the plant's rotors
  Input u{};         // last duty sent
  State ref{};       // [x_ref, 0, psi_ref, v, 0, w]
  // With the EKF in the loop: the filter, its clock and its estimate of x.
  ImuEkf ekf{NmpcConfig().dt};
  double t = 0.0;
  State est{};
  State x() const {
    State s;
    std::copy_n(z.begin(), NX, s.begin());
    return s;
  }
};

struct Adam {
  Eigen::ArrayXf m, v;
  int t = 0;
  void step(Eigen::VectorXf &theta, Eigen::VectorXf g, float lr) {
    if (const float n = g.norm(); n > 0.5f) g *= 0.5f / n;  // gradient clipping
    if (t == 0) m = v = Eigen::ArrayXf::Zero(g.size());
    ++t;
    m = 0.9f * m + 0.1f * g.array();
    v = 0.999f * v + 0.001f * g.array().square();
    theta.array() -= lr * (m / (1 - std::pow(0.9f, t))) /
                     ((v / (1 - std::pow(0.999f, t))).sqrt() + 1e-5f);
  }
};

}  // namespace

int main(int argc, char **argv) {
  if (argc < 3) {
    std::fprintf(stderr,
                 "usage: %s <balancio.yaml> <policy out> [million steps] [seed] [max backlash] [ekf]\n",
                 argv[0]);
    return 2;
  }
  const Params P = Params::from_yaml(argv[1]);
  const int iters = (argc > 3 ? std::atof(argv[3]) : 50.0) * 1e6 / (ENVS * STEPS);
  std::mt19937 rng(argc > 4 ? std::atoi(argv[4]) : 0);
  const double max_backlash = argc > 5 ? std::atof(argv[5]) : 0.0;
  const bool use_ekf = argc > 6 && std::atoi(argv[6]);
  const NmpcConfig cfg;  // cost weights and dt

  auto uni = [&](double a) { return std::uniform_real_distribution<double>(-a, a)(rng); };
  auto chance = [&](double p) { return std::uniform_real_distribution<double>()(rng) < p; };
  std::normal_distribution<float> normal;

  std::vector<Plant> plants;
  for (int i = 0; i < PLANTS; ++i) {
    Params p = P;
    for (double *f : {&p.d, &p.l, &p.r, &p.mb, &p.mw, &p.J, &p.K, &p.I1, &p.I2, &p.I3, &p.calpha,
                      &p.max_torque, &p.motor_no_load_speed, &p.motor_inertia})
      *f *= 1.0 + uni(0.15);
    if (max_backlash > 0.0) p.backlash = max_backlash * (0.5 + uni(0.5));
    plants.emplace_back(p, cfg.dt, max_backlash > 0.0 ? 10 : 2);
  }

  auto command = [&](Env &e) {
    const bool stop = chance(0.3);
    e.ref[3] = stop ? 0.0 : uni(MAX_SPEED);
    e.ref[5] = stop ? 0.0 : uni(MAX_YAW_RATE);
  };
  auto reset = [&](Env &e, const Plant &plant) {  // leaning, moving and off the reference
    State x{0.0, uni(0.5), 0.0, uni(0.5), uni(1.0), uni(1.0)};
    if (use_ekf) x[3] = 0.0;  // the EKF starts at rest, as the robot does
    e.z = plant.start(x, max_backlash > 0.0 ? uni(1.0) : 0.0);
    e.u = {0.0, 0.0};
    e.ref = {uni(0.2), 0.0, uni(0.5), 0.0, 0.0, 0.0};
    command(e);
    if (use_ekf) {
      e.ekf = ImuEkf(cfg.dt);
      e.t = 0.0;
      feed_imu(e.ekf, x, e.t, rng);
      e.est = e.ekf.step(e.t);
    }
  };
  // What the policy sees of an environment.
  auto see = [&](const Env &e) { return observe(use_ekf ? e.est : e.x(), e.ref, e.u); };
  std::vector<Env> envs(ENVS);
  for (int i = 0; i < ENVS; ++i) reset(envs[i], plants[i % PLANTS]);

  Mlp actor({NOBS, 64, 64, NU}, rng, 0.01f), critic({NOBS, 64, 64, 1}, rng, 1.0f);
  Eigen::VectorXf log_std = Eigen::VectorXf::Constant(NU, std::log(0.5f));
  Adam actor_opt, critic_opt, std_opt;

  const int M = ENVS * STEPS;  // samples per iteration, k = t * ENVS + env
  Matrix O(NOBS, M), A(NU, M), Op(NOBS, M), Ap(NU, M), obs(NOBS, ENVS);
  Eigen::ArrayXf logp(M), val(M), vnext(M), rew(M), adv(M), ret(M), logpp(M), advp(M), retp(M);
  std::vector<char> cut(M), fell(ENVS);
  std::vector<int> perm(M);
  std::iota(perm.begin(), perm.end(), 0);

  const auto t0 = std::chrono::steady_clock::now();
  double cost_sum = 0;
  int falls = 0, logged = 0;  // since the last report
  for (int iter = 0; iter < iters; ++iter) {
    const float lr = LR * (1.0f - float(iter) / iters);
    Eigen::ArrayXf sigma = log_std.array().exp();

    // Rollout.
    for (int i = 0; i < ENVS; ++i) obs.col(i) = see(envs[i]);
    for (int t = 0; t < STEPS; ++t) {
      const Matrix mu = actor.forward(obs);
      O.middleCols(t * ENVS, ENVS) = obs;
      val.segment(t * ENVS, ENVS) = critic.forward(obs).row(0).transpose();
      for (int i = 0; i < ENVS; ++i) {
        Env &e = envs[i];
        const int k = t * ENVS + i;
        Input u;
        double cost = 0;
        logp[k] = 0;
        for (int j = 0; j < NU; ++j) {
          const float eps = normal(rng);
          A(j, k) = mu(j, i) + sigma[j] * eps;
          logp[k] += -0.5f * eps * eps - log_std[j] - 0.9189385f;  // log sqrt(2 pi)
          u[j] = std::clamp<double>(A(j, k), -cfg.max_duty, cfg.max_duty);
          cost += cfg.r[j] * u[j] * u[j] + cfg.r_rate[j] * (u[j] - e.u[j]) * (u[j] - e.u[j]);
        }
        if (use_ekf) e.ekf.set_input(e.t, u);
        plants[i % PLANTS].step(e.z, u);
        e.u = u;
        if (use_ekf) {
          e.t += cfg.dt;
          feed_imu(e.ekf, e.x(), e.t, rng);
          e.est = e.ekf.step(e.t);
        }
        // Not clamped to the robot as the node does (max_position_lead): once
        // clamped, lagging costs the same at any speed and the policy settles for it.
        e.ref[0] += e.ref[3] * cfg.dt;
        e.ref[2] += e.ref[5] * cfg.dt;
        // The cost is on the true state, but for the position with the EKF:
        // the reference lives in the estimate's frame, as in the node, and the
        // true position drifts from it unseen (0.3 m and most of the cost).
        State s = e.x();
        if (use_ekf) s[0] = e.est[0];
        for (int j = 0; j < NX; ++j) cost += cfg.q[j] * (s[j] - e.ref[j]) * (s[j] - e.ref[j]);
        fell[i] = std::fabs(e.z[1]) > FALL_ANGLE;
        rew[k] = -REWARD_SCALE * cost - (fell[i] ? FALL_COST : 0.0);
        cost_sum += cost;
        falls += fell[i];
        obs.col(i) = see(e);
      }
      // Value of where each step ended, before an event moves the state or
      // the command: events aren't the policy's doing, so the advantage
      // estimate stops at them (cut) and bootstraps from here.
      const Matrix vn = critic.forward(obs);
      for (int i = 0; i < ENVS; ++i) {
        const int k = t * ENVS + i;
        vnext[k] = fell[i] ? 0.0f : vn(0, i);
        cut[k] = fell[i] || chance(EVENT_RATE);
        if (!cut[k]) continue;
        if (fell[i] || chance(0.5))
          reset(envs[i], plants[i % PLANTS]);
        else
          command(envs[i]);
        obs.col(i) = see(envs[i]);
      }
    }

    // Generalized advantage estimation.
    for (int i = 0; i < ENVS; ++i) {
      float a = 0;
      for (int t = STEPS - 1; t >= 0; --t) {
        const int k = t * ENVS + i;
        a = rew[k] + GAMMA * vnext[k] - val[k] + (cut[k] ? 0.0f : GAMMA * LAMBDA * a);
        adv[k] = a;
        ret[k] = a + val[k];
      }
    }

    // Policy and value updates.
    for (int epoch = 0; epoch < EPOCHS; ++epoch) {
      std::shuffle(perm.begin(), perm.end(), rng);
      for (int j = 0; j < M; ++j) {
        Op.col(j) = O.col(perm[j]);
        Ap.col(j) = A.col(perm[j]);
        logpp[j] = logp[perm[j]];
        advp[j] = adv[perm[j]];
        retp[j] = ret[perm[j]];
      }
      for (int s = 0; s + BATCH <= M; s += BATCH) {
        const Matrix ob = Op.middleCols(s, BATCH);
        sigma = log_std.array().exp();
        const Eigen::ArrayXXf z =
            (Ap.middleCols(s, BATCH) - actor.forward(ob)).array().colwise() / sigma;
        const Eigen::ArrayXf lp = -0.5f * z.square().colwise().sum().transpose() -
                                  log_std.sum() - NU * 0.9189385f;
        const Eigen::ArrayXf ratio = (lp - logpp.segment(s, BATCH)).exp();
        Eigen::ArrayXf a = advp.segment(s, BATCH);
        a -= a.mean();
        a /= std::sqrt(a.square().mean()) + 1e-8f;
        // Loss -mean(min(ratio a, clip(ratio) a)): no gradient where clipped.
        const Eigen::ArrayXf clipped = ratio.max(1 - CLIP).min(1 + CLIP) * a;
        const Eigen::ArrayXf dlp = (ratio * a <= clipped).select(-ratio * a / BATCH, 0.0f);
        // d logp / d mu = z / sigma,  d logp / d log_std = z^2 - 1
        const Matrix dmu = (z.colwise() / sigma).rowwise() * dlp.transpose();
        const Eigen::VectorXf dls = ((z.square() - 1).rowwise() * dlp.transpose()).rowwise().sum();
        actor_opt.step(actor.theta, actor.backward(dmu), lr);
        std_opt.step(log_std, dls, lr);

        // Value loss 0.5 mean((V - return)^2).
        const Matrix dv = (critic.forward(ob).array().row(0) -
                           retp.segment(s, BATCH).transpose()) / float(BATCH);
        critic_opt.step(critic.theta, critic.backward(dv), lr);
      }
    }

    if ((iter + 1) % 10 == 0 || iter + 1 == iters) {
      std::ofstream out(argv[2]);
      actor.save(out);
      std::printf("%7.2f M steps | cost/step %8.3f | falls/1000 steps %6.3f | sigma %.3f | %4.0f s\n",
                  (iter + 1) * M * 1e-6, cost_sum / (double(iter + 1 - logged) * M),
                  falls / (double(iter + 1 - logged) * M) * 1e3,
                  log_std.array().exp().mean(),
                  std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
      std::fflush(stdout);
      cost_sum = falls = 0;
      logged = iter + 1;
    }
  }
  return 0;
}
