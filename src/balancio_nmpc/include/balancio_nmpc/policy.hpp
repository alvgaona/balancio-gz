// Neural-network policy for Balancio, trained with PPO (tools/train_ppo.cpp)
// as an alternative to the NMPC, from the same information:
//
//   observation  [e; u_prev; v; w] / OBS_SCALE,  e = x - xref
//   duty         clip(mlp(observation), -1, 1)
//
// The dynamics don't depend on x or psi, and the NMPC reference is xref
// moving at (v, w), so (e, u_prev, v, w) is everything the NMPC sees too.
#pragma once

#include <Eigen/Dense>
#include <algorithm>
#include <array>
#include <istream>
#include <ostream>
#include <random>
#include <vector>

#include "balancio_nmpc/dims.hpp"

namespace balancio_nmpc {

constexpr int NOBS = NX + NU + 2;
constexpr float OBS_SCALE[NOBS] = {0.5f, 0.5f, 1.0f, 1.0f, 5.0f, 5.0f, 1.0f, 1.0f, 0.6f, 3.0f};

using Matrix = Eigen::MatrixXf;  // one sample per column

// Fully connected network: tanh hidden layers, linear output.
struct Mlp {
  std::vector<int> sizes;  // input, hidden..., output
  // Every layer as [W b], sizes[l + 1] x (sizes[l] + 1), one after another.
  Eigen::VectorXf theta;
  std::vector<Matrix> h;  // layer outputs of the last forward(), h[0] the input

  Mlp() = default;
  // Weights ~ N(0, 1 / inputs), the output layer scaled by out_scale.
  Mlp(std::vector<int> layer_sizes, std::mt19937 &rng, float out_scale) : sizes(layer_sizes) {
    theta.setZero(offset(layers()));
    std::normal_distribution<float> normal;
    for (int l = 0; l < layers(); ++l) {
      auto W = layer(theta, l).leftCols(sizes[l]);
      const float s = (l + 1 == layers() ? out_scale : 1.0f) / std::sqrt(float(sizes[l]));
      for (int i = 0; i < W.size(); ++i) W.data()[i] = s * normal(rng);
    }
  }

  int layers() const { return static_cast<int>(sizes.size()) - 1; }
  int offset(int l) const {
    int o = 0;
    for (int k = 0; k < l; ++k) o += sizes[k + 1] * (sizes[k] + 1);
    return o;
  }
  Eigen::Map<Matrix> layer(Eigen::VectorXf &v, int l) const {
    return {v.data() + offset(l), sizes[l + 1], sizes[l] + 1};
  }
  Eigen::Map<const Matrix> layer(const Eigen::VectorXf &v, int l) const {
    return {v.data() + offset(l), sizes[l + 1], sizes[l] + 1};
  }

  const Matrix &forward(const Matrix &x) {
    h.resize(sizes.size());
    h[0] = x;
    for (int l = 0; l < layers(); ++l) {
      const auto Wb = layer(theta, l);
      h[l + 1].noalias() = Wb.leftCols(sizes[l]) * h[l];
      h[l + 1].colwise() += Wb.col(sizes[l]);
      if (l + 1 < layers()) h[l + 1] = h[l + 1].array().tanh();
    }
    return h.back();
  }

  // d loss / d theta, from d loss / d output for the batch of the last forward().
  Eigen::VectorXf backward(Matrix d) const {
    Eigen::VectorXf g(theta.size());
    for (int l = layers() - 1; l >= 0; --l) {
      auto G = layer(g, l);
      G.leftCols(sizes[l]).noalias() = d * h[l].transpose();
      G.col(sizes[l]) = d.rowwise().sum();
      if (l == 0) break;
      const Matrix dh = layer(theta, l).leftCols(sizes[l]).transpose() * d;
      d = dh.array() * (1.0f - h[l].array().square());  // through the tanh
    }
    return g;
  }

  void save(std::ostream &out) const {
    out << sizes.size();
    for (int s : sizes) out << ' ' << s;
    out.precision(9);
    for (float t : theta) out << '\n' << t;
    out << '\n';
  }
  static Mlp load(std::istream &in) {
    Mlp m;
    size_t n = 0;
    in >> n;
    m.sizes.resize(n);
    for (int &s : m.sizes) in >> s;
    m.theta.resize(m.offset(m.layers()));
    for (float &t : m.theta) in >> t;
    return m;
  }
};

// xref: the reference state now, [x_ref, 0, psi_ref, v, 0, w].
inline Eigen::Matrix<float, NOBS, 1> observe(const std::array<double, NX> &x,
                                             const std::array<double, NX> &xref,
                                             const std::array<double, NU> &u_prev) {
  Eigen::Matrix<float, NOBS, 1> o;
  for (int i = 0; i < NX; ++i) o[i] = x[i] - xref[i];
  for (int i = 0; i < NU; ++i) o[NX + i] = u_prev[i];
  o[NX + NU] = xref[3];
  o[NX + NU + 1] = xref[5];
  for (int i = 0; i < NOBS; ++i) o[i] /= OBS_SCALE[i];
  return o;
}

// The policy's duty: same arguments as Nmpc::solve, with xref the first stage.
inline std::array<double, NU> policy_duty(Mlp &pi, const std::array<double, NX> &x,
                                          const std::array<double, NX> &xref,
                                          const std::array<double, NU> &u_prev) {
  const Matrix &y = pi.forward(observe(x, xref, u_prev));
  return {std::clamp<double>(y(0), -1.0, 1.0), std::clamp<double>(y(1), -1.0, 1.0)};
}

}  // namespace balancio_nmpc
