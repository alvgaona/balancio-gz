// The policy network: backpropagation against finite differences, and the
// file round trip.
#include <gtest/gtest.h>

#include <sstream>

#include "balancio_nmpc/policy.hpp"

using balancio_nmpc::Matrix;
using balancio_nmpc::Mlp;

TEST(Policy, BackwardMatchesFiniteDifferences) {
  std::mt19937 rng(1);
  Mlp net({5, 8, 8, 3}, rng, 1.0f);
  const Matrix x = Matrix::Random(5, 7);
  // loss = 0.5 |y|^2, so d loss / d y = y
  auto loss = [&] { return 0.5 * net.forward(x).cast<double>().squaredNorm(); };
  const Eigen::VectorXf g = net.backward(net.forward(x));
  const float h = 1e-2f;  // large: the network is in single precision
  for (int i = 0; i < net.theta.size(); ++i) {
    const float t = net.theta[i];
    net.theta[i] = t + h;
    const double up = loss();
    net.theta[i] = t - h;
    const double down = loss();
    net.theta[i] = t;
    EXPECT_NEAR(g[i], (up - down) / (2 * h), 2e-2 * std::max(1.0f, std::fabs(g[i]))) << i;
  }
}

TEST(Policy, SaveLoadRoundTrip) {
  std::mt19937 rng(2);
  Mlp net({balancio_nmpc::NOBS, 16, balancio_nmpc::NU}, rng, 1.0f);
  std::stringstream file;
  net.save(file);
  Mlp copy = Mlp::load(file);
  ASSERT_TRUE(file);
  EXPECT_EQ(copy.sizes, net.sizes);
  EXPECT_EQ(copy.theta, net.theta);
}
