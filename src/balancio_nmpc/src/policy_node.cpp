// ROS 2 node: a neural-network policy from train_ppo (policy.hpp) balancing
// and driving Balancio, in place of the NMPC of mpc_node. Same topics, same
// estimator and reference (controller_node.hpp); node name balancio_policy.
//
// Parameter: policy_file, the policy to run (required).
#include "controller_node.hpp"

#include <fstream>

#include "balancio_nmpc/policy.hpp"

using namespace balancio_nmpc;

class BalancioPolicyNode : public ControllerNode {
 public:
  BalancioPolicyNode() : ControllerNode("balancio_policy") {
    const auto file = declare_parameter("policy_file", std::string());
    std::ifstream in(file);
    policy_ = Mlp::load(in);
    if (!in) throw std::invalid_argument("policy_file: cannot read the policy '" + file + "'");
    RCLCPP_INFO(get_logger(), "Policy ready (%s, dt=%gs)", file.c_str(), dt_);
  }

 private:
  Control control(const State &x, const std::vector<State> &xref, const Input &u_prev) override {
    Control c;
    c.u = policy_duty(policy_, x, xref[0], u_prev);
    return c;
  }

  Mlp policy_;
};

int main(int argc, char **argv) { return run_node<BalancioPolicyNode>(argc, argv); }
