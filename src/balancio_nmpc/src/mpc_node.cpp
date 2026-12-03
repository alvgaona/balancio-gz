// ROS 2 node: NMPC balancing + velocity/heading tracking for Balancio, the
// C++ counterpart of balancio_control/mpc_node.py. Same topics, same
// parameters (mpc.yaml, node name balancio_mpc); acados instead of CasADi's
// NLP solvers, so the Python-only "solver" parameter is ignored and "rti"
// picks SQP-RTI over full SQP. The ROS side is controller_node.hpp.
#include "controller_node.hpp"

#include "balancio_nmpc/nmpc.hpp"

using namespace balancio_nmpc;

class BalancioMpcNode : public ControllerNode {
 public:
  BalancioMpcNode() : ControllerNode("balancio_mpc") {
    const NmpcConfig d;
    const auto vec = [](const auto &a) { return std::vector<double>(a.begin(), a.end()); };
    NmpcConfig c;
    c.dt = dt_;
    c.horizon = static_cast<int>(declare_parameter("horizon", static_cast<int64_t>(d.horizon)));
    c.q = to_array<NX>(declare_parameter("q", vec(d.q)), "q");
    c.r = to_array<NU>(declare_parameter("r", vec(d.r)), "r");
    c.r_rate = to_array<NU>(declare_parameter("r_rate", vec(d.r_rate)), "r_rate");
    c.max_duty = declare_parameter("max_duty", d.max_duty);
    c.max_duty_rate = declare_parameter("max_duty_rate", d.max_duty_rate);
    c.max_theta = declare_parameter("max_theta", d.max_theta);
    c.rti = declare_parameter("rti", d.rti);
    horizon_ = c.horizon;

    const auto t0 = std::chrono::steady_clock::now();
    mpc_ = std::make_unique<Nmpc>(params_, c);
    const double build_s =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    RCLCPP_INFO(get_logger(),
                "NMPC ready (acados %s, N=%d, dt=%gs, |duty|<=%g, stall %g Nm, no-load %g "
                "rad/s) built in %.2fs",
                c.rti ? "SQP-RTI" : "SQP", c.horizon, c.dt, c.max_duty, params_.max_torque,
                params_.motor_no_load_speed, build_s);
  }

 private:
  Control control(const State &x, const std::vector<State> &xref, const Input &u_prev) override {
    const NmpcSolution sol = mpc_->solve(x, xref, u_prev);
    return {sol.u, sol.x, sol.status, sol.iterations};
  }
  void reset_controller() override { mpc_->reset(); }

  std::unique_ptr<Nmpc> mpc_;
};

int main(int argc, char **argv) { return run_node<BalancioMpcNode>(argc, argv); }
