// A tour of the options: the same problem with exact and inexact gradients, the three step
// rules, and a user-defined direction (heavy ball) kept convergent by the H.8 safeguard.
#include <format>
#include <memory>
#include <print>
#include <string>

#include "rod.hpp"
#include "simopt/minimize.hpp"
#include "simopt/tools.hpp"

namespace {

//! [custom_direction]
/// Heavy-ball direction s_k = -g~_k + beta s_{k-1}. Nothing guarantees H.8 here: when the proposal
/// fails (5.10a)-(5.10b), the safeguard replaces it by -g~ and the theory still applies.
class HeavyBall final : public simopt::optim::DirectionRule {
public:
    explicit HeavyBall(double beta) : beta_(beta) {}
    void propose(const simopt::optim::IterState& it, simopt::Vec& s) override {
        if (prev_.size() != it.grad.size()) prev_.assign(it.grad.size(), 0.0);
        s.resize(it.grad.size());
        for (std::size_t i = 0; i < s.size(); ++i) s[i] = -it.grad[i] + beta_ * prev_[i];
        prev_ = s;
    }
    void feedback(bool fallback) override {
        if (fallback) prev_.assign(prev_.size(), 0.0);  // restart the momentum
    }
    std::string describe() const override { return std::format("heavy_ball(beta={:g})", beta_); }

private:
    double beta_;
    simopt::Vec prev_;
};
//! [custom_direction]

void report(const std::string& label, const simopt::Result& r) {
    std::println("{:<34} {:>16} {:>7} {:>8} {:>11.3e} {:>11.3e}", label, simopt::instrument::toString(r.summary.reason),
                 r.summary.iterations, r.summary.stateIters + r.summary.adjointIters, r.summary.objective,
                 r.summary.gradNorm);
    for (const auto& w : r.warnings) std::println("    warning: {}", w);
}

}  // namespace

int main() {
    const simopt::Vec zTrue = {1.0, -0.5, 0.25, 0.8};
    const rod::HeatSource problem(63, zTrue, 12);
    const simopt::Vec z0(zTrue.size(), 0.0);

    auto base = [](simopt::Options o) {
        o.stop.gradTol = 1e-7;
        o.stop.maxIters = 20000;
        return o;
    };
    std::println("{:<34} {:>16} {:>7} {:>8} {:>11} {:>11}", "method", "stop", "iters", "sweeps", "F", "|g~|");

    report("GD  (exact gradients)", simopt::minimize(problem, z0, base(simopt::Options::gd())));
    report("IGD (ARTEA, steepest descent)", simopt::minimize(problem, z0, base(simopt::Options::igd())));
    report("IBFGS (ARTEA, BFGS)", simopt::minimize(problem, z0, base(simopt::Options::ibfgs())));

    // step rules: the H.13 bound at z0 tells which constant steps the theory admits
    const auto bound = simopt::admissibleStep(problem, z0, simopt::Options::igd());
    std::println("\nH.13 at z0: L = {:.4g}, admissible constant step t <= {:.4g}\n", bound.lipschitz, bound.tMax);

    simopt::Options constant = base(simopt::Options::igd());
    constant.step.kind = simopt::StepOptions::Kind::Constant;
    constant.step.t = 0.9 * bound.tMax;
    constant.step.checkAdmissible = true;
    report("IGD, constant step 0.9 t_max", simopt::minimize(problem, z0, constant));

    constant.step.t = 1.5 * bound.tMax;
    report("IGD, constant step 1.5 t_max", simopt::minimize(problem, z0, constant));

    simopt::Options diminishing = base(simopt::Options::igd());
    diminishing.step.kind = simopt::StepOptions::Kind::Diminishing;
    diminishing.step.b = 200.0;
    diminishing.step.t = 0.9 * bound.tMax * diminishing.step.b;  // t_k = t / (k + b)
    report("IGD, diminishing step t/(k+b)", simopt::minimize(problem, z0, diminishing));

    //! [use_custom_direction]
    simopt::Options heavy = base(simopt::Options{});
    heavy.direction.kind = simopt::DirectionOptions::Kind::Custom;
    heavy.direction.custom = [](std::size_t) { return std::make_unique<HeavyBall>(0.5); };
    report("heavy ball (user direction) + H.8", simopt::minimize(problem, z0, heavy));
    //! [use_custom_direction]
    return 0;
}
