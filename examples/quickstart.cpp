// Quick start: solve your own PDE-constrained problem with SimOpt in three steps.
//
//   1. write the problem (rod.hpp: state, adjoint, objective, gradient, your own solver);
//   2. check its adjoint gradient against finite differences and by the Taylor test;
//   3. call simopt::minimize.
#include <print>

#include "rod.hpp"
#include "simopt/minimize.hpp"
#include "simopt/tools.hpp"

int main() {
    const simopt::Vec zTrue = {1.0, -0.5, 0.25, 0.8};
    const rod::HeatSource problem(/*M=*/63, zTrue, /*samples=*/12);
    const simopt::Vec z0(zTrue.size(), 0.0);

    // 2. a wrong adjoint is the most common bug: check it once, at any point
    //! [check]
    const simopt::Vec z = {0.3, 0.2, -0.1, 0.5};
    const auto check = simopt::checkGradient(problem, z);  // central differences of F
    std::println("adjoint vs finite differences: relative error {:.2e}", check.relativeError);
    const auto taylor = simopt::taylorTest(problem, z);    // remainder along a direction v
    std::println("Taylor test: order {:.3f} ({})", taylor.order, taylor.passed ? "passed" : "FAILED");
    //! [check]

    // 3. defaults: IBFGS with ARTEA tolerances; gamma is calibrated (this problem gives no error
    //    constants) and the step comes from H.13 with the Hessian's spectral radius at z0
    //! [minimize]
    simopt::Options opt;  // IBFGS + ARTEA; or simopt::Options::igd(), ::gd()
    opt.stop.gradTol = 1e-8;
    const auto r = simopt::minimize(problem, z0, opt, [](const simopt::IterationEvent& e) {
        if (e.k % 100 == 0)
            std::println("  k = {:4d}   F = {:.3e}   |g~| = {:.3e}   solver sweeps: {}", e.k, e.objective, e.gradNorm,
                         e.oracle->stats.stateIters + e.oracle->stats.adjointIters);
        return true;  // return false to stop here
    });
    //! [minimize]

    std::println("\n{} after {} iterations ({} state and {} adjoint solves, {:.3f} s)",
                 simopt::instrument::toString(r.summary.reason), r.summary.iterations, r.summary.stateSolves,
                 r.summary.adjointSolves, r.summary.seconds);
    std::println("oracle: {} / {}   direction: {}", r.oracle, r.gamma, r.direction);
    for (std::size_t j = 0; j < zTrue.size(); ++j)
        std::println("  z[{}] = {:+.6f}   (true {:+.6f})", j, r.z()[j], zTrue[j]);
    return r.converged() ? 0 : 1;
}
