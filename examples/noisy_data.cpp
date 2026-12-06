// Noisy data: the rod problem of the quick start with 2 % Gaussian noise on its samples, solved
// three ways: to the gradient tolerance (fits the noise), with early stopping by the discrepancy
// principle, and with Tikhonov regularization whose alpha the discrepancy principle chooses.
#include <cmath>
#include <print>

#include "rod.hpp"
#include "simopt/inverse.hpp"
#include "simopt/minimize.hpp"

namespace {

double relativeError(const simopt::Vec& z, const simopt::Vec& zTrue) {
    double e = 0.0, n = 0.0;
    for (std::size_t i = 0; i < z.size(); ++i) e += (z[i] - zTrue[i]) * (z[i] - zTrue[i]), n += zTrue[i] * zTrue[i];
    return std::sqrt(e / n);
}

}  // namespace

int main() {
    const simopt::Vec zTrue = {1.0, -0.5, 0.25, 0.8, -0.3, 0.15};
    const simopt::Vec z0(zTrue.size(), 0.0);
    //! [noise]
    auto problem = simopt::makeProblem(rod::HeatSource(/*M=*/63, zTrue, /*samples=*/12));
    const simopt::NoisyData noise = simopt::addNoise(*problem, /*sigma=*/0.02, /*seed=*/1);
    std::println("noise norm delta = {:.3e}", noise.delta);

    const auto plain = simopt::minimize(problem, z0);         // fits the noise

    simopt::Options early;                                    // stop at ||P u - d|| <= tau delta
    early.stop.discrepancy = 1.1 * noise.delta;
    const auto stopped = simopt::minimize(problem, z0, early);

    simopt::DiscrepancyOptions d;                             // Tikhonov, alpha by Morozov
    d.delta = noise.delta;
    d.alpha0 = 1e-2;
    d.regularization.op = simopt::problems::TikhonovOptions::Operator::FirstDifference;
    const auto tikhonov = simopt::discrepancyPrinciple(problem, z0, d);
    //! [noise]

    std::println("{:<28} {:>10} {:>12} {:>10}", "", "iterations", "|Pu - d|", "error");
    auto line = [&](const char* name, const simopt::Result& r) {
        std::println("{:<28} {:>10} {:>12.3e} {:>10.3e}", name, r.summary.iterations,
                     simopt::dataResidual(*problem, r.z()), relativeError(r.z(), zTrue));
    };
    line("no regularization", plain);
    line("early stopping", stopped);
    line("Tikhonov (alpha by Morozov)", tikhonov.step().result);
    std::println("Morozov's alpha = {:.3g} after {} minimizations", tikhonov.alpha(), tikhonov.path.size());
    return 0;
}
