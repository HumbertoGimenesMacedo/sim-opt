/// @file
/// Noisy data and regularization: Gaussian noise on a problem's data, the data residual, and the
/// discrepancy principle (Morozov) to choose the Tikhonov parameter alpha.
///
/// With data d^delta = d + e, ||e||_2 = delta, the minimizer of F~ fits the noise as well as the
/// signal, and for an ill-conditioned problem its error grows like delta / sigma_min. Two
/// regularizations, both driven by the noise level:
///  - early stopping: stop the iteration at the first z_k with ||P u(z_k) - d^delta|| <= tau delta
///    (StoppingRule::discrepancy = tau delta);
///  - Tikhonov: minimize F~(z) + alpha ||L (z - z_p)||^2 (problems::Tikhonov) with the largest alpha
///    of a decreasing sequence whose minimizer satisfies the same inequality (discrepancyPrinciple).
/// tau > 1 (typically 1.01-2): the residual of the true parameters is about delta, so asking for
/// less than delta would fit the noise.
#pragma once

#include <cstdint>
#include <memory>
#include <vector>

#include "simopt/minimize.hpp"
#include "simopt/problems/tikhonov.hpp"

namespace simopt {

struct NoisyData {
    Vec clean, noisy;    ///< the data before and after (order of Problem::measurements())
    double level = 0.0;  ///< sigma: the noise is sigma * max_i |clean_i| * N(0, 1), independently per datum
    double delta = 0.0;  ///< ||noisy - clean||_2, the noise norm the discrepancy principle needs
    std::uint64_t seed = 0;
};

/// Replaces the problem's data by d + sigma max|d| eta, eta_i ~ N(0, 1) i.i.d. (the same samples
/// for a seed on every platform). Throws if the problem cannot replace its data (Problem::setData).
NoisyData addNoise(problems::Problem& problem, double level, std::uint64_t seed = 1);

/// ||P u(z) - d||_2 with the state u(z) by the problem's direct solver (Problem::solveExact) when
/// it has one, else by its state solver at tolerance `tol`.
double dataResidual(const problems::Problem& problem, const Vec& z, double tol = 1e-12);

struct DiscrepancyOptions {
    double delta = 0.0;   ///< noise norm ||d^delta - d||_2 (NoisyData::delta), > 0
    double tau = 1.1;     ///< > 1
    double alpha0 = 1.0;  ///< first alpha of the sequence (large: an over-smoothed solution)
    double factor = 0.5;  ///< alpha_{j+1} = factor alpha_j, in (0, 1)
    int maxSteps = 40;
    /// operator and prior of the Tikhonov term (its alpha is ignored)
    problems::TikhonovOptions regularization{};
    /// start each minimization from the previous minimizer (continuation); false: from z0
    bool continuation = true;
};

struct DiscrepancyStep {
    double alpha = 0.0;
    double residual = oracle::kNaN;  ///< dataResidual at the minimizer z_alpha
    Vec start;                       ///< where the minimization of this alpha started
    Result result;
};

struct DiscrepancyResult {
    std::vector<DiscrepancyStep> path;  ///< alpha_0 > alpha_1 > ... up to the chosen one
    int chosen = -1;                    ///< index of the first step with residual <= tau delta
    bool found = false;
    double target = oracle::kNaN;       ///< tau delta
    const DiscrepancyStep& step() const {
        return path.at(static_cast<std::size_t>(chosen < 0 ? path.size() - 1 : chosen));
    }
    double alpha() const { return step().alpha; }
    const Vec& z() const { return step().result.z(); }
};

/// Morozov's discrepancy principle for the Tikhonov parameter: minimizes F~ + alpha ||L(z - z_p)||^2
/// for alpha = alpha0, alpha0 factor, ... and stops at the first alpha whose minimizer satisfies
/// ||P u(z_alpha) - d|| <= tau delta (the largest such alpha of the sequence). Each
/// minimization uses `options` (any oracle, gamma, direction, step and stopping rule).
DiscrepancyResult discrepancyPrinciple(std::shared_ptr<const problems::Problem> problem, const Vec& z0,
                                       const DiscrepancyOptions& discrepancy, const Options& options = {});

}  // namespace simopt
