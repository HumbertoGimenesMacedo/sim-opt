#include "simopt/inverse.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "simopt/core/rng.hpp"

namespace simopt {

NoisyData addNoise(problems::Problem& problem, double level, std::uint64_t seed) {
    if (!(level >= 0.0) || !std::isfinite(level))
        throw std::invalid_argument("addNoise: the level must be finite and >= 0");
    NoisyData n;
    n.clean = problem.measurements().target;
    if (n.clean.empty()) throw std::invalid_argument("addNoise: the problem has no measurements");
    n.level = level;
    n.seed = seed;
    double scale = 0.0;
    for (double d : n.clean) scale = std::max(scale, std::abs(d));
    if (scale == 0.0) scale = 1.0;
    const std::vector<double> eta = gaussianSamples(n.clean.size(), seed);
    n.noisy.resize(n.clean.size());
    double s = 0.0;
    for (std::size_t i = 0; i < n.clean.size(); ++i) {
        const double e = level * scale * eta[i];
        n.noisy[i] = n.clean[i] + e;
        s += e * e;
    }
    n.delta = std::sqrt(s);
    if (!problem.setData(n.noisy))
        throw std::invalid_argument("addNoise: problem '" + problem.name() + "' cannot replace its data (setData)");
    return n;
}

double dataResidual(const problems::Problem& problem, const Vec& z, double tol) {
    auto ws = problem.makeWorkspace();
    if (!(problem.providesExactSolve() && problem.solveExact(z, *ws))) {
        problem.resetWarmStart(*ws);
        const SolveReport r = problem.solveState(z, {tol, 100'000'000}, *ws);
        if (!r.usable()) return oracle::kNaN;
    }
    Vec pred;
    problem.predictions(*ws, pred);
    const Vec target = problem.measurements().target;
    if (pred.size() != target.size())
        throw std::logic_error("dataResidual: predictions and measurements differ in size");
    double s = 0.0;
    for (std::size_t i = 0; i < pred.size(); ++i) s += (pred[i] - target[i]) * (pred[i] - target[i]);
    return std::sqrt(s);
}

DiscrepancyResult discrepancyPrinciple(std::shared_ptr<const problems::Problem> problem, const Vec& z0,
                                       const DiscrepancyOptions& d, const Options& options) {
    if (!problem) throw std::invalid_argument("discrepancyPrinciple: no problem");
    if (!(d.delta > 0.0)) throw std::invalid_argument("discrepancyPrinciple: delta must be > 0");
    if (!(d.tau > 1.0)) throw std::invalid_argument("discrepancyPrinciple: tau must be > 1");
    if (!(d.alpha0 > 0.0)) throw std::invalid_argument("discrepancyPrinciple: alpha0 must be > 0");
    if (!(d.factor > 0.0 && d.factor < 1.0))
        throw std::invalid_argument("discrepancyPrinciple: factor must be in (0, 1)");
    if (d.maxSteps < 1) throw std::invalid_argument("discrepancyPrinciple: maxSteps must be >= 1");
    DiscrepancyResult out;
    out.target = d.tau * d.delta;
    Vec start = z0;
    double alpha = d.alpha0;
    for (int j = 0; j < d.maxSteps; ++j, alpha *= d.factor) {
        problems::TikhonovOptions reg = d.regularization;
        reg.alpha = alpha;
        const auto p = problems::tikhonov(problem, reg);
        DiscrepancyStep step;
        step.alpha = alpha;
        step.start = start;
        step.result = minimize(std::shared_ptr<const problems::Problem>(p), start, options);
        const Vec& z = step.result.z();
        step.residual = z.empty() ? oracle::kNaN : dataResidual(*problem, z);
        const bool ok = std::isfinite(step.residual) && !z.empty();
        if (d.continuation && ok) start = z;
        out.path.push_back(std::move(step));
        if (ok && out.path.back().residual <= out.target) {
            out.chosen = j;
            out.found = true;
            break;
        }
    }
    return out;
}

}  // namespace simopt
