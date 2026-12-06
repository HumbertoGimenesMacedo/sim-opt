/// @file
/// Gradient oracles: the boundary between optimization and simulation.
#pragma once

#include <limits>
#include <memory>
#include <optional>
#include <string>

#include "simopt/core/types.hpp"
#include "simopt/problems/problem.hpp"

namespace simopt::oracle {

constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();

struct OracleRequest {
    const Vec& z;
    int k;                 ///< outer iteration
    double prevGradNorm;   ///< ||g~_{k-1}|| (NaN at k = 0)
    double zeta;           ///< admissible relative gradient error (H.12), from the direction rule
};

struct OracleStats {
    int stateSolves = 0, adjointSolves = 0;
    long stateIters = 0, adjointIters = 0;
    double stateResidual = kNaN, adjointResidual = kNaN;
    double tauR = kNaN, tauPsi = kNaN;          ///< last tolerances requested
    double gamma1 = kNaN, gamma2 = kNaN;
    double stateSeconds = 0.0, adjointSeconds = 0.0, seconds = 0.0;
    double stateWork = 0.0, adjointWork = 0.0;  ///< flops (SolveReport::work)
    int probeGradients = 0;                     ///< extra gradients spent by a calibrating controller
    double probeSeconds = 0.0;
};

struct OracleResult {
    Vec grad;
    double gradNorm = kNaN;
    bool certified = false;   ///< acceptance tests of Alg. 7 passed (H.12 holds if gamma <= zeta/2D)
    bool ok = true;           ///< false: a solver diverged; the gradient is not usable
    OracleStats stats;
    /// Back to the state of a fresh result, keeping the capacity of `grad`.
    void reset() {
        gradNorm = kNaN;
        certified = false;
        ok = true;
        stats = OracleStats{};
    }
};

class GradientOracle {
public:
    virtual ~GradientOracle() = default;
    /// Fills `out` (its gradient buffer is reused: no allocation per iteration in a run).
    virtual void evaluateInto(const OracleRequest& req, OracleResult& out) = 0;
    OracleResult evaluate(const OracleRequest& req) {
        OracleResult r;
        evaluateInto(req, r);
        return r;
    }
    /// F(z) with the state of the last evaluate() (no new solve).
    virtual double objective(const Vec& z) const = 0;
    virtual std::string name() const = 0;
    virtual const problems::Problem& problem() const = 0;
    virtual const problems::Workspace& workspace() const = 0;
};

/// The exact gradient in a fresh workspace (reference for checks; never inside a run): by the
/// problem's direct solver when it has one and `allowDirect` (Problem::solveExact: `direct`,
/// residuals NaN), else by its iterative solvers with tolerance `tol` on both equations.
struct ReferenceGradient {
    Vec grad;
    double gradNorm = kNaN, objective = kNaN, stateResidual = kNaN, adjointResidual = kNaN;
    bool ok = false;
    bool direct = false;  ///< from Problem::solveExact
};
ReferenceGradient referenceGradient(const problems::Problem& p, const Vec& z, double tol = 1e-11,
                                    bool allowDirect = true);

}  // namespace simopt::oracle
