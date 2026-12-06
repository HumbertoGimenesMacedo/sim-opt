/// @file
/// Checks for a new problem: its adjoint gradient against finite differences and by the Taylor
/// test, the exact reference gradient, the local Lipschitz constant of grad F and the admissible
/// constant step (H.13). None of them is used inside a run.
#pragma once

#include "simopt/minimize.hpp"
#include "simopt/oracle/curvature.hpp"

namespace simopt {

using oracle::CurvatureEstimate;
using oracle::ReferenceGradient;

struct GradientCheck {
    Vec adjoint;            ///< reference adjoint gradient (tight tolerances)
    Vec finiteDifference;   ///< central differences of F
    double relativeError = oracle::kNaN;  ///< ||adjoint - fd|| / ||fd||
};

/// Adjoint gradient vs central differences of F at z (step relStep * max(1, |z_i|)): F and the
/// gradient by the problem's direct solver when it has one, else with every solve at tolerance
/// `tol`. A correct adjoint gives a relative error ~1e-7 or below. See also taylorTest.
GradientCheck checkGradient(const problems::Problem& p, const Vec& z, double tol = 1e-12, double relStep = 1e-6);

/// Taylor test of the adjoint gradient along a direction v (unit 2-norm): with eps_k = eps0 2^-k,
///     r1(eps) = |F(z + eps v) - F(z)|                    = O(eps),
///     r2(eps) = |F(z + eps v) - F(z) - eps grad F(z)' v|   = O(eps^2)
/// if and only if grad F(z)' v is the directional derivative. The observed orders
/// log2(r(eps) / r(eps/2)) of r2 tend to 2 for a correct gradient (to 1 for a wrong one) until
/// r2 reaches the rounding level of F. F and grad F come from the problem's direct solver when it
/// has one (Problem::solveExact), else from its iterative solvers at tolerance `tol`.
struct TaylorTest {
    Vec direction;                          ///< v
    double slope = oracle::kNaN;            ///< grad F(z)' v
    Vec eps, r1, r2;                        ///< one entry per level
    Vec order1, order2;                     ///< observed orders between consecutive levels (NaN below the rounding level)
    double order = oracle::kNaN;            ///< median of the valid entries of order2
    bool direct = false;                    ///< F and grad F from the direct solver
    bool passed = false;                    ///< order in [1.8, 2.2] over at least two pairs of levels
};
/// `direction` empty: a fixed pseudo-random direction (same on every platform), component i
/// scaled by max(1, |z_i|), normalized.
TaylorTest taylorTest(const problems::Problem& p, const Vec& z, const Vec& direction = {}, double eps0 = 1e-1,
                      int levels = 12, double tol = 1e-12);

/// The H.13 bound on a constant step at z: t <= factor / L, factor = 2 c1 / c2^2 from the H.8
/// constants and the H.12 constant zeta implied by `options` (zeta = 0 if the options do not
/// determine it: fixed, scheduled or custom gamma without step.zeta).
struct StepBound {
    double lipschitz = oracle::kNaN, factor = oracle::kNaN, zeta = oracle::kNaN, tMax = oracle::kNaN;
};
StepBound admissibleStep(const problems::Problem& p, const Vec& z, const Options& options = {});

template <ReducedProblem P>
GradientCheck checkGradient(const P& p, const Vec& z, double tol = 1e-12, double relStep = 1e-6) {
    return checkGradient(*problemRef(p), z, tol, relStep);
}
template <ReducedProblem P>
TaylorTest taylorTest(const P& p, const Vec& z, const Vec& direction = {}, double eps0 = 1e-1, int levels = 12,
                      double tol = 1e-12) {
    return taylorTest(*problemRef(p), z, direction, eps0, levels, tol);
}
template <ReducedProblem P>
ReferenceGradient referenceGradient(const P& p, const Vec& z, double tol = 1e-11) {
    return oracle::referenceGradient(*problemRef(p), z, tol);
}
inline ReferenceGradient referenceGradient(const problems::Problem& p, const Vec& z, double tol = 1e-11) {
    return oracle::referenceGradient(p, z, tol);
}
/// Hessian of F by central differences of reference gradients, its spectrum and L = max |eig|.
template <ReducedProblem P>
CurvatureEstimate estimateCurvature(const P& p, const Vec& z, double tol = 1e-11, double relStep = 1e-4) {
    return oracle::estimateCurvature(*problemRef(p), z, tol, relStep);
}
inline CurvatureEstimate estimateCurvature(const problems::Problem& p, const Vec& z, double tol = 1e-11,
                                           double relStep = 1e-4) {
    return oracle::estimateCurvature(p, z, tol, relStep);
}
template <ReducedProblem P>
StepBound admissibleStep(const P& p, const Vec& z, const Options& options = {}) {
    return admissibleStep(*problemRef(p), z, options);
}

}  // namespace simopt
