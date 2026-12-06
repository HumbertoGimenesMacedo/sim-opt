/// @file
/// Checks for a new problem: its adjoint gradient against finite differences, a tight reference
/// gradient, the local Lipschitz constant of grad F and the admissible constant step (H.13).
/// None of them is used inside a run.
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

/// Adjoint gradient vs central differences of F at z (step relStep * max(1, |z_i|)), with every
/// solve at tolerance `tol`. A correct adjoint gives a relative error ~1e-7 or below.
GradientCheck checkGradient(const problems::Problem& p, const Vec& z, double tol = 1e-12, double relStep = 1e-6);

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
