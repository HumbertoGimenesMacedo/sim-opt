/// @file
/// SOR in correction form for a tridiagonal Toeplitz system with Dirichlet data (thesis, Alg. 1).
///
///     L_j = sub*y_{j-1} + diag*y_j + sup*y_{j+1} - f_j,           j = 1..M
///     c_j = -(omega/diag) (L_j + sub*c_{j-1}),  y <- y + c
///
/// Implementation: one pass over memory per iteration. The correction of iteration n is applied
/// lazily during the residual sweep of iteration n+1 (y_{j+1} += c_{j+1} right before L_j is
/// formed), so the residual, the norm, the new correction and the update are fused into a
/// single loop. The arithmetic is exactly that of Alg. 1 (same operations, same order).
#pragma once

#include "simopt/core/solve.hpp"

namespace simopt::linalg {

/// Numerical safeguard of the original code: if the residual does not drop by a factor
/// `improvement` within `window` iterations, omega <- max(1, shrink*omega); after `maxReductions`
/// such reductions the solve stops as Stagnated. It only acts when the iteration stalls
/// (rounding level); it never changes a converging solve.
struct SorSafeguards {
    double improvement = 1.0 - 1e-4;
    int window = 10;
    int maxReductions = 36;
    double shrink = 0.98;
    double divergence = 1e20;
};

/// y has M+2 entries: y[0] and y[M+1] are the (fixed) Dirichlet values, y[1..M] the initial guess
/// on entry and the solution on exit. f and c have M+2 entries (f[0], f[M+1] unused; c is scratch).
SolveReport sorTridiagonal(double sub, double diag, double sup, double omega, const double* f, double* y, double* c,
                           int M, const SolveControl& ctl, const SorSafeguards& sg = {});

}  // namespace simopt::linalg
