/// @file
/// Thomas algorithm for tridiagonal Toeplitz systems T_n(sub, diag, sup) x = d (thesis, Alg. 3).
///
/// The coefficients are constant, so the elimination multipliers depend only on (sub, diag, sup)
/// and are computed once. Each solve is then a forward and a backward substitution with no
/// divisions and no allocation. The floating-point operations are exactly those of Alg. 3.
#pragma once

#include <cstddef>
#include <vector>

namespace simopt::linalg {

class ToeplitzThomas {
public:
    ToeplitzThomas() = default;
    ToeplitzThomas(int n, double sub, double diag, double sup);

    int size() const { return n_; }

    /// In place: x holds d on entry and the solution on exit. Elements are x[i * stride].
    void solve(double* x, std::ptrdiff_t stride = 1) const {
        const double a = sub_;
        const double* inv = inv_.data();
        const double* cp = cp_.data();
        double prev = 0.0;
        for (int i = 0; i < n_; ++i) {
            double& xi = x[i * stride];
            xi = inv[i] * (xi - a * prev);
            prev = xi;
        }
        double next = 0.0;
        for (int i = n_ - 1; i >= 0; --i) {
            double& xi = x[i * stride];
            xi = xi - cp[i] * next;
            next = xi;
        }
    }

    /// Four contiguous systems at x, x + ld, x + 2 ld, x + 3 ld, interleaved so that their four
    /// recurrences overlap in the pipeline (each one alone is latency-bound). Same arithmetic per
    /// element as solve(): results are bitwise identical.
    void solve4(double* x, std::ptrdiff_t ld) const {
        const double a = sub_;
        const double* inv = inv_.data();
        const double* cp = cp_.data();
        double* __restrict x0 = x;
        double* __restrict x1 = x + ld;
        double* __restrict x2 = x + 2 * ld;
        double* __restrict x3 = x + 3 * ld;
        double p0 = 0.0, p1 = 0.0, p2 = 0.0, p3 = 0.0;
        for (int i = 0; i < n_; ++i) {
            const double v = inv[i];
            p0 = x0[i] = v * (x0[i] - a * p0);
            p1 = x1[i] = v * (x1[i] - a * p1);
            p2 = x2[i] = v * (x2[i] - a * p2);
            p3 = x3[i] = v * (x3[i] - a * p3);
        }
        p0 = p1 = p2 = p3 = 0.0;
        for (int i = n_ - 1; i >= 0; --i) {
            const double c = cp[i];
            p0 = x0[i] = x0[i] - c * p0;
            p1 = x1[i] = x1[i] - c * p1;
            p2 = x2[i] = x2[i] - c * p2;
            p3 = x3[i] = x3[i] - c * p3;
        }
    }

    /// Solves `count` independent systems at once. System s has elements x[i * ld + s], i.e. the
    /// systems are the rows of a column-major block whose columns are contiguous. The inner loop
    /// runs over contiguous memory and vectorizes; per system the arithmetic equals solve().
    void solveBatched(double* x, int count, std::ptrdiff_t ld) const {
        const double a = sub_;
        // forward: x_i <- inv_i (x_i - a x_{i-1})
        {
            double* xi = x;
            const double inv0 = inv_[0];
            for (int s = 0; s < count; ++s) xi[s] = inv0 * (xi[s] - a * 0.0);
        }
        for (int i = 1; i < n_; ++i) {
            double* __restrict xi = x + i * ld;
            const double* __restrict xm = x + (i - 1) * ld;
            const double inv = inv_[i];
            for (int s = 0; s < count; ++s) xi[s] = inv * (xi[s] - a * xm[s]);
        }
        // backward: x_i <- x_i - cp_i x_{i+1}
        for (int i = n_ - 2; i >= 0; --i) {
            double* __restrict xi = x + i * ld;
            const double* __restrict xp = x + (i + 1) * ld;
            const double c = cp_[i];
            for (int s = 0; s < count; ++s) xi[s] = xi[s] - c * xp[s];
        }
    }

    /// Same as solveBatched, but adds the solution into `acc` (acc[i*ldAcc+s] += x_i,s) during
    /// the backward pass, saving one pass over memory (used by AF1: U <- U + C).
    void solveBatchedAccumulate(double* x, int count, std::ptrdiff_t ld, double* acc, std::ptrdiff_t ldAcc) const;

private:
    int n_ = 0;
    double sub_ = 0.0;
    std::vector<double> inv_;  ///< 1 / pivot_i
    std::vector<double> cp_;   ///< modified super-diagonal c'_i (c'_{n-1} = 0)
};

}  // namespace simopt::linalg
