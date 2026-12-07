#include "simopt/linalg/sor.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace simopt::linalg {

SolveReport sorTridiagonal(double sub, double diag, double sup, double omega, const double* f, double* y, double* c,
                           int M, const SolveControl& ctl, const SorSafeguards& sg) {
    Stopwatch sw;
    SolveReport rep;
    const double tol2 = ctl.tol * ctl.tol;
    double r = omega;
    double invB = r / diag;

    for (int j = 0; j <= M + 1; ++j) c[j] = 0.0;  // no pending correction

    long applied = 0;  // corrections applied to y (= iterations of Alg. 1)
    int stagnation = 0, reductions = 0;
    double best = std::numeric_limits<double>::infinity();

    for (;;) {
        // ---- fused pass: apply pending c, form L, accumulate ||L||^2, build next c ----
        double s = 0.0;
        double cPrev = 0.0;  // c_0 = 0 (Dirichlet points are never corrected)
        y[1] += c[1];
        for (int j = 1; j <= M; ++j) {
            if (j < M) y[j + 1] += c[j + 1];
            const double L = sub * y[j - 1] + diag * y[j] + sup * y[j + 1] - f[j];
            s += L * L;
            const double cj = (-L - sub * cPrev) * invB;
            c[j] = cj;
            cPrev = cj;
        }
        const double res = std::sqrt(s);
        if (applied == 0) rep.initialResidual = res;
        rep.residual = res;
        rep.iters = applied;

        if (!std::isfinite(res) || res > sg.divergence) {
            rep.status = SolveStatus::Diverged;
            break;
        }
        if (res < best * sg.improvement) {
            best = res;
            stagnation = 0;
        } else {
            ++stagnation;
        }
        if (s < tol2) {
            rep.status = SolveStatus::Converged;
            break;
        }
        if (stagnation >= sg.window) {
            if (++reductions >= sg.maxReductions) {
                rep.status = SolveStatus::Stagnated;
                break;
            }
            r = std::max(1.0, r * sg.shrink);
            invB = r / diag;
            stagnation = 0;
            best = std::numeric_limits<double>::infinity();
        }
        if (applied >= ctl.maxIters) {
            rep.status = SolveStatus::MaxIterations;
            break;
        }
        ++applied;  // the pending c is applied at the start of the next pass
    }
    rep.work = 12.0 * M * double(applied + 1);  // per pass: apply c, L (6), ||L||^2 (2), c (3)
    rep.seconds = sw.seconds();
    return rep;
}

}  // namespace simopt::linalg
