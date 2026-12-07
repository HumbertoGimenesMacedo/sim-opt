/// @file
/// Restarted GMRES with left preconditioning (Saad & Schultz, 1986), as used for the adjoint
/// equation of the Laplace problem (thesis, Sec. 7.3.1).
///
/// - Arnoldi with classical Gram-Schmidt applied twice (CGS2; Giraud, Langou & Rozloznik, 2005:
///
///     orthogonal to working precision, like MGS2, "twice is enough"). Classical GS lets each pass
///     compute all projections first and then subtract them in ONE sweep over the vector, fused with
///     the norm of the result, instead of k+1 dependent dot/axpy sweeps. The second pass is done
///     always or only when the first cancelled more than 1 - 1/sqrt(2) of the norm (Daniel-Gragg-
///     Kaufman-Stewart criterion). Same Krylov solution in exact arithmetic either way.
/// - Reductions use four independent partial sums: a single accumulator serializes the loop on
///
///     the floating-point add latency (~4 cycles per element) and prevents vectorization.
/// - Least-squares problem solved by Givens rotations (same minimizer as a QR solve).
/// - Stopping test on the TRUE, unpreconditioned residual ||b - A x||_2, evaluated at the end of
///
///     each restart cycle, so the tolerance means the same thing as for every other solver.
/// - Operator and preconditioner are template parameters: the matrix-free stencil kernels inline.
/// - All storage lives in GmresWorkspace (no allocation in steady state).
#pragma once

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

#include "simopt/core/solve.hpp"

namespace simopt::linalg {

inline constexpr int kMaxRestart = 64;

/// Restart length rule.
struct GmresRestart {
    enum class Kind { Fixed, LegacyAdaptive };
    Kind kind = Kind::Fixed;
    int m = 4;              ///< Fixed: restart length
    int maxRestarts = 500;  ///< cap on restart cycles per solve
    int gridM = 0;          ///< LegacyAdaptive: interior points per direction (selects the rule)
    enum class Reorth { Always, Selective } reorth = Reorth::Always;
};

struct GmresWorkspace {
    int n = 0, mMax = 0;
    std::vector<double> V, H, cs, sn, g, y, w, r;
    void ensure(int n_, int m_) {
        if (n_ == n && m_ <= mMax) return;
        n = n_;
        mMax = std::max(m_, mMax);
        V.assign(static_cast<std::size_t>(mMax + 1) * n, 0.0);
        H.assign(static_cast<std::size_t>(mMax + 1) * mMax, 0.0);
        cs.assign(mMax, 0.0);
        sn.assign(mMax, 0.0);
        g.assign(mMax + 1, 0.0);
        y.assign(mMax, 0.0);
        w.assign(n, 0.0);
        r.assign(n, 0.0);
    }
};

namespace detail {
inline double dotn(const double* __restrict a, const double* __restrict b, int n) {
    double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
    int i = 0;
    for (; i + 3 < n; i += 4) {
        s0 += a[i] * b[i];
        s1 += a[i + 1] * b[i + 1];
        s2 += a[i + 2] * b[i + 2];
        s3 += a[i + 3] * b[i + 3];
    }
    for (; i < n; ++i) s0 += a[i] * b[i];
    return (s0 + s1) + (s2 + s3);
}

/// w -= sum_j h[j] V_j (j = 0..cnt-1, V_j = V + j*n), returning ||w||^2 of the result.
/// One sweep over w regardless of cnt; the V_j stay in L1/L2 for the grid sizes used.
inline double subtractProjections(double* __restrict w, const double* __restrict V, const double* h, int cnt, int n) {
    double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
    constexpr int kBlock = 256;  // keep the block of w in registers/L1 across the cnt vectors
    for (int i0 = 0; i0 < n; i0 += kBlock) {
        const int i1 = std::min(n, i0 + kBlock);
        for (int j = 0; j < cnt; ++j) {
            const double hj = h[j];
            const double* vj = V + static_cast<std::size_t>(j) * n;
            for (int i = i0; i < i1; ++i) w[i] -= hj * vj[i];
        }
        int i = i0;
        for (; i + 3 < i1; i += 4) {
            s0 += w[i] * w[i];
            s1 += w[i + 1] * w[i + 1];
            s2 += w[i + 2] * w[i + 2];
            s3 += w[i + 3] * w[i + 3];
        }
        for (; i < i1; ++i) s0 += w[i] * w[i];
    }
    return (s0 + s1) + (s2 + s3);
}

/// Restart length of the original implementation (kept for the `thesis` preset).
inline int legacyInitialM(int gridM, double tol) {
    if (gridM <= 16) return 1;
    const double tolEff = std::clamp(tol, 1e-12, 1.0);
    const double v = 0.2 + 0.05 * gridM + 0.6 * std::sqrt(-std::log10(tolEff));
    return static_cast<int>(std::lround(std::clamp(v, 1.0, 5.0)));
}
inline int legacyAdapt(int gridM, int m, double drop) {
    if (gridM <= 16) return m;
    const double looseness = 1.0 + 4.0 / m;
    const double aggressiveness = 1.0 + 0.2 * m;
    const int dm = std::max(1, static_cast<int>(std::lround(0.4 * m)));
    if (drop < looseness && m + dm <= 5) return m + dm;
    if (drop > aggressiveness && m - dm >= 1) return m - dm;
    return m;
}
}  // namespace detail

/// Flops of one application of A and of the preconditioner, for SolveReport::work.
struct GmresCost {
    double applyA = 0.0, applyP = 0.0;
};

/// A(x, y): y = A x.  P(v, z): z = M^{-1} v.  x: initial guess on entry, solution on exit.
template <class ApplyA, class ApplyP>
SolveReport gmres(ApplyA&& A, ApplyP&& P, const double* b, double* x, int n, const GmresRestart& rule,
                  const SolveControl& ctl, GmresWorkspace& ws, const GmresCost& cost = {}) {
    Stopwatch sw;
    SolveReport rep;
    const int mCap = rule.kind == GmresRestart::Kind::Fixed ? rule.m : 5;
    if (mCap < 1 || mCap > kMaxRestart) throw std::invalid_argument("gmres: restart length must be in [1, 64]");
    ws.ensure(n, mCap);
    int m = rule.kind == GmresRestart::Kind::Fixed ? rule.m : detail::legacyInitialM(rule.gridM, ctl.tol);
    double* r = ws.r.data();
    double* w = ws.w.data();

    const double dn = n;
    double work = 0.0;
    auto trueResidual = [&]() {
        work += cost.applyA + 3.0 * dn;
        A(x, r);
        for (int i = 0; i < n; ++i) r[i] = b[i] - r[i];
        return std::sqrt(detail::dotn(r, r, n));
    };

    double res = trueResidual();
    rep.initialResidual = res;
    double prev = res;
    long matvecs = 0;
    int cycles = 0;
    rep.status = SolveStatus::Converged;

    while (res > ctl.tol) {
        if (cycles >= rule.maxRestarts || matvecs >= ctl.maxIters) {
            rep.status = SolveStatus::MaxIterations;
            break;
        }
        if (!std::isfinite(res)) {
            rep.status = SolveStatus::Diverged;
            break;
        }
        // z = M^{-1} r  -> first Krylov vector
        double* v0 = ws.V.data();
        P(r, v0);
        work += cost.applyP + 3.0 * dn;
        const double beta = std::sqrt(detail::dotn(v0, v0, n));
        if (!(beta > 0.0)) break;
        const double invBeta = 1.0 / beta;
        for (int i = 0; i < n; ++i) v0[i] *= invBeta;
        std::fill(ws.g.begin(), ws.g.end(), 0.0);
        ws.g[0] = beta;

        int k = 0;
        for (; k < m; ++k) {
            double* vk = ws.V.data() + static_cast<std::size_t>(k) * n;
            double* vk1 = ws.V.data() + static_cast<std::size_t>(k + 1) * n;
            A(vk, w);
            P(w, vk1);
            ++matvecs;
            work += cost.applyA + cost.applyP + dn;  // + normalization
            double* hk = ws.H.data() + static_cast<std::size_t>(k) * (mCap + 1);  // column k
            const bool selective = rule.reorth == GmresRestart::Reorth::Selective;
            const double norm0 = selective ? std::sqrt(detail::dotn(vk1, vk1, n)) : 0.0;
            if (selective) work += 2.0 * dn;
            double proj[kMaxRestart + 1];
            double hn = 0.0;
            for (int pass = 0; pass < 2; ++pass) {  // CGS (+ re-orthogonalization)
                for (int j = 0; j <= k; ++j)
                    proj[j] = detail::dotn(ws.V.data() + static_cast<std::size_t>(j) * n, vk1, n);
                const double h2 = detail::subtractProjections(vk1, ws.V.data(), proj, k + 1, n);
                work += (4.0 * (k + 1) + 2.0) * dn;  // k+1 dots, k+1 axpys, ||w||^2
                for (int j = 0; j <= k; ++j) hk[j] = pass == 0 ? proj[j] : hk[j] + proj[j];
                hn = std::sqrt(h2);
                if (selective && hn > 0.70710678118654752 * norm0) break;
            }
            hk[k + 1] = hn;
            if (hn > 1e-14 * beta) {
                const double invHn = 1.0 / hn;
                for (int i = 0; i < n; ++i) vk1[i] *= invHn;
            }
            // apply previous rotations, then build the new one
            for (int j = 0; j < k; ++j) {
                const double t = ws.cs[j] * hk[j] + ws.sn[j] * hk[j + 1];
                hk[j + 1] = -ws.sn[j] * hk[j] + ws.cs[j] * hk[j + 1];
                hk[j] = t;
            }
            const double d = std::hypot(hk[k], hk[k + 1]);
            ws.cs[k] = d > 0 ? hk[k] / d : 1.0;
            ws.sn[k] = d > 0 ? hk[k + 1] / d : 0.0;
            hk[k] = d;
            hk[k + 1] = 0.0;
            ws.g[k + 1] = -ws.sn[k] * ws.g[k];
            ws.g[k] = ws.cs[k] * ws.g[k];
            if (!(hn > 1e-14 * beta)) {  // lucky breakdown: exact solution in the subspace
                ++k;
                break;
            }
        }
        // back substitution R y = g, then x += V y
        for (int i = k - 1; i >= 0; --i) {
            double s = ws.g[i];
            for (int j = i + 1; j < k; ++j) s -= ws.H[static_cast<std::size_t>(j) * (mCap + 1) + i] * ws.y[j];
            const double rii = ws.H[static_cast<std::size_t>(i) * (mCap + 1) + i];
            ws.y[i] = rii != 0.0 ? s / rii : 0.0;
        }
        for (int j = 0; j < k; ++j) {
            const double* vj = ws.V.data() + static_cast<std::size_t>(j) * n;
            const double yj = ws.y[j];
            for (int i = 0; i < n; ++i) x[i] += yj * vj[i];
        }
        work += 2.0 * k * dn;
        res = trueResidual();
        ++cycles;
        if (rule.kind == GmresRestart::Kind::LegacyAdaptive) m = detail::legacyAdapt(rule.gridM, m, prev / res);
        prev = res;
    }
    rep.residual = res;
    rep.iters = matvecs;
    rep.work = work;
    rep.seconds = sw.seconds();
    return rep;
}

}  // namespace simopt::linalg
