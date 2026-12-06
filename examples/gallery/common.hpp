// Small pieces shared by the gallery problems (each problem is otherwise self-contained and uses
// only the public contract of SimOpt).
#pragma once

#include <algorithm>
#include <cmath>
#include <format>
#include <iterator>
#include <limits>
#include <numbers>
#include <string>
#include <utility>
#include <vector>

#include "simopt/linalg/symeig.hpp"
#include "simopt/reduced_problem.hpp"

namespace simopt::gallery {

using Describe = std::vector<std::pair<std::string, std::string>>;

inline std::string fmtVec(const Vec& v) {
    std::string s = "[";
    for (std::size_t i = 0; i < v.size(); ++i) std::format_to(std::back_inserter(s), "{}{:.17g}", i ? "," : "", v[i]);
    return s + ']';
}

/// ||K||_2 of a matrix with few rows (n) and many columns, from the n x n Gram matrix.
inline double spectralNormRows(const std::vector<Vec>& rows) {
    Mat G(rows.size());
    for (std::size_t i = 0; i < rows.size(); ++i)
        for (std::size_t j = 0; j <= i; ++j) G(i, j) = G(j, i) = dot(rows[i], rows[j]);
    const Vec ev = linalg::symmetricEigenvalues(G);
    return std::sqrt(std::max(0.0, *std::max_element(ev.begin(), ev.end())));
}

/// General tridiagonal solve (Thomas, no pivoting: the gallery matrices are diagonally dominant
/// M-matrices or Jacobians close to them). a: sub-diagonal (a[0] unused), b: diagonal,
/// c: super-diagonal (c[n-1] unused); d: right-hand side on entry, solution on exit.
inline void thomas(const Vec& a, const Vec& b, const Vec& c, Vec& d, Vec& cp) {
    const std::size_t n = b.size();
    cp.resize(n);
    double m = b[0];
    cp[0] = c[0] / m;
    d[0] /= m;
    for (std::size_t i = 1; i < n; ++i) {
        m = b[i] - a[i] * cp[i - 1];
        cp[i] = i + 1 < n ? c[i] / m : 0.0;
        d[i] = (d[i] - a[i] * d[i - 1]) / m;
    }
    for (std::size_t i = n - 1; i-- > 0;) d[i] -= cp[i] * d[i + 1];
}
inline void thomas(const Vec& a, const Vec& b, const Vec& c, Vec& d) {
    Vec cp;
    thomas(a, b, c, d, cp);
}

/// LU with partial pivoting of a constant-coefficient (Toeplitz) tridiagonal matrix, as LAPACK's
/// dgttrf/dgttrs: for operators that need not be diagonally dominant at every design z, where the
/// error constants must not fail. solve(b): A x = b in place; transposed: the factors of A^T are
/// built by swapping sub and super.
class PivotedTridiagonal {
public:
    PivotedTridiagonal() = default;
    PivotedTridiagonal(int n, double sub, double diag, double sup) { factor(n, sub, diag, sup); }
    /// Factors A = (sub, diag, sup) of order n, reusing the storage of a previous factorization.
    void factor(int n, double sub, double diag, double sup) {
        n_ = n;
        dl_.assign(std::max(n - 1, 0), sub);
        d_.assign(n, diag);
        du_.assign(std::max(n - 1, 0), sup);
        du2_.assign(std::max(n - 2, 0), 0.0);
        swap_.assign(std::max(n - 1, 0), 0);
        for (int i = 0; i + 1 < n; ++i) {
            if (std::abs(d_[i]) >= std::abs(dl_[i])) {
                require(d_[i] != 0.0, "PivotedTridiagonal: singular matrix");
                const double f = dl_[i] / d_[i];
                dl_[i] = f;
                d_[i + 1] -= f * du_[i];
            } else {
                const double f = d_[i] / dl_[i];
                d_[i] = dl_[i];
                dl_[i] = f;
                const double t = du_[i];
                du_[i] = d_[i + 1];
                d_[i + 1] = t - f * d_[i + 1];
                if (i + 2 < n) {
                    du2_[i] = du_[i + 1];
                    du_[i + 1] = -f * du_[i + 1];
                }
                swap_[i] = 1;
            }
        }
        require(n == 0 || d_[n - 1] != 0.0, "PivotedTridiagonal: singular matrix");
    }
    void solve(double* b) const {
        const int n = n_;
        for (int i = 0; i + 1 < n; ++i) {
            if (!swap_[i]) {
                b[i + 1] -= dl_[i] * b[i];
            } else {
                const double t = b[i];
                b[i] = b[i + 1];
                b[i + 1] = t - dl_[i] * b[i];
            }
        }
        b[n - 1] /= d_[n - 1];
        if (n > 1) b[n - 2] = (b[n - 2] - du_[n - 2] * b[n - 1]) / d_[n - 2];
        for (int i = n - 3; i >= 0; --i) b[i] = (b[i] - du_[i] * b[i + 1] - du2_[i] * b[i + 2]) / d_[i];
    }

private:
    int n_ = 0;
    std::vector<double> dl_, d_, du_, du2_;
    std::vector<unsigned char> swap_;
};

/// Upper bound of ||B||_2 for an n x n matrix stored column-major:
/// min(||B||_F, sqrt(||B||_1 ||B||_inf)), inflated by 1e-10 for rounding.
inline double normBound(const Vec& B, int n) {
    Vec col(n, 0.0), row(n, 0.0);
    double fro2 = 0.0;
    for (int j = 0; j < n; ++j)
        for (int i = 0; i < n; ++i) {
            const double t = std::abs(B[static_cast<std::size_t>(j) * n + i]);
            col[j] += t;
            row[i] += t;
            fro2 += t * t;
        }
    const double n1 = *std::max_element(col.begin(), col.end());
    const double nInf = *std::max_element(row.begin(), row.end());
    return (1.0 + 1e-10) * std::min(std::sqrt(fro2), std::sqrt(n1 * nInf));
}

/// Error constants of a problem R(z, u) = A(z) u - b(z), F = f(u), whose design enters A(z)
/// (the gradient g_j = psi' q_j(u) with q_j = db/dz_j - dA/dz_j u is bilinear in (u, psi)).
/// With du = A^-1 R and dpsi = A^-T (P du + r), P the Hessian of the misfit,
///     g~ - grad F = H R + G r - (dpsi' dA/dz_j du)_j,
///     G rows: g_j = A^-1 q_j(u(z)),   H rows: h_j = A^-T (P g_j + p_j),  p_j = -dA/dz_j' psi(z).
/// The linear part is exact: D_R = ||H||_2, D_psi = ||G||_2 (rows over the whole state).
inline ErrorConstants linearErrorConstants(const std::vector<Vec>& H, const std::vector<Vec>& G) {
    ErrorConstants c;
    c.state = (1.0 + 1e-10) * spectralNormRows(H);
    c.adjoint = (1.0 + 1e-10) * spectralNormRows(G);
    c.dependsOnZ = true;
    return c;
}

/// `count` sensor positions spread evenly over the n unknowns 0..n-1 (sorted, distinct).
inline std::vector<int> evenSensors(int n, int count) {
    std::vector<int> s;
    for (int k = 0; k < count; ++k) s.push_back(static_cast<int>(std::lround((k + 0.5) * n / count - 0.5)));
    s.erase(std::unique(s.begin(), s.end()), s.end());
    return s;
}

/// Weighted least-squares misfit F = sum_s ((u_s - d_s) / scale)^2 at the sensors, and its
/// derivative dF/du (written at the sensor entries of `out`, zero elsewhere).
struct Misfit {
    std::vector<int> sensors;
    Vec data;
    double scale = 1.0;
    double value(const Vec& u) const {
        double f = 0.0;
        for (std::size_t k = 0; k < sensors.size(); ++k) f += std::pow((u[sensors[k]] - data[k]) / scale, 2);
        return f;
    }
    void derivative(const Vec& u, Vec& out) const {
        std::fill(out.begin(), out.end(), 0.0);
        for (std::size_t k = 0; k < sensors.size(); ++k)
            out[sensors[k]] = 2.0 * (u[sensors[k]] - data[k]) / (scale * scale);
    }
    /// C' C w / scale^2 * 2: the sensor rows of w, times 2 / scale^2 (for the error constants)
    Vec project(const Vec& w) const {
        Vec out(w.size(), 0.0);
        for (int s : sensors) out[s] = 2.0 * w[s] / (scale * scale);
        return out;
    }
    /// Replaces the data (noisy data), keeping the scale of the noise-free data; false on a size mismatch.
    bool replace(const Vec& d) {
        if (d.size() != data.size()) return false;
        data = d;
        return true;
    }
    /// u at the sensors
    void predict(const Vec& u, Vec& out) const {
        out.resize(sensors.size());
        for (std::size_t k = 0; k < sensors.size(); ++k) out[k] = u[sensors[k]];
    }
    void setData(const Vec& u) {
        data.clear();
        for (int s : sensors) data.push_back(u[s]);
        double m = 0.0;
        for (double d : data) m = std::max(m, std::abs(d));
        scale = m > 0 ? m : 1.0;
    }
};

/// Stops a stationary iteration at rounding level: true when the residual has not halved over the
/// last `window` iterations.
struct StallGuard {
    long window = 200;  // a converging SOR halves its residual within a few dozen sweeps
    double best = std::numeric_limits<double>::infinity();
    long since = 0;
    bool stalled(double r) {
        if (r < 0.5 * best) {
            best = r;
            since = 0;
        }
        return ++since > window;
    }
};

/// Constant-coefficient 5-point stencil on an N x N interior grid with zero Dirichlet data:
///   (A u)_{i,j} = c u_{i,j} + w u_{i-1,j} + e u_{i+1,j} + s u_{i,j-1} + n u_{i,j+1}.
/// Grid vectors are padded to (N+2)^2 and stored column-major, index ix * (N+2) + iy (the layout
/// of simopt::Field), so the boundary entries stay zero.
struct Stencil5 {
    double c = 0, w = 0, e = 0, s = 0, n = 0;
    Stencil5 transposed() const { return {c, e, w, n, s}; }

    /// out = A u - f on the interior; returns ||A u - f||_2 (out may be nullptr)
    double residual(const Vec& u, const Vec& f, int N, Vec* out = nullptr) const {
        const int P = N + 2;
        double r2 = 0.0;
        for (int ix = 1; ix <= N; ++ix)
            for (int iy = 1; iy <= N; ++iy) {
                const int k = ix * P + iy;
                const double r = c * u[k] + w * u[k - P] + e * u[k + P] + s * u[k - 1] + n * u[k + 1] - f[k];
                if (out) (*out)[k] = r;
                r2 += r * r;
            }
        return std::sqrt(r2);
    }

    /// Lexicographic SOR until ||A u - f||_2 < ctl.tol (u: initial guess in, solution out).
    SolveReport sor(double omega, const Vec& f, Vec& u, int N, const SolveControl& ctl) const {
        const int P = N + 2;
        SolveReport rep;
        double r = residual(u, f, N);
        rep.initialResidual = r;
        StallGuard guard;
        while (r >= ctl.tol && rep.iters < ctl.maxIters) {
            for (int ix = 1; ix <= N; ++ix)
                for (int iy = 1; iy <= N; ++iy) {
                    const int k = ix * P + iy;
                    const double rk = c * u[k] + w * u[k - P] + e * u[k + P] + s * u[k - 1] + n * u[k + 1] - f[k];
                    u[k] -= omega * rk / c;
                }
            r = residual(u, f, N);
            ++rep.iters;
            if (!std::isfinite(r) || r > 1e20) {
                rep.status = SolveStatus::Diverged;
                break;
            }
            if (guard.stalled(r)) {
                rep.status = SolveStatus::Stagnated;
                break;
            }
        }
        if (r >= ctl.tol && rep.status == SolveStatus::Converged) rep.status = SolveStatus::MaxIterations;
        rep.residual = r;
        rep.work = 20.0 * N * N * static_cast<double>(rep.iters + 1);
        return rep;
    }
};

/// Banded LU without pivoting (diagonally dominant M-matrices), for the exact error constants.
class BandLU {
public:
    BandLU() = default;
    /// entry(i, j) gives A_ij for |i - j| <= bw
    template <class Entry>
    BandLU(int n, int bw, Entry&& entry) : n_(n), bw_(bw), a_(static_cast<std::size_t>(n) * (2 * bw + 1), 0.0) {
        for (int i = 0; i < n; ++i)
            for (int j = std::max(0, i - bw); j <= std::min(n - 1, i + bw); ++j) at(i, j) = entry(i, j);
        for (int k = 0; k < n; ++k)
            for (int i = k + 1; i <= std::min(n - 1, k + bw); ++i) {
                const double l = at(i, k) /= at(k, k);
                for (int j = k + 1; j <= std::min(n - 1, k + bw); ++j) at(i, j) -= l * at(k, j);
            }
    }
    /// x <- A^-1 x
    void solve(double* x) const {
        for (int i = 0; i < n_; ++i)
            for (int k = std::max(0, i - bw_); k < i; ++k) x[i] -= at(i, k) * x[k];
        for (int i = n_ - 1; i >= 0; --i) {
            for (int k = i + 1; k <= std::min(n_ - 1, i + bw_); ++k) x[i] -= at(i, k) * x[k];
            x[i] /= at(i, i);
        }
    }
    /// x <- A^-T x  (A^T = U^T L^T)
    void solveTransposed(double* x) const {
        for (int i = 0; i < n_; ++i) {
            for (int k = std::max(0, i - bw_); k < i; ++k) x[i] -= at(k, i) * x[k];
            x[i] /= at(i, i);
        }
        for (int i = n_ - 1; i >= 0; --i)
            for (int k = i + 1; k <= std::min(n_ - 1, i + bw_); ++k) x[i] -= at(k, i) * x[k];
    }

private:
    double& at(int i, int j) { return a_[static_cast<std::size_t>(i) * (2 * bw_ + 1) + (j - i + bw_)]; }
    double at(int i, int j) const { return a_[static_cast<std::size_t>(i) * (2 * bw_ + 1) + (j - i + bw_)]; }
    int n_ = 0, bw_ = 0;
    Vec a_;
};

/// Banded LU (bandwidth N) of a 5-point stencil operator on the N x N interior of a padded grid,
/// interior index k = (ix - 1) N + (iy - 1): exact solves for the error constants and the exact
/// reference gradients.
inline BandLU stencilLU(const Stencil5& A, int N) {
    return BandLU(N * N, N, [&](int i, int j) {
        if (i == j) return A.c;
        if (j == i - N) return A.w;
        if (j == i + N) return A.e;
        if (j == i - 1 && i % N != 0) return A.s;
        if (j == i + 1 && j % N != 0) return A.n;
        return 0.0;
    });
}

/// Interior of a padded (N+2)^2 grid vector, as a dense vector of N^2 entries (same order).
inline Vec interior(const Vec& padded, int N) {
    Vec v;
    v.reserve(static_cast<std::size_t>(N) * N);
    for (int ix = 1; ix <= N; ++ix)
        for (int iy = 1; iy <= N; ++iy) v.push_back(padded[ix * (N + 2) + iy]);
    return v;
}
inline Vec padded(const Vec& inner, int N) {
    Vec v(static_cast<std::size_t>(N + 2) * (N + 2), 0.0);
    for (int ix = 1, k = 0; ix <= N; ++ix)
        for (int iy = 1; iy <= N; ++iy) v[ix * (N + 2) + iy] = inner[k++];
    return v;
}

/// Sensors on a count x count lattice of a padded (N+2)^2 grid (linear indices).
inline std::vector<int> latticeSensors(int N, int count) {
    std::vector<int> s;
    for (int a : evenSensors(N, count))
        for (int b : evenSensors(N, count)) s.push_back((a + 1) * (N + 2) + (b + 1));
    return s;
}

}  // namespace simopt::gallery
