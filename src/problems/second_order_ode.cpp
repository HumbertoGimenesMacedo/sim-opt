#include "simopt/problems/second_order_ode.hpp"

#include "simopt/linalg/symeig.hpp"
#include "simopt/linalg/thomas.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <format>
#include <iterator>
#include <limits>

namespace simopt::problems {

namespace {

std::string fmtVec(const Vec& v) {
    std::string s = "[";
    for (std::size_t i = 0; i < v.size(); ++i) std::format_to(std::back_inserter(s), "{}{:.17g}", i ? "," : "", v[i]);
    return s + ']';
}

}  // namespace

SecondOrderOde::SecondOrderOde(Options opt) : opt_(std::move(opt)) {
    require(opt_.M >= 2, "ode: M must be >= 2");
    require(opt_.nP >= 1 && opt_.nP <= opt_.M, "ode: nP must be in [1, M]");
    require(opt_.zRef.size() == 8, "ode: zRef must have 8 entries");
    require(opt_.lambda >= 0.0, "ode: lambda must be >= 0");
    M_ = opt_.M;
    P_ = M_ + 2;
    dx_ = 1.0 / (M_ + 1);
    invDx2_ = 1.0 / (dx_ * dx_);
    inv2Dx_ = 1.0 / (2.0 * dx_);
    cosPi_ = std::cos(M_PI / (M_ + 1));
    x_.resize(P_);
    x2_.resize(P_);
    for (int j = 0; j < P_; ++j) {
        x_[j] = j * dx_;
        x2_[j] = x_[j] * x_[j];
    }
    // Uniform sampling: nP points at the centres of nP equal sub-intervals, snapped to the grid
    // (the same physical locations on every mesh, Sec. 7.2.1).
    for (int i = 0; i < opt_.nP; ++i) {
        const double xi = (i + 0.5) / opt_.nP;
        int idx = static_cast<int>(std::lround(xi / dx_));
        I_.push_back(std::clamp(idx, 0, M_ + 1));
    }
    std::sort(I_.begin(), I_.end());
    I_.erase(std::unique(I_.begin(), I_.end()), I_.end());
    for (int idx : I_) uStar_.push_back(analyticalSolution(opt_.zRef, x_[idx]));
}

SecondOrderOde::State SecondOrderOde::makeState() const { return State(P_); }

SecondOrderOde::Coeffs SecondOrderOde::coeffs(const Vec& z) const {
    const double a = z[0] * invDx2_;
    const double b = z[1] * inv2Dx_;
    return {a - b, z[2] - 2.0 * a, a + b};
}

double SecondOrderOde::cachedRelaxation(const Vec& z, State& ws) const {
    if (z[0] != ws.oz0 || z[1] != ws.oz1 || z[2] != ws.oz2) {
        ws.omega = relaxation(z);
        ws.oz0 = z[0];
        ws.oz1 = z[1];
        ws.oz2 = z[2];
    }
    return ws.omega;
}

double SecondOrderOde::relaxation(const Vec& z) const {
    const Coeffs k = coeffs(z);
    double rho2;
    if (opt_.omega == OmegaFormula::Thesis) {
        rho2 = 4.0 * k.a * k.c * cosPi_ * cosPi_ / (k.b * k.b);  // eq. (2.48)
    } else {
        const double rho = std::abs((k.a + k.c) / std::abs(k.b)) * cosPi_;
        rho2 = rho * rho;
    }
    if (!(rho2 < 1.0)) return 1.0;  // outside Z_ad: plain Gauss-Seidel
    return 2.0 / (1.0 + std::sqrt(1.0 - rho2));
}

SolveReport SecondOrderOde::solveState(const Vec& z, const SolveControl& ctl, State& ws) const {
    Vec& u = ws.u;
    const InitialGuess g =
        (ws.hasState || opt_.stateGuess != InitialGuess::Previous) ? opt_.stateGuess : InitialGuess::Zero;
    if (g == InitialGuess::Zero) {
        std::fill(u.begin() + 1, u.end() - 1, 0.0);
    } else if (g == InitialGuess::BoundaryInterpolation) {
        // as the original code: interior = linear interpolation between the boundary values
        if (std::abs(z[6] - z[7]) < 1e-12) {
            std::fill(u.begin() + 1, u.end() - 1, z[6]);
        } else {
            const double delta = (z[7] - z[6]) / (P_ - 1);
            for (int j = 1; j <= M_; ++j) u[j] = z[6] + j * delta;
        }
    }
    u[0] = z[6];
    u[P_ - 1] = z[7];
    for (int j = 1; j <= M_; ++j) ws.f[j] = z[3] + z[4] * x_[j] + z[5] * x2_[j];

    const Coeffs k = coeffs(z);
    SolveReport rep = linalg::sorTridiagonal(k.a, k.b, k.c, cachedRelaxation(z, ws), ws.f.data(), u.data(), ws.c.data(),
                                             M_, ctl, opt_.sor);
    ws.hasState = rep.usable();
    ws.hasAdjoint = false;
    return rep;
}

SolveReport SecondOrderOde::solveAdjoint(const Vec& z, const SolveControl& ctl, State& ws) const {
    // dF/du = 2 (u_i - u*_i) on I. Interior rows feed the tridiagonal system A^T psi = dF/du;
    // the two Dirichlet rows are recovered afterwards (A has identity rows there).
    std::fill(ws.d.begin(), ws.d.end(), 0.0);
    double dLeft = 0.0, dRight = 0.0;
    for (std::size_t i = 0; i < I_.size(); ++i) {
        const int j = I_[i];
        const double v = 2.0 * (ws.u[j] - uStar_[i]);
        if (j == 0)
            dLeft = v;
        else if (j == P_ - 1)
            dRight = v;
        else
            ws.d[j] = v;
    }
    Vec& y = ws.y;
    // the adjoint has homogeneous Dirichlet rows, so "boundary interpolation" is the zero guess
    if (opt_.adjointGuess != InitialGuess::Previous) std::fill(y.begin(), y.end(), 0.0);
    y[0] = 0.0;
    y[P_ - 1] = 0.0;

    const Coeffs k = coeffs(z);
    // A^T: sub-diagonal c, diagonal b, super-diagonal a (same spectrum, same omega)
    SolveReport rep = linalg::sorTridiagonal(k.c, k.b, k.a, cachedRelaxation(z, ws), ws.d.data(), y.data(), ws.c.data(),
                                             M_, ctl, opt_.sor);
    ws.psiLeft = dLeft - k.a * y[1];
    ws.psiRight = dRight - k.c * y[M_];
    ws.hasAdjoint = rep.usable();
    return rep;
}

void SecondOrderOde::gradient(const Vec& z, const State& ws, Vec& g) const {
    const Vec& u = ws.u;
    const Vec& psi = ws.y;
    // grad = dF/dz - (dR/dz)^T psi, with R_j = z0 D2u + z1 D1u + z2 u - z3 - z4 x - z5 x^2
    // (interior) and R_0 = u_0 - z6, R_{M+1} = u_{M+1} - z7. O(M), no Jacobian is formed.
    double s0 = 0, s1 = 0, s2 = 0, s3 = 0, s4 = 0, s5 = 0;
    for (int j = 1; j <= M_; ++j) {
        const double p = psi[j];
        s0 += p * ((u[j + 1] - 2.0 * u[j] + u[j - 1]) * invDx2_);
        s1 += p * ((u[j + 1] - u[j - 1]) * inv2Dx_);
        s2 += p * u[j];
        s3 += p;
        s4 += p * x_[j];
        s5 += p * x2_[j];
    }
    g.assign(8, 0.0);
    g[0] = -s0 + 2.0 * opt_.lambda * (z[0] - opt_.lambdaTarget);
    g[1] = -s1;
    g[2] = -s2;
    g[3] = s3;
    g[4] = s4;
    g[5] = s5;
    g[6] = ws.psiLeft;
    g[7] = ws.psiRight;
}

namespace {
/// LU with partial pivoting of a constant-coefficient tridiagonal matrix (LAPACK dgttrf/dgttrs):
/// A(z) need not be diagonally dominant for every z, and the constants must not fail there.
class PivotedTridiagonal {
public:
    PivotedTridiagonal(int n, double sub, double diag, double sup)
        : n_(n),
          dl_(std::max(n - 1, 0), sub),
          d_(n, diag),
          du_(std::max(n - 1, 0), sup),
          du2_(std::max(n - 2, 0), 0.0),
          swap_(std::max(n - 1, 0), false) {
        for (int i = 0; i + 1 < n; ++i) {
            if (std::abs(d_[i]) >= std::abs(dl_[i])) {
                require(d_[i] != 0.0, "errorConstants: singular A(z)");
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
                swap_[i] = true;
            }
        }
        require(n == 0 || d_[n - 1] != 0.0, "errorConstants: singular A(z)");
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
    int n_;
    std::vector<double> dl_, d_, du_, du2_;
    std::vector<bool> swap_;
};
}  // namespace

namespace {
/// T x = b in place for the tridiagonal Toeplitz T = (sub, diag, sup) of order n: Gaussian
/// elimination with partial pivoting (LAPACK dgtsv), O(n) and without allocation (w: 3n doubles).
/// False if T is singular.
bool pivotedTridiagonalSolve(int n, double sub, double diag, double sup, double* b, double* w) {
    double* d = w;
    double* du = w + n;
    double* du2 = w + 2 * n;
    for (int i = 0; i < n; ++i) {
        d[i] = diag;
        du[i] = sup;
        du2[i] = 0.0;
    }
    for (int i = 0; i + 1 < n; ++i) {
        if (std::abs(d[i]) >= std::abs(sub)) {
            if (d[i] == 0.0) return false;
            const double f = sub / d[i];
            d[i + 1] -= f * du[i];
            b[i + 1] -= f * b[i];
        } else {  // interchange rows i and i+1
            const double f = d[i] / sub;
            d[i] = sub;
            const double t = du[i];
            du[i] = d[i + 1];
            d[i + 1] = t - f * d[i + 1];
            if (i + 2 < n) {
                du2[i] = du[i + 1];
                du[i + 1] = -f * du2[i];
            }
            const double tb = b[i];
            b[i] = b[i + 1];
            b[i + 1] = tb - f * b[i];
        }
    }
    if (d[n - 1] == 0.0) return false;
    b[n - 1] /= d[n - 1];
    if (n > 1) b[n - 2] = (b[n - 2] - du[n - 2] * b[n - 1]) / d[n - 2];
    for (int i = n - 3; i >= 0; --i) b[i] = (b[i] - du[i] * b[i + 1] - du2[i] * b[i + 2]) / d[i];
    return true;
}
}  // namespace

bool SecondOrderOde::solveExact(const Vec& z, State& ws) const {
    const Coeffs k = coeffs(z);
    {
        Vec& u = ws.u;
        u[0] = z[6];
        u[P_ - 1] = z[7];
        for (int j = 1; j <= M_; ++j) u[j] = ws.f[j] = z[3] + z[4] * x_[j] + z[5] * x2_[j];
        u[1] -= k.a * z[6];
        u[M_] -= k.c * z[7];
        if (!pivotedTridiagonalSolve(M_, k.a, k.b, k.c, u.data() + 1, ws.lu.data())) return false;
        // the adjoint as in solveAdjoint, with A^T psi = dF/du solved exactly
        std::fill(ws.d.begin(), ws.d.end(), 0.0);
        double dLeft = 0.0, dRight = 0.0;
        for (std::size_t i = 0; i < I_.size(); ++i) {
            const int j = I_[i];
            const double v = 2.0 * (u[j] - uStar_[i]);
            if (j == 0)
                dLeft = v;
            else if (j == P_ - 1)
                dRight = v;
            else
                ws.d[j] = v;
        }
        Vec& y = ws.y;
        std::copy(ws.d.begin(), ws.d.end(), y.begin());
        y[0] = 0.0;
        y[P_ - 1] = 0.0;
        if (!pivotedTridiagonalSolve(M_, k.c, k.b, k.a, y.data() + 1, ws.lu.data())) return false;
        ws.psiLeft = dLeft - k.a * y[1];
        ws.psiRight = dRight - k.c * y[M_];
    }
    ws.hasState = ws.hasAdjoint = true;
    return true;
}

std::optional<ErrorConstants> SecondOrderOde::errorConstants(const Vec& z) const {
    // Interior unknowns j = 1..M (index j-1). A = T(a, b, c) (sub, diag, super), R = A u~ - f,
    // A' psi = d(u) with d = 2 S'S (u - u*), r = A' psi~ - d(u~). The gradient is
    //   g = Q(u) psi + const,  rows of Q(u): -(D2 u)', -(D1 u)', -u', 1', x', (x^2)', -a e_1', -c e_M',
    // so with du = A^-1 R, dpsi = A^-T (2 S'S du + r):
    //   g~ - grad F = Q(u) dpsi + Q0(du) psi + Q0(du) dpsi = H R + G r + Q0(du) dpsi,
    //   G = Q A^-T  (rows g_d = A^-1 q_d),  H = (G 2S'S + P) A^-1  (rows h_d = A^-T (2S'S g_d + p_d)),
    // p_0 = -D2 psi, p_1 = D1 psi (D1' = -D1), p_2 = -psi. The second-order term is bounded below
    // with the operator norms of D2 A^-1 and D1 A^-1.
    const int M = M_;
    const Coeffs k = coeffs(z);
    const PivotedTridiagonal TA(M, k.a, k.b, k.c), TAt(M, k.c, k.b, k.a);
    // exact state and adjoint (the right-hand sides' norms are kept for the perturbation bounds)
    Vec u(M);
    for (int j = 0; j < M; ++j) u[j] = z[3] + z[4] * x_[j + 1] + z[5] * x2_[j + 1];
    u[0] -= k.a * z[6];
    u[M - 1] -= k.c * z[7];
    TA.solve(u.data());
    auto uAt = [&](int j) { return j == 0 ? z[6] : (j == M + 1 ? z[7] : u[j - 1]); };  // grid index
    Vec mask(M, 0.0), psi(M, 0.0);
    for (std::size_t i = 0; i < I_.size(); ++i) {
        const int j = I_[i];
        if (j >= 1 && j <= M) {
            mask[j - 1] = 2.0;
            psi[j - 1] = 2.0 * (u[j - 1] - uStar_[i]);
        }
    }
    TAt.solve(psi.data());
    auto psiAt = [&](int j) { return (j < 1 || j > M) ? 0.0 : psi[j - 1]; };
    std::vector<Vec> G(8, Vec(M, 0.0)), H(8, Vec(M, 0.0));
    for (int j = 1; j <= M; ++j) {
        G[0][j - 1] = -(uAt(j + 1) - 2.0 * uAt(j) + uAt(j - 1)) * invDx2_;
        G[1][j - 1] = -(uAt(j + 1) - uAt(j - 1)) * inv2Dx_;
        G[2][j - 1] = -uAt(j);
        G[3][j - 1] = 1.0;
        G[4][j - 1] = x_[j];
        G[5][j - 1] = x2_[j];
        H[0][j - 1] = -(psiAt(j + 1) - 2.0 * psiAt(j) + psiAt(j - 1)) * invDx2_;  // p_d
        H[1][j - 1] = (psiAt(j + 1) - psiAt(j - 1)) * inv2Dx_;
        H[2][j - 1] = -psiAt(j);
    }
    G[6][0] = -k.a;
    G[7][M - 1] = -k.c;
    std::array<double, 8> nQ{}, nV{};
    for (int d = 0; d < 8; ++d) {
        nQ[d] = std::sqrt(dot(G[d], G[d]));
        TA.solve(G[d].data());
        for (int j = 0; j < M; ++j) H[d][j] += mask[j] * G[d][j];
        nV[d] = std::sqrt(dot(H[d], H[d]));
        TAt.solve(H[d].data());
    }
    std::array<double, 8> nG{}, nH{};
    for (int d = 0; d < 8; ++d) {
        nG[d] = std::sqrt(dot(G[d], G[d]));
        nH[d] = std::sqrt(dot(H[d], H[d]));
    }
    auto norm2rows = [](const std::vector<Vec>& rows) {
        Mat Gm(rows.size());
        for (std::size_t i = 0; i < rows.size(); ++i)
            for (std::size_t j = 0; j < rows.size(); ++j) Gm(i, j) = dot(rows[i], rows[j]);
        return std::sqrt(std::max(0.0, linalg::symmetricEigenvalues(Gm).back()));
    };
    // Operator norms at the anchor from the full inverse (M solves): for an M x M matrix B,
    // ||B||_2 <= min(||B||_F, sqrt(||B||_1 ||B||_inf)), an upper bound (power iteration would
    // approach ||B||_2 from below). alpha = ||A^-1||, beta2 = ||D2 A^-1||, beta1 = ||D1 A^-1|| and
    // the same with A^-T (D2, D1 with zero boundary values). beta ~ 1/z0, far below ||D2|| alpha.
    Vec Ainv(static_cast<std::size_t>(M) * M), AinvT(static_cast<std::size_t>(M) * M);  // column-major
    for (int j = 0; j < M; ++j) {
        double* col = Ainv.data() + static_cast<std::size_t>(j) * M;
        std::fill(col, col + M, 0.0);
        col[j] = 1.0;
        TA.solve(col);
    }
    for (int j = 0; j < M; ++j)
        for (int i = 0; i < M; ++i)
            AinvT[static_cast<std::size_t>(j) * M + i] = Ainv[static_cast<std::size_t>(i) * M + j];
    auto normBound = [M](const Vec& B) {
        Vec col(M, 0.0), row(M, 0.0);
        double fro2 = 0.0;
        for (int j = 0; j < M; ++j)
            for (int i = 0; i < M; ++i) {
                const double t = std::abs(B[static_cast<std::size_t>(j) * M + i]);
                col[j] += t;
                row[i] += t;
                fro2 += t * t;
            }
        const double n1 = *std::max_element(col.begin(), col.end());
        const double nInf = *std::max_element(row.begin(), row.end());
        return (1.0 + 1e-10) * std::min(std::sqrt(fro2), std::sqrt(n1 * nInf));
    };
    auto applyD = [&](const Vec& B, bool second) {
        Vec out(B.size());
        for (int j = 0; j < M; ++j) {
            const double* b = B.data() + static_cast<std::size_t>(j) * M;
            double* o = out.data() + static_cast<std::size_t>(j) * M;
            for (int i = 0; i < M; ++i) {
                const double l = i > 0 ? b[i - 1] : 0.0, r = i + 1 < M ? b[i + 1] : 0.0;
                o[i] = second ? (r - 2.0 * b[i] + l) * invDx2_ : (r - l) * inv2Dx_;
            }
        }
        return out;
    };
    const double alpha = normBound(Ainv);
    const double beta2 = normBound(applyD(Ainv, true)), beta1 = normBound(applyD(Ainv, false));
    const double beta2t = normBound(applyD(AinvT, true)), beta1t = normBound(applyD(AinvT, false));
    double c1n = 0.0, cMn = 0.0;  // ||A^-1 e_1||, ||A^-1 e_M||
    for (int i = 0; i < M; ++i) {
        c1n += Ainv[i] * Ainv[i];
        cMn += Ainv[static_cast<std::size_t>(M - 1) * M + i] * Ainv[static_cast<std::size_t>(M - 1) * M + i];
    }
    c1n = std::sqrt(c1n);
    cMn = std::sqrt(cMn);
    // second-order term: rows of Q0(du) dpsi are -(D2 du)'dpsi, -(D1 du)'dpsi, -du'dpsi with
    // du = A^-1 R, dpsi = A^-T (2 S'S du + r): ||.|| <= sqrt(beta2^2 + beta1^2 + alpha^2) ||R|| alpha (2 alpha ||R|| + ||r||)
    ErrorConstants c;
    c.state = (1.0 + 1e-10) * norm2rows(H);
    c.adjoint = (1.0 + 1e-10) * norm2rows(G);
    c.dependsOnZ = true;
    c.quadratic = std::sqrt(beta2 * beta2 + beta1 * beta1 + alpha * alpha) * alpha;
    c.stateGain = 2.0 * alpha;
    {  // exact gradient norm at z (same formulas as reducedGradient)
        double s0 = 0, s1 = 0, s2 = 0, s3 = 0, s4 = 0, s5 = 0;
        for (int j = 1; j <= M; ++j) {
            const double p = psiAt(j);
            s0 += p * (uAt(j + 1) - 2.0 * uAt(j) + uAt(j - 1)) * invDx2_;
            s1 += p * (uAt(j + 1) - uAt(j - 1)) * inv2Dx_;
            s2 += p * uAt(j);
            s3 += p;
            s4 += p * x_[j];
            s5 += p * x2_[j];
        }
        double dL = 0.0, dR = 0.0;
        for (std::size_t i = 0; i < I_.size(); ++i) {
            if (I_[i] == 0) dL = 2.0 * (z[6] - uStar_[i]);
            if (I_[i] == P_ - 1) dR = 2.0 * (z[7] - uStar_[i]);
        }
        const double g[8] = {-s0 + 2.0 * opt_.lambda * (z[0] - opt_.lambdaTarget),
                             -s1,
                             -s2,
                             s3,
                             s4,
                             s5,
                             dL - k.a * psiAt(1),
                             dR - k.c * psiAt(M)};
        double n2 = 0.0;
        for (double gi : g) n2 += gi * gi;
        c.gradNorm = std::sqrt(n2);
    }
    // Perturbation bounds around the anchor zc. dA = A(z) - A(zc) is Toeplitz tridiagonal,
    // ||dA||_2 <= |da| + |db| + |dc| =: delta; with kappa = 1/(1 - alpha delta),
    // A(z)^-1 = A_c^-1 (I + dA A_c^-1)^-1 and A(z)^-T = A_c^-T (I + A_c^-1 dA)^-T, so
    // ||B A(z)^-1|| <= kappa ||B A_c^-1|| and ||B A(z)^-T|| <= kappa ||B A_c^-T||:
    // ah = kappa alpha bounds ||A(z)^-1|| and kappa beta bounds ||D A(z)^-1||. Then
    //   du = A^-1 w,  w = df - dA u_c                    ||w|| <= W = ||df|| + delta ||u_c||
    //   dpsi = A^-T y, y = mask du - dA' psi_c          ||y|| <= Y = 2 ah W + delta ||psi_c||
    //   dg_d = A^-1 dq_d - A^-1 dA g_d,c                 (q_0, q_1 also move with z6, z7)
    //   dh_d = A^-T (mask dg_d + dp_d) - A^-T dA' h_d,c
    // and D_psi(z) <= ||G_c|| + ||dG||_F, D_R(z) <= ||H_c|| + ||dH||_F.
    {
        double n1 = 0.0, nx = 0.0, nx2 = 0.0;
        for (int j = 1; j <= M; ++j) {
            n1 += 1.0;
            nx += x_[j] * x_[j];
            nx2 += x2_[j] * x2_[j];
        }
        struct Anchor {
            Vec zc;
            Coeffs kc;
            double alpha, beta2, beta1, beta2t, beta1t, c1n, cMn, nU, nPsi, Gc, Hc, gradNorm, n1, nx, nx2, invDx2,
                inv2Dx;
            std::array<double, 8> nG, nH;
        };
        const Anchor an{z,
                        k,
                        alpha,
                        beta2,
                        beta1,
                        beta2t,
                        beta1t,
                        c1n,
                        cMn,
                        std::sqrt(dot(u, u)),
                        std::sqrt(dot(psi, psi)),
                        c.adjoint,
                        c.state,
                        c.gradNorm,
                        std::sqrt(n1),
                        std::sqrt(nx),
                        std::sqrt(nx2),
                        invDx2_,
                        inv2Dx_,
                        nG,
                        nH};
        c.near = [an](const Vec& zn) -> std::optional<ErrorConstants> {
            const auto sq = [](double v) { return v * v; };
            const double ta = zn[0] * an.invDx2, tb = zn[1] * an.inv2Dx;
            const double a = ta - tb, b = zn[2] - 2.0 * ta, cc = ta + tb;
            const double da = a - an.kc.a, dc = cc - an.kc.c;
            const double delta = std::abs(da) + std::abs(b - an.kc.b) + std::abs(dc);
            if (!(an.alpha * delta < 0.5)) return std::nullopt;
            const double kap = 1.0 / (1.0 - an.alpha * delta), ah = kap * an.alpha;
            const double dz6 = std::abs(zn[6] - an.zc[6]), dz7 = std::abs(zn[7] - an.zc[7]);
            const double df = std::abs(zn[3] - an.zc[3]) * an.n1 + std::abs(zn[4] - an.zc[4]) * an.nx +
                std::abs(zn[5] - an.zc[5]) * an.nx2 +
                std::sqrt(sq(a * zn[6] - an.kc.a * an.zc[6]) + sq(cc * zn[7] - an.kc.c * an.zc[7]));
            const double W = df + delta * an.nU;
            const double du = ah * W;
            const double bnd = kap * (dz6 * an.c1n + dz7 * an.cMn);  // ||A^-1 (dz6 e_1 + dz7 e_M)|| bound
            const double Aq[8] = {ah * kap * an.beta2 * W + an.invDx2 * bnd,  // ||A^-1 dq_d||
                                  ah * kap * an.beta1 * W + an.inv2Dx * bnd,
                                  ah * du,
                                  0.0,
                                  0.0,
                                  0.0,
                                  kap * std::abs(da) * an.c1n,
                                  kap * std::abs(dc) * an.cMn};
            const double Y = 2.0 * du + delta * an.nPsi;
            const double dpsi = ah * Y;
            const double Ap[8] = {ah * kap * an.beta2t * Y, ah * kap * an.beta1t * Y, ah * dpsi, 0, 0, 0, 0, 0};
            double sG = 0.0, sH = 0.0;
            for (int d = 0; d < 8; ++d) {
                const double dg = Aq[d] + ah * delta * an.nG[d];
                const double dh = ah * 2.0 * dg + Ap[d] + ah * delta * an.nH[d];
                sG += dg * dg;
                sH += dh * dh;
            }
            ErrorConstants e;
            e.adjoint = an.Gc + std::sqrt(sG);
            e.state = an.Hc + std::sqrt(sH);
            e.dependsOnZ = true;
            e.quadratic = std::sqrt(kap * kap * (an.beta2 * an.beta2 + an.beta1 * an.beta1) + ah * ah) * ah;
            e.stateGain = 2.0 * ah;
            e.gradNorm = an.gradNorm;
            return e;
        };
    }
    return c;
}

double SecondOrderOde::objective(const Vec& z, const State& ws) const {
    double f = 0.0;
    for (std::size_t i = 0; i < I_.size(); ++i) {
        const double e = ws.u[I_[i]] - uStar_[i];
        f += e * e;
    }
    const double r = z[0] - opt_.lambdaTarget;
    return f + opt_.lambda * r * r;
}

void SecondOrderOde::resetWarmStart(State& ws, Equation eq) const {
    if (eq == Equation::State) {
        std::fill(ws.u.begin(), ws.u.end(), 0.0);
        ws.hasState = false;
    } else {
        std::fill(ws.y.begin(), ws.y.end(), 0.0);
    }
    ws.hasAdjoint = false;
}

Field SecondOrderOde::stateField(const State& ws) const {
    Field fld;
    fld.name = "u";
    fld.rows = P_;
    fld.cols = 1;
    fld.x = x_;
    fld.values = ws.u;
    return fld;
}

Measurements SecondOrderOde::measurements() const {
    Measurements m;
    for (std::size_t i = 0; i < I_.size(); ++i) {
        m.index.push_back(I_[i]);
        m.x.push_back(x_[I_[i]]);
        m.target.push_back(uStar_[i]);
    }
    return m;
}

std::vector<std::pair<std::string, std::string>> SecondOrderOde::describe() const {
    return {{"type", "ode"},
            {"M", std::to_string(M_)},
            {"nP", std::to_string(opt_.nP)},
            {"measurements", std::to_string(I_.size())},
            {"z_ref", fmtVec(opt_.zRef)},
            {"lambda", std::to_string(opt_.lambda)},
            {"omega", opt_.omega == OmegaFormula::Thesis ? "thesis_eq_2_48" : "legacy"},
            {"state_guess", toString(opt_.stateGuess)},
            {"adjoint_guess", toString(opt_.adjointGuess)},
            {"state_solver", "sor"},
            {"adjoint_solver", "sor"}};
}

double SecondOrderOde::analyticalSolution(const Vec& z, double x) {
    require(z.size() == 8, "ode: analyticalSolution expects 8 parameters");
    require(std::abs(z[0]) > 1e-14 && std::abs(z[2]) > 1e-14, "ode: z0 and z2 must be nonzero");
    const double disc = z[1] * z[1] - 4.0 * z[0] * z[2];
    require(disc >= 0.0, "ode: analyticalSolution needs real characteristic roots");
    const double sq = std::sqrt(disc);
    const double rp = 0.5 * (-z[1] + sq) / z[0];
    const double rm = 0.5 * (-z[1] - sq) / z[0];
    const double z2 = z[2], z22 = z2 * z2, z23 = z22 * z2;
    // particular solution y_p(x) = A x^2 + B x + C
    const double A = z[5] / z2;
    const double B = z[4] / z2 - 2.0 * z[1] * z[5] / z22;
    const double C = z[3] / z2 - z[1] * z[4] / z22 - 2.0 * z[0] * z[5] / z22 + 2.0 * z[1] * z[1] * z[5] / z23;
    // homogeneous part k1 e^{rm x} + k2 e^{rp x} matching y(0) = z6, y(1) = z7
    const double y0 = z[6] - C;
    const double y1 = z[7] - (A + B + C);
    const double ep = std::exp(rp), em = std::exp(rm);
    const double den = ep - em;
    const double k1 = (y0 * ep - y1) / den;
    const double k2 = (y1 - y0 * em) / den;
    return k1 * std::exp(rm * x) + k2 * std::exp(rp * x) + A * x * x + B * x + C;
}

}  // namespace simopt::problems

#include "simopt/reduced_problem.hpp"
static_assert(simopt::ReducedProblem<simopt::problems::SecondOrderOde>);
