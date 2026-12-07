#include "simopt/problems/laplace2d.hpp"

#include "simopt/linalg/symeig.hpp"

#include <algorithm>
#include <cmath>
#include <format>
#include <iterator>
#include <limits>
#include <numeric>
#include <set>

#include "simopt/core/rng.hpp"

namespace simopt::problems {

namespace {

double poly(const Vec& z, double y) {  // Horner, as the original code
    double v = 0.0;
    for (int k = static_cast<int>(z.size()) - 1; k >= 0; --k) v = v * y + z[k];
    return v;
}

std::string fmtVec(const Vec& v) {
    std::string s = "[";
    for (std::size_t i = 0; i < v.size(); ++i) std::format_to(std::back_inserter(s), "{}{:.17g}", i ? "," : "", v[i]);
    return s + ']';
}

}  // namespace

Laplace2D::Laplace2D(Options opt) : opt_(std::move(opt)) {
    require(opt_.M >= 3, "laplace: M must be >= 3");
    require(opt_.degree >= 0, "laplace: degree must be >= 0");
    require(static_cast<int>(opt_.zRef.size()) == opt_.degree + 1, "laplace: zRef must have degree+1 entries");
    require(opt_.nu >= 1 && opt_.nu <= 4, "laplace: nu must be in 1..4");
    require(opt_.nAlpha >= 1, "laplace: nAlpha must be >= 1");
    M_ = opt_.M;
    P_ = M_ + 2;
    h_ = 1.0 / (M_ + 1);
    invH2_ = 1.0 / (h_ * h_);

    // ---- AF1 parameters, eq. (2.106) ----
    double aL, aH;
    if (opt_.alphaRange == AlphaRange::Thesis) {
        aL = 2.0 * invH2_ * (1.0 - std::cos(M_PI / (M_ + 1)));         // mu_1
        aH = 2.0 * invH2_ * (1.0 - std::cos(M_ * M_PI / (M_ + 1)));    // mu_M
    } else {
        aL = 1.0;
        aH = 4.0 * invH2_;
    }
    const int nA = opt_.nAlpha;
    for (int i = 0; i < nA; ++i)
        alpha_.push_back(nA == 1 ? std::sqrt(aL * aH) : aH * std::pow(aL / aH, double(i) / (nA - 1)));
    for (double a : alpha_) adi_.emplace_back(M_, -invH2_, a + 2.0 * invH2_, -invH2_);

    // ---- adjoint preconditioner ----
    precondLine_ = linalg::ToeplitzThomas(M_, 1.0, -4.0, 1.0);
    if (opt_.precondOmega > 0.0) {
        omegaP_ = opt_.precondOmega;
    } else if (opt_.precondRule == Options::PrecondOmega::LineSor) {
        // block Jacobi with column blocks: spectral radius cos(pi h)/(2 - cos(pi h)); the matrix
        // is block consistently ordered, so Young's formula gives the optimal SOR weight
        const double cs = std::cos(M_PI * h_);
        const double rho = cs / (2.0 - cs);
        omegaP_ = 2.0 / (1.0 + std::sqrt(1.0 - rho * rho));
    } else {
        omegaP_ = std::clamp(2.08188 - 2.52909 / std::pow(double(M_), 0.59664), 1.0, 2.0);
    }
    if (opt_.restart.kind == linalg::GmresRestart::Kind::LegacyAdaptive) opt_.restart.gridM = M_;

    buildSamples();
    buildErrorConstants();
}

namespace {
/// x = L^{-1} f for the unscaled 5-point Laplacian L (diagonal -4, neighbours 1) on the M x M
/// interior with homogeneous Dirichlet data; index c*M + r. Exact: sine transform along c
/// (L = T (+) T, T = tridiag(1, -2, 1), eigenvectors sin(j k pi/(M+1))), then one tridiagonal
/// solve per mode along r. O(M^3); used only for the error constants and the exact reference
/// gradients. S: the orthonormal sine matrix (sineMatrix).
Vec sineMatrix(int M) {
    const double s = std::sqrt(2.0 / (M + 1));
    Vec S(static_cast<std::size_t>(M) * M);
    for (int j = 0; j < M; ++j)
        for (int k = 0; k < M; ++k) S[j * M + k] = s * std::sin((j + 1.0) * (k + 1.0) * M_PI / (M + 1));
    return S;
}
void dirichletSolve(int M, const Vec& S, const Vec& f, Vec& x) {
    Vec fh(f.size(), 0.0);
    for (int k = 0; k < M; ++k)
        for (int c = 0; c < M; ++c) {
            const double w = S[c * M + k];
            for (int r = 0; r < M; ++r) fh[k * M + r] += w * f[c * M + r];
        }
    for (int k = 0; k < M; ++k) {
        const double mu = -2.0 + 2.0 * std::cos((k + 1.0) * M_PI / (M + 1));
        linalg::ToeplitzThomas(M, 1.0, -2.0 + mu, 1.0).solve(fh.data() + k * M);
    }
    x.assign(f.size(), 0.0);
    for (int c = 0; c < M; ++c)
        for (int k = 0; k < M; ++k) {
            const double w = S[c * M + k];
            for (int r = 0; r < M; ++r) x[c * M + r] += w * fh[k * M + r];
        }
}

double largestSingularValue(const std::vector<Vec>& rows) {  // ||A||_2 from the Gram matrix A A'
    const std::size_t m = rows.size();
    Mat G(m);
    for (std::size_t i = 0; i < m; ++i)
        for (std::size_t j = 0; j < m; ++j) G(i, j) = dot(rows[i], rows[j]);
    const Vec ev = linalg::symmetricEigenvalues(G);
    return std::sqrt(std::max(0.0, ev.back()));
}
}  // namespace

void Laplace2D::buildErrorConstants() {
    // Interior unknowns (column c = 1..M, row r = 1..M) at index (c-1)*M + (r-1). The adjoint
    // system decouples: its interior rows are L psi_int = b_int (the boundary rows only recover
    // psi on y = 0, 1), and the gradient reads psi_int on the last interior column only:
    //   e_d = -sum_{r=1..M} (r h)^d dpsi(M, r),   dpsi_int = L^{-1}(2 S'S du - r_int),
    //   du = h^2 L^{-1} R  (the AF1 residual is R = L u / h^2 on the interior).
    // Hence e = H R - G r_int with G = W' E L^{-1}, H = 2 h^2 G S'S L^{-1}, and since L is
    // symmetric the rows of G and H are g_d = L^{-1} E' w_d, h_d = h^2 L^{-1} (2 S'S g_d).
    // ||r_int|| <= ||r_psi|| (GMRES reports the residual over all rows).
    const int M = M_;
    sine_ = sineMatrix(M);
    const std::size_t nd = designDim(), ni = static_cast<std::size_t>(M) * M;
    std::vector<double> mask(ni, 0.0);
    for (const int id : I_) {
        const int col = id / P_, row = id % P_;
        if (col >= 1 && col <= M && row >= 1 && row <= M) mask[(col - 1) * M + (row - 1)] = 2.0;
    }
    std::vector<Vec> G(nd), H(nd);
    for (std::size_t d = 0; d < nd; ++d) {
        Vec rhs(ni, 0.0);
        for (int r = 0; r < M; ++r) rhs[(M - 1) * M + r] = std::pow((r + 1) * h_, double(d));
        dirichletSolve(M, sine_, rhs, G[d]);
        for (std::size_t i = 0; i < ni; ++i) rhs[i] = mask[i] * G[d][i];
        dirichletSolve(M, sine_, rhs, H[d]);
        for (double& v : H[d]) v *= h_ * h_;
    }
    errorConstants_.state = largestSingularValue(H);
    errorConstants_.adjoint = largestSingularValue(G);
    errorConstants_.dependsOnZ = false;
}

void Laplace2D::buildSamples() {
    // Latin hypercube over the (M+1)^2 cells: one cell per row and per column of cells,
    // then nu of its vertices (Sec. 2.2.4.3); union of all of them (overlaps counted once).
    PortableRng rng(opt_.seed);
    std::vector<int> xb(M_ + 1), yb(M_ + 1);
    std::iota(xb.begin(), xb.end(), 0);
    std::iota(yb.begin(), yb.end(), 0);
    rng.shuffle(xb);
    rng.shuffle(yb);
    std::set<int> idx;
    for (int i = 0; i <= M_; ++i) {
        const int c0 = xb[i], r0 = yb[i];
        std::vector<std::pair<int, int>> v = {{c0, r0}, {c0 + 1, r0}, {c0, r0 + 1}, {c0 + 1, r0 + 1}};
        for (int k = 0; k < opt_.nu; ++k) {
            const std::size_t pick = static_cast<std::size_t>(rng.below(v.size()));
            idx.insert(v[pick].first * P_ + v[pick].second);
            v.erase(v.begin() + static_cast<std::ptrdiff_t>(pick));
        }
    }
    idx.insert((P_ - 1) * P_ + 0);       // corners of the x = 1 edge
    idx.insert((P_ - 1) * P_ + P_ - 1);
    I_.assign(idx.begin(), idx.end());
    for (int id : I_) {
        const int col = id / P_, row = id % P_;
        uStar_.push_back(analyticalSolution(opt_.zRef, col * h_, row * h_));
    }
}

Laplace2D::State Laplace2D::makeState() const { return State(M_, P_); }

bool Laplace2D::solveExact(const Vec& z, State& ws) const {
    // state: zero Dirichlet data except u = f(y; z) on x = 1; interior L u_int = -(x = 1 neighbours)
    const int M = M_, P = P_;
    const std::size_t ni = static_cast<std::size_t>(M) * M;
    std::fill(ws.U.begin(), ws.U.end(), 0.0);
    for (int r = 0; r < P; ++r) ws.U[(P - 1) * P + r] = poly(z, r * h_);
    Vec rhs(ni, 0.0), x;
    for (int r = 1; r <= M; ++r) rhs[(M - 1) * M + (r - 1)] = -ws.U[(P - 1) * P + r];
    dirichletSolve(M, sine_, rhs, x);
    for (int c = 1; c <= M; ++c)
        for (int r = 1; r <= M; ++r) ws.U[c * P + r] = x[(c - 1) * M + (r - 1)];
    // adjoint (as solveAdjoint): interior rows L psi_int = b_int, boundary rows psi_0 = b_0 - psi_1,
    // psi_{M+1} = b_{M+1} - psi_M
    std::fill(ws.b.begin(), ws.b.end(), 0.0);
    std::fill(ws.dEdge.begin(), ws.dEdge.end(), 0.0);
    for (std::size_t i = 0; i < I_.size(); ++i) {
        const int id = I_[i];
        const double v = 2.0 * (ws.U[id] - uStar_[i]);
        const int col = id / P, row = id % P;
        if (col >= 1 && col <= M)
            ws.b[(col - 1) * P + row] = v;
        else if (col == P - 1)
            ws.dEdge[row] = v;
    }
    for (int c = 0; c < M; ++c)
        for (int r = 1; r <= M; ++r) rhs[c * M + (r - 1)] = ws.b[c * P + r];
    dirichletSolve(M, sine_, rhs, x);
    for (int c = 0; c < M; ++c) {
        double* pc = ws.psi.data() + c * P;
        for (int r = 1; r <= M; ++r) pc[r] = x[c * M + (r - 1)];
        pc[0] = ws.b[c * P] - pc[1];
        pc[P - 1] = ws.b[c * P + P - 1] - pc[M];
    }
    ws.hasState = ws.hasAdjoint = true;
    return true;
}

SolveReport Laplace2D::solveState(const Vec& z, const SolveControl& ctl, State& ws) const {
    Stopwatch sw;
    double* U = ws.U.data();
    double* F = ws.F.data();
    if (!(ws.hasState && opt_.stateGuess == InitialGuess::Previous)) std::fill(ws.U.begin(), ws.U.end(), 0.0);
    for (int r = 0; r < P_; ++r) U[(P_ - 1) * P_ + r] = poly(z, r * h_);

    SolveReport rep;
    const double tol2 = ctl.tol * ctl.tol;
    const long maxIt = std::min(ctl.maxIters, opt_.maxStateIters);
    const int nA = static_cast<int>(alpha_.size());
    double best = std::numeric_limits<double>::infinity();
    int stagnation = 0;
    long n = 0;
    for (;; ++n) {
        const int ia = static_cast<int>(n % nA);
        const double alpha = alpha_[ia];
        const linalg::ToeplitzThomas& line = adi_[ia];
        // ---- pass 1: residual L = Laplace_h(U) (scaled by 1/h^2, as Alg. 2), its norm, and the
        //      column sweep (2.111) T f_k = alpha L_k solved while the column is in cache ----
        // columns in groups of four: residual (four partial sums, so the stencil is not serialized
        // by one accumulator), then the four column solves interleaved while still in cache
        double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
        auto residualColumn = [&](int c) {
            const double* Uc = U + c * P_;
            const double* Ul = Uc - P_;
            const double* Ur = Uc + P_;
            double* Fc = F + c * P_;
            int r = 1;
            for (; r + 3 <= M_; r += 4) {
                const double L0 = (Uc[r + 1] + Uc[r - 1] + Ur[r] + Ul[r] - 4.0 * Uc[r]) * invH2_;
                const double L1 = (Uc[r + 2] + Uc[r] + Ur[r + 1] + Ul[r + 1] - 4.0 * Uc[r + 1]) * invH2_;
                const double L2 = (Uc[r + 3] + Uc[r + 1] + Ur[r + 2] + Ul[r + 2] - 4.0 * Uc[r + 2]) * invH2_;
                const double L3 = (Uc[r + 4] + Uc[r + 2] + Ur[r + 3] + Ul[r + 3] - 4.0 * Uc[r + 3]) * invH2_;
                s0 += L0 * L0;
                s1 += L1 * L1;
                s2 += L2 * L2;
                s3 += L3 * L3;
                Fc[r] = alpha * L0;
                Fc[r + 1] = alpha * L1;
                Fc[r + 2] = alpha * L2;
                Fc[r + 3] = alpha * L3;
            }
            for (; r <= M_; ++r) {
                const double L = (Uc[r + 1] + Uc[r - 1] + Ur[r] + Ul[r] - 4.0 * Uc[r]) * invH2_;
                s0 += L * L;
                Fc[r] = alpha * L;
            }
        };
        int c = 1;
        for (; c + 3 <= M_; c += 4) {
            for (int q = 0; q < 4; ++q) residualColumn(c + q);
            line.solve4(F + c * P_ + 1, P_);
        }
        for (; c <= M_; ++c) {
            residualColumn(c);
            line.solve(F + c * P_ + 1);
        }
        const double s = (s0 + s1) + (s2 + s3);
        const double res = std::sqrt(s);
        if (n == 0) rep.initialResidual = res;
        rep.residual = res;
        if (!std::isfinite(res) || res > 1e20) {
            rep.status = SolveStatus::Diverged;
            break;
        }
        if (res < 0.9999 * best) {
            best = res;
            stagnation = 0;
        } else
            ++stagnation;
        if (s < tol2) {
            rep.status = SolveStatus::Converged;
            break;
        }
        if (stagnation >= opt_.stagnationWindow) {
            rep.status = SolveStatus::Stagnated;
            break;
        }
        if (n >= maxIt) {
            rep.status = SolveStatus::MaxIterations;
            break;
        }
        // ---- pass 2: row sweep (2.112), all rows at once, and U <- U + C ----
        line.solveBatchedAccumulate(F + P_ + 1, M_, P_, U + P_ + 1, P_);
    }
    rep.iters = n;
    // per node: residual pass 10 + column Thomas 5 (every pass); row Thomas + accumulate 6
    rep.work = double(M_) * M_ * (15.0 * double(n + 1) + 6.0 * double(n));
    rep.seconds = sw.seconds();
    ws.hasState = rep.usable();
    ws.hasAdjoint = false;
    return rep;
}

SolveReport Laplace2D::solveAdjoint(const Vec& /*z*/, const SolveControl& ctl, State& ws) const {
    const int M = M_, P = P_;
    const int n = M * P;
    std::fill(ws.b.begin(), ws.b.end(), 0.0);
    std::fill(ws.dEdge.begin(), ws.dEdge.end(), 0.0);
    for (std::size_t i = 0; i < I_.size(); ++i) {
        const int id = I_[i];
        const double v = 2.0 * (ws.U[id] - uStar_[i]);
        const int col = id / P, row = id % P;
        if (col >= 1 && col <= M)
            ws.b[(col - 1) * P + row] = v;
        else if (col == P - 1)
            ws.dEdge[row] = v;
        // col == 0: affects only psi on x = 0, which does not enter the gradient
    }
    if (opt_.adjointGuess != InitialGuess::Previous) std::fill(ws.psi.begin(), ws.psi.end(), 0.0);

    const double* zeros = ws.zeros.data();
    // y = A^T x restricted to the interior columns (blocks T^T on the diagonal, B off-diagonal)
    auto applyA = [M, P, zeros](const double* x, double* y) {
        for (int c = 0; c < M; ++c) {
            const double* xc = x + c * P;
            const double* xl = c > 0 ? xc - P : zeros;
            const double* xr = c < M - 1 ? xc + P : zeros;
            double* yc = y + c * P;
            yc[0] = xc[0] + xc[1];
            yc[1] = -4.0 * xc[1] + xc[2] + xl[1] + xr[1];
            for (int r = 2; r < M; ++r) yc[r] = -4.0 * xc[r] + xc[r - 1] + xc[r + 1] + xl[r] + xr[r];
            yc[M] = -4.0 * xc[M] + xc[M - 1] + xl[M] + xr[M];
            yc[P - 1] = xc[P - 1] + xc[M];
        }
    };
    // z = M^{-1} v: forward block-SOR sweep, each diagonal block solved exactly by Thomas
    const double om = omegaP_;
    const linalg::ToeplitzThomas& line = precondLine_;
    auto applyP = [M, P, om, &line, zeros](const double* v, double* z) {
        for (int c = 0; c < M; ++c) {
            const double* vc = v + c * P;
            const double* zp = c > 0 ? z + (c - 1) * P : zeros;
            double* zc = z + c * P;
            for (int r = 1; r <= M; ++r) zc[r] = vc[r] - om * zp[r];
            line.solve(zc + 1);
            zc[0] = vc[0] - zc[1];
            zc[P - 1] = vc[P - 1] - zc[M];
        }
    };
    // cost per application: A^T 5 flops per unknown; P: update 2 + one Thomas solve per column.
    // That solve is a serial recurrence (each row waits for the previous one, ~4 dependent
    // operations of latency ~4 cycles), unlike the ADI sweeps, which interleave independent lines:
    // it is charged 15 per row instead of its 5 flops (fitted once against wall-clock time, M = 32
    // and 64; the split it gives matches cost_split = "measured" within a few percent)
    const linalg::GmresCost cost{5.0 * n, 17.0 * M * M + 2.0 * M};
    SolveReport rep = linalg::gmres(applyA, applyP, ws.b.data(), ws.psi.data(), n, opt_.restart, ctl, ws.gmres, cost);
    ws.hasAdjoint = rep.usable();
    return rep;
}

void Laplace2D::gradient(const Vec& /*z*/, const State& ws, Vec& g) const {
    // Only the x = 1 boundary rows of R depend on z: R = u - f(y; z) there, so
    // grad_d = sum_k (k h)^d psi_{M+1,k}, with psi_{M+1,k} = dF/du_{M+1,k} - [1<=k<=M] psi_{M,k}.
    g.assign(designDim(), 0.0);
    const double* psiM = ws.psi.data() + (M_ - 1) * P_;
    for (int k = 0; k < P_; ++k) {
        const double pe = ws.dEdge[k] - ((k >= 1 && k <= M_) ? psiM[k] : 0.0);
        const double yk = k * h_;
        double pw = 1.0;
        for (double& gd : g) {
            gd += pw * pe;
            pw *= yk;
        }
    }
}

double Laplace2D::objective(const Vec& /*z*/, const State& ws) const {
    double f = 0.0;
    for (std::size_t i = 0; i < I_.size(); ++i) {
        const double e = ws.U[I_[i]] - uStar_[i];
        f += e * e;
    }
    return f;
}

void Laplace2D::resetWarmStart(State& ws, Equation eq) const {
    if (eq == Equation::State) {
        std::fill(ws.U.begin(), ws.U.end(), 0.0);
        ws.hasState = false;
    } else {
        std::fill(ws.psi.begin(), ws.psi.end(), 0.0);
    }
    ws.hasAdjoint = false;
}

Field Laplace2D::stateField(const State& ws) const {
    Field fld;
    fld.name = "u";
    fld.rows = P_;
    fld.cols = P_;
    for (int j = 0; j < P_; ++j) fld.x.push_back(j * h_);
    fld.values = ws.U;
    return fld;
}

Measurements Laplace2D::measurements() const {
    Measurements m;
    for (std::size_t i = 0; i < I_.size(); ++i) {
        m.index.push_back(I_[i]);
        const int row = I_[i] / P_, col = I_[i] % P_;  // grid indices of the linear index
        m.x.push_back(row * h_);
        m.y.push_back(col * h_);
        m.target.push_back(uStar_[i]);
    }
    return m;
}

std::vector<std::pair<std::string, std::string>> Laplace2D::describe() const {
    std::string al;
    for (std::size_t i = 0; i < alpha_.size(); ++i)
        std::format_to(std::back_inserter(al), "{}{:.10g}", i ? "," : "", alpha_[i]);
    const bool fixed = opt_.restart.kind == linalg::GmresRestart::Kind::Fixed;
    return {{"type", "laplace"},
            {"M", std::to_string(M_)},
            {"degree", std::to_string(opt_.degree)},
            {"z_ref", fmtVec(opt_.zRef)},
            {"nu", std::to_string(opt_.nu)},
            {"seed", std::to_string(opt_.seed)},
            {"measurements", std::to_string(I_.size())},
            {"state_solver", "af1"},
            {"n_alpha", std::to_string(alpha_.size())},
            {"alpha_range", opt_.alphaRange == AlphaRange::Thesis ? "thesis_mu1_muM" : "legacy_1_4h-2"},
            {"alphas", "[" + al + "]"},
            {"adjoint_solver", "gmres"},
            {"gmres_restart", fixed ? std::to_string(opt_.restart.m) : "legacy_adaptive"},
            {"precond_omega", std::to_string(omegaP_)},
            {"state_guess", toString(opt_.stateGuess)},
            {"adjoint_guess", toString(opt_.adjointGuess)}};
}

double Laplace2D::analyticalSolution(const Vec& z, double x, double y) {
    if (x >= 1.0 - 1e-14) return poly(z, y);
    if (x <= 0.0 || y <= 0.0 || y >= 1.0) return 0.0;
    // u(x,y) = sum_n b_n sinh(n pi x)/sinh(n pi) sin(n pi y),  b_n = 2 int_0^1 f(y) sin(n pi y) dy.
    // b_n in closed form through I_k = int y^k sin(a y), J_k = int y^k cos(a y), a = n pi:
    // I_0 = (1 - cos a)/a, J_0 = 0, I_k = -cos(a)/a + (k/a) J_{k-1}, J_k = -(k/a) I_{k-1}.
    const int deg = static_cast<int>(z.size()) - 1;
    std::vector<double> I(z.size()), J(z.size());
    double sum = 0.0;
    for (int n = 1; n <= 200000; ++n) {
        const double a = n * M_PI;
        const double ca = (n % 2 == 0) ? 1.0 : -1.0;
        I[0] = (1.0 - ca) / a;
        J[0] = 0.0;
        for (int k = 1; k <= deg; ++k) {
            I[k] = -ca / a + (k / a) * J[k - 1];
            J[k] = -(k / a) * I[k - 1];
        }
        double bn = 0.0;
        for (int k = 0; k <= deg; ++k) bn += z[k] * I[k];
        bn *= 2.0;
        const double decay = std::exp(a * (x - 1.0));  // sinh(a x)/sinh(a), stably
        const double ratio = decay * (1.0 - std::exp(-2.0 * a * x)) / (1.0 - std::exp(-2.0 * a));
        sum += bn * ratio * std::sin(a * y);
        if (decay < 1e-18 && n > 10) break;
    }
    return sum;
}

}  // namespace simopt::problems

#include "simopt/reduced_problem.hpp"
static_assert(simopt::ReducedProblem<simopt::problems::Laplace2D>);
