// Thermal conductivity of a bar: recover a spatially varying conductivity k(x) from temperature
// samples, with a fixed temperature at one end and a known heat flux through the other.
//
//     -(k(x) u')' = f   in (0,1),   u(0) = 0,   k u'(1) = q,
//     k(x) = exp(sum_j z_j phi_j(x))   (phi_j: piecewise-linear hats on 5 nodes),
//     F(z) = sum_s ((u(x_s) - d_s) / d_max)^2
//
// Where the design sits in the equation. The heat balance fixes the flux q(x) = k u' whatever k
// is, so u(x) = int_0^x q(s) / k(s) ds is linear in the resistivity 1/k: with 1/k as the design, F
// would be a convex quadratic. But the method is unconstrained and its iterates leave 1/k > 0 on
// the way (the operator is then indefinite and the solves fail), so the design is log k: positive
// for every z, F still smooth and convex near z_true. The data integrate 1/k once, so the number
// of hats is kept small (7 hats: condition number 2.4e3; 5 hats: 8.7e2).
//
// z enters the operator, not the source: A(z) u = b, and the gradient
//     dF/dz_j = -sum_e k_e phi_j(x_e) (psi_b - psi_a)(u_b - u_a) / h^2
// is bilinear in (u, psi). The solver is conjugate gradients with a Jacobi preconditioner (A(z) is
// symmetric positive definite). Exact error constants at every z (certified gamma, see
// errorConstants).
#pragma once

#include "common.hpp"

namespace simopt::gallery {

class Conductivity {
public:
    struct Options {
        int N = 64;            ///< elements (unknowns u_1..u_N; u_N is the flux end)
        double source = 1.0;   ///< f
        double flux = 0.5;     ///< q
        int sensors = 20;
        Vec zTrue = {0.0, 0.6, 0.2, -0.4, 0.3};  ///< log k at the hat nodes
    };
    struct State {
        explicit State(int N)
            : u(N + 1, 0.0),
              psi(N + 1, 0.0),
              k(N + 1, 0.0),
              d(N + 1, 0.0),
              r(N + 1, 0.0),
              p(N + 1, 0.0),
              q(N + 1, 0.0),
              zz(N + 1, 0.0) {}
        Vec u, psi;          ///< nodes 0..N (entry 0: the Dirichlet value 0)
        Vec k;               ///< k_e on element e = 1..N (between nodes e-1 and e)
        Vec d, r, p, q, zz;  ///< CG work
        Vec lo, dg, up, t, cp;  ///< scratch of the direct solve
    };

    explicit Conductivity(Options o) : opt_(std::move(o)), N_(opt_.N), h_(1.0 / N_) {
        require(N_ >= 8 && opt_.zTrue.size() >= 2, "conductivity: need N >= 8 and at least 2 hat nodes");
        for (int i = 0; i <= N_; ++i) x_.push_back(i * h_);
        const int nh = static_cast<int>(opt_.zTrue.size());
        phi_.assign(N_ + 1, Vec(nh, 0.0));
        for (int e = 1; e <= N_; ++e) {  // hat functions at the element midpoints
            const double t = (e - 0.5) * h_ * (nh - 1);
            const int j = std::min(static_cast<int>(t), nh - 2);
            phi_[e][j] = 1.0 - (t - j);
            phi_[e][j + 1] = t - j;
        }
        b_.assign(N_ + 1, opt_.source);
        b_[0] = 0.0;
        b_[N_] = 0.5 * opt_.source + opt_.flux / h_;
        for (int s : evenSensors(N_, opt_.sensors)) misfit_.sensors.push_back(s + 1);
        State st = makeState();
        solveState(opt_.zTrue, {1e-12, 10'000'000}, st);
        misfit_.setData(st.u);
    }

    std::string name() const { return "conductivity"; }
    std::size_t designDim() const { return opt_.zTrue.size(); }
    std::size_t stateDim() const { return static_cast<std::size_t>(N_); }
    State makeState() const { return State(N_); }

    SolveReport solveState(const Vec& z, const SolveControl& ctl, State& s) const {
        if (!coefficients(z, s.k)) return diverged();
        return cg(s.k, b_, s.u, s, ctl);
    }
    SolveReport solveAdjoint(const Vec& z, const SolveControl& ctl, State& s) const {
        if (!coefficients(z, s.k)) return diverged();
        misfit_.derivative(s.u, s.d);
        return cg(s.k, s.d, s.psi, s, ctl);  // A(z) is symmetric
    }
    double objective(const Vec&, const State& s) const { return misfit_.value(s.u); }
    void gradient(const Vec& z, const State& s, Vec& g) const {
        g.assign(designDim(), 0.0);
        for (int e = 1; e <= N_; ++e) {
            const double ke = std::exp(dotPhi(z, e));
            const double c = ke * (s.psi[e] - s.psi[e - 1]) * (s.u[e] - s.u[e - 1]) / (h_ * h_);
            for (std::size_t j = 0; j < g.size(); ++j) g[j] -= c * phi_[e][j];
        }
    }
    void resetWarmStart(State& s, Equation eq) const {
        Vec& v = eq == Equation::State ? s.u : s.psi;
        std::fill(v.begin(), v.end(), 0.0);
    }

    /// Constants of the gradient-error bound at z (certified gamma, thesis H.12). The linear part is
    /// exact (exact u(z), psi(z) and the rows g_j, h_j of common.hpp by tridiagonal solves). The
    /// second-order term: A = sum_e k_e a_e a_e' / h^2 (a_e = e_e - e_{e-1}), so dA/dz_j = K_j =
    /// sum_e k_e phi_j(x_e) a_e a_e' / h^2 >= 0 and sum_j K_j = A (partition of unity); with
    /// du = A^-1 R, dpsi = A^-1 (P du + r):
    ///     sum_j |dpsi' K_j du| <= ||dpsi||_A ||du||_A <= alpha ||R|| (||P|| alpha ||R|| + ||r||),
    /// and A >= min k A_1, A_1 the same matrix with k = 1, whose smallest eigenvalue (Dirichlet at
    /// x = 0, Neumann at x = 1) is 4 sin^2(pi / (2 (2N + 1))) / h^2: alpha <= 1 / (min k lambda_min(A_1)).
    std::optional<ErrorConstants> errorConstants(const Vec& z) const {
        const int N = N_;
        const double ih2 = 1.0 / (h_ * h_);
        State s = makeState();
        if (!solveExact(z, s)) return std::nullopt;
        auto solve = [&](Vec& v) { exactSolve(s, v); };
        const std::size_t n = designDim();
        std::vector<Vec> G(n, Vec(N + 1, 0.0)), H(n, Vec(N + 1, 0.0));
        Vec kj(N + 1, 0.0);
        for (std::size_t j = 0; j < n; ++j) {
            for (int e = 1; e <= N; ++e) kj[e] = s.k[e] * phi_[e][j];
            apply(kj, s.u, G[j]);    // K_j u(z)
            apply(kj, s.psi, H[j]);  // K_j psi(z)
            for (int i = 1; i <= N; ++i) {
                G[j][i] = -G[j][i];  // q_j = -K_j u(z)
                H[j][i] = -H[j][i];  // p_j = -K_j psi(z)
            }
            solve(G[j]);
            const Vec pg = misfit_.project(G[j]);
            for (int i = 1; i <= N; ++i) H[j][i] += pg[i];
            solve(H[j]);
        }
        ErrorConstants c = linearErrorConstants(H, G);
        const double kmin = *std::min_element(s.k.begin() + 1, s.k.end());
        const double sn = std::sin(std::numbers::pi / (2.0 * (2 * N + 1)));
        const double alpha = (1.0 + 1e-10) / (kmin * 4.0 * sn * sn * ih2);
        c.quadratic = alpha;
        c.stateGain = 2.0 / (misfit_.scale * misfit_.scale) * alpha;
        Vec g;
        gradient(z, s, g);
        c.gradNorm = std::sqrt(dot(g, g));
        return c;
    }

    /// State and adjoint by Thomas (A(z) is a symmetric positive definite tridiagonal matrix): exact
    /// reference gradients.
    bool solveExact(const Vec& z, State& s) const {
        if (!coefficients(z, s.k)) return false;
        s.u = b_;
        exactSolve(s, s.u);
        misfit_.derivative(s.u, s.psi);
        exactSolve(s, s.psi);
        return true;
    }

    Field stateField(const State& s) const { return {"u", N_ + 1, 1, x_, s.u}; }
    bool setData(const Vec& d) { return misfit_.replace(d); }
    void predictions(const State& s, Vec& out) const { misfit_.predict(s.u, out); }
    Measurements measurements() const {
        Measurements m;
        for (std::size_t k = 0; k < misfit_.sensors.size(); ++k) {
            m.index.push_back(misfit_.sensors[k]);
            m.x.push_back(x_[misfit_.sensors[k]]);
            m.target.push_back(misfit_.data[k]);
        }
        return m;
    }
    Describe describe() const {
        return {{"type", "conductivity"},
                {"title", "thermal conductivity of a bar"},
                {"N", std::to_string(N_)},
                {"hat_nodes", std::to_string(opt_.zTrue.size())},
                {"sensors", std::to_string(misfit_.sensors.size())},
                {"z_true", fmtVec(opt_.zTrue)},
                {"z_label", "log k at the hat nodes"}};
    }

private:
    double dotPhi(const Vec& z, int e) const {
        double a = 0.0;
        for (std::size_t j = 0; j < z.size(); ++j) a += z[j] * phi_[e][j];
        return a;
    }
    /// k_e = exp(sum_j z_j phi_j(x_e)); false if it overflows
    bool coefficients(const Vec& z, Vec& k) const {
        for (int e = 1; e <= N_; ++e) {
            k[e] = std::exp(dotPhi(z, e));
            if (!std::isfinite(k[e]) || k[e] == 0.0) return false;
        }
        return true;
    }
    static SolveReport diverged() {
        SolveReport rep;
        rep.status = SolveStatus::Diverged;
        rep.residual = std::numeric_limits<double>::infinity();
        return rep;
    }
    /// v <- A(k)^-1 v on the nodes 1..N (Thomas), k = s.k; v[0] = 0; scratch in s
    void exactSolve(State& s, Vec& v) const {
        const int N = N_;
        const double ih2 = 1.0 / (h_ * h_);
        const Vec& k = s.k;
        s.lo.resize(N);
        s.dg.resize(N);
        s.up.resize(N);
        for (int i = 1; i <= N; ++i) {
            s.lo[i - 1] = -k[i] * ih2;
            s.up[i - 1] = i < N ? -k[i + 1] * ih2 : 0.0;
            s.dg[i - 1] = (k[i] + (i < N ? k[i + 1] : 0.0)) * ih2;
        }
        s.t.assign(v.begin() + 1, v.end());
        thomas(s.lo, s.dg, s.up, s.t, s.cp);
        std::copy(s.t.begin(), s.t.end(), v.begin() + 1);
        v[0] = 0.0;
    }
    /// y = A x on nodes 1..N (x[0] = 0)
    void apply(const Vec& k, const Vec& x, Vec& y) const {
        const double ih2 = 1.0 / (h_ * h_);
        for (int i = 1; i < N_; ++i) y[i] = (k[i] * (x[i] - x[i - 1]) - k[i + 1] * (x[i + 1] - x[i])) * ih2;
        y[N_] = k[N_] * (x[N_] - x[N_ - 1]) * ih2;
    }
    double norm(const Vec& v) const {
        double s = 0.0;
        for (int i = 1; i <= N_; ++i) s += v[i] * v[i];
        return std::sqrt(s);
    }
    /// Jacobi-preconditioned CG; stops on the true residual ||b - A x||_2 < tol. The recursive
    /// residual is replaced by the true one every 50 iterations and whenever it claims convergence
    /// (residual replacement: the search direction is kept, CG is not restarted).
    SolveReport cg(const Vec& k, const Vec& b, Vec& x, State& s, const SolveControl& ctl) const {
        auto diag = [&](int i) { return (k[i] + (i < N_ ? k[i + 1] : 0.0)) / (h_ * h_); };
        Vec& r = s.r;
        Vec& p = s.p;
        Vec& q = s.q;
        Vec& zz = s.zz;
        auto trueResidual = [&] {
            x[0] = 0.0;
            apply(k, x, q);
            for (int i = 1; i <= N_; ++i) r[i] = b[i] - q[i];
            return norm(r);
        };
        SolveReport rep;
        double rn = trueResidual();
        rep.initialResidual = rn;
        double rho = 0.0, best = rn;
        bool exact = true;  // rn is the true residual
        long sinceProgress = 0;
        const long window = 20L * N_ + 100;  // no halving of the true residual in this many: rounding level
        while (rep.iters < ctl.maxIters) {
            if (rn < ctl.tol) {
                if (exact) break;
                rn = trueResidual();
                exact = true;
                continue;
            }
            for (int i = 1; i <= N_; ++i) zz[i] = r[i] / diag(i);
            double rhoNew = 0.0;
            for (int i = 1; i <= N_; ++i) rhoNew += r[i] * zz[i];
            const double beta = rep.iters == 0 ? 0.0 : rhoNew / rho;
            for (int i = 1; i <= N_; ++i) p[i] = zz[i] + beta * p[i];
            rho = rhoNew;
            p[0] = 0.0;
            apply(k, p, q);
            double pq = 0.0;
            for (int i = 1; i <= N_; ++i) pq += p[i] * q[i];
            const double alpha = rho / pq;
            for (int i = 1; i <= N_; ++i) {
                x[i] += alpha * p[i];
                r[i] -= alpha * q[i];
            }
            ++rep.iters;
            exact = rep.iters % 50 == 0;
            rn = exact ? trueResidual() : norm(r);
            if (!std::isfinite(rn)) {
                rep.status = SolveStatus::Diverged;
                break;
            }
            if (rn < 0.5 * best) {
                best = rn;
                sinceProgress = 0;
            } else if (++sinceProgress > window) {
                if (!exact) rn = trueResidual();
                if (rn >= ctl.tol) rep.status = SolveStatus::Stagnated;
                break;
            }
        }
        rep.residual = rn;
        if (rep.status == SolveStatus::Converged && rn >= ctl.tol) rep.status = SolveStatus::MaxIterations;
        rep.work = 15.0 * N_ * static_cast<double>(rep.iters + 2);
        return rep;
    }

    Options opt_;
    int N_;
    double h_;
    Vec x_, b_;
    std::vector<Vec> phi_;  ///< phi_[e][j]: hat j at the midpoint of element e
    Misfit misfit_;
};

}  // namespace simopt::gallery
