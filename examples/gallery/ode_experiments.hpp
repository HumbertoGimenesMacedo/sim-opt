// The second-order ODE of the thesis, made identifiable: recover the operator and the source of
//
//     u'' + a u' + b u = c0 P0(x) + c1 P1(x) + c2 P2(x)   in (0,1),
//     u(0) = alpha_e, u(1) = beta_e                       (experiment e = 1..E, known),
//     F(z) = sum_e sum_s ((u_e(x_s) - d_{e,s}) / d_max)^2,     z = (a, b, c0, c1, c2),
//
// with the shifted Legendre polynomials P0 = 1, P1 = 2x - 1, P2 = 6x^2 - 6x + 1 on [0,1].
//
// The thesis form  z0 u'' + z1 u' + z2 u = z3 + z4 x + z5 x^2  with one experiment is not
// identifiable: multiplying the equation by a constant leaves u unchanged (one zero eigenvalue of
// the Hessian of F without regularization), and for a smooth u the functions u'', u', u, 1, x, x^2
// are nearly collinear (condition number about 1e11 even with the regularization). Three changes
// make the minimizer unique and the Hessian well conditioned:
//   1. the leading coefficient is fixed to 1 (it only sets the scale of the equation);
//   2. the source is written in an orthogonal basis on [0,1] instead of the monomials 1, x, x^2;
//   3. three experiments with different boundary data: the boundary data excite the homogeneous
//      solutions exp(r x), r^2 + a r + b = 0, which carry a and b and are not polynomials.
// The true values are those of the thesis: a = -3, b = -4 and 1 + x + 5x^2 = 19/6 P0 + 3 P1 + 5/6 P2.
//
// The state equation is linear in u; (a, b) enter the operator, c the right-hand side. Central
// differences, the library's SOR for the tridiagonal Toeplitz systems (thesis, Alg. 1) for each
// experiment, the transposed system for the adjoints. Exact error constants with perturbation
// bounds around an anchor (certified gamma, see errorConstants).
#pragma once

#include "common.hpp"
#include "simopt/linalg/sor.hpp"

namespace simopt::gallery {

class OdeExperiments {
public:
    struct Options {
        int M = 127;      ///< interior nodes
        int sensors = 20; ///< per experiment
        std::vector<std::pair<double, double>> boundary = {{0.0, 0.0}, {1.0, 0.0}, {0.0, 1.0}};
        Vec zTrue = {-3.0, -4.0, 19.0 / 6.0, 3.0, 5.0 / 6.0};
    };
    struct State {
        State(int P, int E) : u(E, Vec(P, 0.0)), psi(E, Vec(P, 0.0)), d(P, 0.0), f(P, 0.0), c(P, 0.0) {}
        std::vector<Vec> u, psi;  ///< per experiment, M + 2 entries with the Dirichlet values
        Vec d, f, c;              ///< misfit derivative, source, SOR scratch
        PivotedTridiagonal luA, luAt;  ///< factors of A(z), A(z)^T of the last solveExact
    };

    explicit OdeExperiments(Options o) : opt_(std::move(o)), M_(opt_.M), E_(static_cast<int>(opt_.boundary.size())) {
        require(M_ >= 8 && E_ >= 1 && opt_.zTrue.size() == 5 && opt_.sensors >= 2,
                "ode_experiments: need M >= 8, 1+ experiments, 2+ sensors and z = (a, b, c0, c1, c2)");
        h_ = 1.0 / (M_ + 1);
        for (int i = 0; i < M_ + 2; ++i) x_.push_back(i * h_);
        for (int s : evenSensors(M_, opt_.sensors)) sensors_.push_back(s + 1);
        State st = makeState();
        solveState(opt_.zTrue, {1e-13, 10'000'000}, st);
        data_.assign(E_, Vec());
        double m = 0.0;
        for (int e = 0; e < E_; ++e)
            for (int s : sensors_) {
                data_[e].push_back(st.u[e][s]);
                m = std::max(m, std::abs(st.u[e][s]));
            }
        scale_ = m > 0 ? m : 1.0;
    }

    std::string name() const { return "ode_experiments"; }
    std::size_t designDim() const { return 5; }
    std::size_t stateDim() const { return static_cast<std::size_t>(M_ * E_); }
    State makeState() const {
        State s(M_ + 2, E_);
        for (int e = 0; e < E_; ++e) {
            s.u[e].front() = opt_.boundary[e].first;
            s.u[e].back() = opt_.boundary[e].second;
        }
        return s;
    }

    SolveReport solveState(const Vec& z, const SolveControl& ctl, State& s) const {
        const Coeffs k = coeffs(z);
        for (int i = 1; i <= M_; ++i) s.f[i] = source(z, x_[i]);
        return forEach(ctl, [&](int e, const SolveControl& c) {
            return linalg::sorTridiagonal(k.sub, k.diag, k.sup, k.omega, s.f.data(), s.u[e].data(), s.c.data(), M_, c);
        });
    }
    SolveReport solveAdjoint(const Vec& z, const SolveControl& ctl, State& s) const {
        const Coeffs k = coeffs(z);
        return forEach(ctl, [&](int e, const SolveControl& c) {
            derivative(e, s.u[e], s.d);
            // A^T: sub- and super-diagonal swapped (same spectrum, same omega)
            return linalg::sorTridiagonal(k.sup, k.diag, k.sub, k.omega, s.d.data(), s.psi[e].data(), s.c.data(), M_,
                                          c);
        });
    }
    double objective(const Vec&, const State& s) const {
        double f = 0.0;
        for (int e = 0; e < E_; ++e)
            for (std::size_t k = 0; k < sensors_.size(); ++k)
                f += std::pow((s.u[e][sensors_[k]] - data_[e][k]) / scale_, 2);
        return f;
    }
    /// R_e = A(a, b) u_e - f(c): dF/dz = -sum_e psi_e' dR_e/dz
    void gradient(const Vec&, const State& s, Vec& g) const {
        g.assign(5, 0.0);
        for (int e = 0; e < E_; ++e) {
            const Vec& u = s.u[e];
            const Vec& p = s.psi[e];
            for (int i = 1; i <= M_; ++i) {
                g[0] -= p[i] * (u[i + 1] - u[i - 1]) / (2.0 * h_);
                g[1] -= p[i] * u[i];
                const double t = 2.0 * x_[i] - 1.0;
                g[2] += p[i];
                g[3] += p[i] * t;
                g[4] += p[i] * 0.5 * (3.0 * t * t - 1.0);
            }
        }
    }
    void resetWarmStart(State& s, Equation eq) const {
        for (int e = 0; e < E_; ++e) {
            Vec& v = eq == Equation::State ? s.u[e] : s.psi[e];
            std::fill(v.begin() + 1, v.end() - 1, 0.0);
        }
    }

    /// Constants of the gradient-error bound at z (certified gamma, thesis H.12). The rows g_j, h_j of
    /// common.hpp are stacked over the experiments (the residual is the stacked one), with
    ///     q_a = -D1 u_e(z), q_b = -u_e(z), q_ck = P_k;   p_a = D1 psi_e(z), p_b = -psi_e(z), p_ck = 0
    /// (dA/da = D1, the central difference, D1' = -D1; dA/db = I). The linear part is exact at every z.
    /// The second-order term (D1 du_e, du_e) . dpsi_e summed over e is at most
    ///     sqrt(beta1^2 + alpha^2) alpha ||R|| (||P|| alpha ||R|| + ||r||),
    /// alpha = ||A^-1||, beta1 = ||D1 A^-1||, bounded at the anchor from the full inverse (M solves)
    /// and, at another z, by kappa = 1 / (1 - alpha delta): dA = da D1 + db I, ||dA|| <= delta =
    /// |da| / h + |db| (||D1|| <= 1/h), A(z)^-1 = A_c^-1 (I + dA A_c^-1)^-1.
    std::optional<ErrorConstants> errorConstants(const Vec& z) const {
        const int M = M_;
        const Coeffs k = coeffs(z);
        const PivotedTridiagonal TA(M, k.sub, k.diag, k.sup);
        Vec Ainv(static_cast<std::size_t>(M) * M, 0.0), D1Ainv(Ainv.size(), 0.0);  // column-major
        for (int j = 0; j < M; ++j) {
            double* col = Ainv.data() + static_cast<std::size_t>(j) * M;
            col[j] = 1.0;
            TA.solve(col);
            double* dcol = D1Ainv.data() + static_cast<std::size_t>(j) * M;
            for (int i = 0; i < M; ++i)
                dcol[i] = ((i + 1 < M ? col[i + 1] : 0.0) - (i > 0 ? col[i - 1] : 0.0)) / (2.0 * h_);
        }
        const double alpha = normBound(Ainv, M), beta1 = normBound(D1Ainv, M);
        std::optional<ErrorConstants> c = linearConstants(z);
        if (!c) return std::nullopt;
        const double nP = 2.0 / (scale_ * scale_);
        c->quadratic = std::sqrt(beta1 * beta1 + alpha * alpha) * alpha;
        c->stateGain = nP * alpha;
        c->near = [this, zc = z, alpha, beta1, nP](const Vec& zn) -> std::optional<ErrorConstants> {
            const double delta = std::abs(zn[0] - zc[0]) / h_ + std::abs(zn[1] - zc[1]);
            if (!(alpha * delta < 0.5)) return std::nullopt;
            const double kap = 1.0 / (1.0 - alpha * delta), a = kap * alpha, b1 = kap * beta1;
            std::optional<ErrorConstants> e = linearConstants(zn);
            if (!e) return std::nullopt;
            e->quadratic = std::sqrt(b1 * b1 + a * a) * a;
            e->stateGain = nP * a;
            return e;
        };
        return c;
    }

    /// States and adjoints of every experiment by LU with partial pivoting of A(z) and A(z)^T
    /// (exact reference gradients). Throws if A(z) is singular.
    bool solveExact(const Vec& z, State& s) const {
        const int M = M_;
        const Coeffs k = coeffs(z);
        s.luA.factor(M, k.sub, k.diag, k.sup);
        s.luAt.factor(M, k.sup, k.diag, k.sub);
        const PivotedTridiagonal& TA = s.luA;
        const PivotedTridiagonal& TAt = s.luAt;
        for (int e = 0; e < E_; ++e) {
            Vec& u = s.u[e];
            for (int i = 1; i <= M; ++i) u[i] = source(z, x_[i]);
            u[1] -= k.sub * u[0];
            u[M] -= k.sup * u[M + 1];
            TA.solve(u.data() + 1);
            derivative(e, u, s.psi[e]);
            TAt.solve(s.psi[e].data() + 1);
        }
        return true;
    }

    /// One column per experiment (field_layout "curves").
    Field stateField(const State& s) const {
        Vec v;
        for (const Vec& u : s.u) v.insert(v.end(), u.begin(), u.end());
        return {"u", M_ + 2, E_, x_, v};
    }
    /// d in the order of measurements(): experiment by experiment
    bool setData(const Vec& d) {
        if (d.size() != static_cast<std::size_t>(E_) * sensors_.size()) return false;
        for (int e = 0; e < E_; ++e)
            for (std::size_t k = 0; k < sensors_.size(); ++k) data_[e][k] = d[e * sensors_.size() + k];
        return true;
    }
    void predictions(const State& s, Vec& out) const {
        out.resize(static_cast<std::size_t>(E_) * sensors_.size());
        for (int e = 0; e < E_; ++e)
            for (std::size_t k = 0; k < sensors_.size(); ++k) out[e * sensors_.size() + k] = s.u[e][sensors_[k]];
    }
    Measurements measurements() const {
        Measurements m;
        for (int e = 0; e < E_; ++e)
            for (std::size_t k = 0; k < sensors_.size(); ++k) {
                m.index.push_back(e * (M_ + 2) + sensors_[k]);
                m.x.push_back(x_[sensors_[k]]);
                m.target.push_back(data_[e][k]);
            }
        return m;
    }
    Describe describe() const {
        std::string bc;
        for (const auto& [l, r] : opt_.boundary) bc += std::format("{}[{:g},{:g}]", bc.empty() ? "" : ",", l, r);
        return {{"type", "ode_experiments"},
                {"title", "the ODE of the thesis, identifiable: three experiments"},
                {"M", std::to_string(M_)},
                {"experiments", std::to_string(E_)},
                {"boundary", "[" + bc + "]"},
                {"sensors", std::to_string(sensors_.size())},
                {"field_layout", "curves"},
                {"z_true", fmtVec(opt_.zTrue)},
                {"z_names", "[\"a\",\"b\",\"c_0\",\"c_1\",\"c_2\"]"},
                {"z_label", "operator (a, b) and Legendre source coefficients"}};
    }

private:
    struct Coeffs {
        double sub, diag, sup, omega;
    };
    Coeffs coeffs(const Vec& z) const {
        const double d2 = 1.0 / (h_ * h_), d1 = z[0] / (2.0 * h_);
        Coeffs k{d2 - d1, z[1] - 2.0 * d2, d2 + d1, 1.0};
        // thesis eq. (2.48): rho^2 = 4 sub sup cos^2(pi h) / diag^2; plain Gauss-Seidel outside rho < 1
        const double cp = std::cos(std::numbers::pi * h_);
        const double rho2 = 4.0 * k.sub * k.sup * cp * cp / (k.diag * k.diag);
        if (rho2 < 1.0) k.omega = 2.0 / (1.0 + std::sqrt(1.0 - rho2));
        return k;
    }
    static double source(const Vec& z, double x) {
        const double t = 2.0 * x - 1.0;
        return z[2] + z[3] * t + z[4] * 0.5 * (3.0 * t * t - 1.0);
    }
    void derivative(int e, const Vec& u, Vec& out) const {
        std::fill(out.begin(), out.end(), 0.0);
        for (std::size_t k = 0; k < sensors_.size(); ++k)
            out[sensors_[k]] = 2.0 * (u[sensors_[k]] - data_[e][k]) / (scale_ * scale_);
    }
    /// D_R, D_psi and ||grad F|| at z from the exact u_e(z), psi_e(z) (pivoted tridiagonal LU).
    std::optional<ErrorConstants> linearConstants(const Vec& z) const {
        const int M = M_;
        const Coeffs k = coeffs(z);
        State s = makeState();
        solveExact(z, s);
        const PivotedTridiagonal& TA = s.luA;
        const PivotedTridiagonal& TAt = s.luAt;
        const double nP = 2.0 / (scale_ * scale_);
        auto sensorsTimes = [&](const double* g, double* out) {  // out += P g on one block
            for (int sn : sensors_) out[sn - 1] += nP * g[sn - 1];
        };
        const std::size_t L = static_cast<std::size_t>(M) * E_;
        std::vector<Vec> G(5, Vec(L, 0.0)), H(5, Vec(L, 0.0));
        for (int e = 0; e < E_; ++e) {
            const Vec& u = s.u[e];
            const Vec& p = s.psi[e];  // zero Dirichlet values
            const std::size_t o = static_cast<std::size_t>(e) * M;
            for (int i = 1; i <= M; ++i) {
                G[0][o + i - 1] = -(u[i + 1] - u[i - 1]) / (2.0 * h_);
                G[1][o + i - 1] = -u[i];
                H[0][o + i - 1] = (p[i + 1] - p[i - 1]) / (2.0 * h_);
                H[1][o + i - 1] = -p[i];
            }
            for (int r = 0; r < 2; ++r) {
                TA.solve(G[r].data() + o);
                sensorsTimes(G[r].data() + o, H[r].data() + o);
                TAt.solve(H[r].data() + o);
            }
        }
        for (int kk = 0; kk < 3; ++kk) {  // the source rows are the same in every experiment
            Vec g(M), hh(M, 0.0);
            for (int i = 1; i <= M; ++i) {
                const double t = 2.0 * x_[i] - 1.0;
                g[i - 1] = kk == 0 ? 1.0 : (kk == 1 ? t : 0.5 * (3.0 * t * t - 1.0));
            }
            TA.solve(g.data());
            sensorsTimes(g.data(), hh.data());
            TAt.solve(hh.data());
            for (int e = 0; e < E_; ++e) {
                std::copy(g.begin(), g.end(), G[2 + kk].begin() + static_cast<std::ptrdiff_t>(e) * M);
                std::copy(hh.begin(), hh.end(), H[2 + kk].begin() + static_cast<std::ptrdiff_t>(e) * M);
            }
        }
        ErrorConstants c = linearErrorConstants(H, G);
        Vec g;
        gradient(z, s, g);
        c.gradNorm = std::sqrt(dot(g, g));
        if (!std::isfinite(c.state) || !std::isfinite(c.adjoint)) return std::nullopt;
        return c;
    }
    /// Runs one solve per experiment with tolerance tol / sqrt(E), so that the residual of the whole
    /// state, sqrt(sum_e ||R_e||^2), is below tol; reports the sums.
    template <class Solve>
    SolveReport forEach(const SolveControl& ctl, Solve&& solve) const {
        SolveControl c = ctl;
        c.tol = ctl.tol / std::sqrt(static_cast<double>(E_));
        SolveReport all;
        double r2 = 0.0, r02 = 0.0;
        for (int e = 0; e < E_; ++e) {
            const SolveReport r = solve(e, c);
            all.iters += r.iters;
            all.work += r.work;
            r2 += r.residual * r.residual;
            r02 += r.initialResidual * r.initialResidual;
            if (r.status != SolveStatus::Converged && all.status == SolveStatus::Converged) all.status = r.status;
        }
        all.residual = std::sqrt(r2);
        all.initialResidual = std::sqrt(r02);
        return all;
    }

    Options opt_;
    int M_, E_;
    double h_ = 0.0, scale_ = 1.0;
    Vec x_;
    std::vector<int> sensors_;
    std::vector<Vec> data_;  ///< data_[e][k]: u_e at sensor k
};

}  // namespace simopt::gallery
