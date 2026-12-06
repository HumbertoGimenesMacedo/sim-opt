// Absorption coefficient of a reactive medium: recover a spatially varying reaction rate c(x) from
// concentration samples of a steady reaction-diffusion equation with a uniform source.
//
//     -eps u'' + c(x) u = f   in (0,1),   u(0) = u(1) = 0,
//     c(x) = exp(sum_j z_j phi_j(x))   (phi_j: piecewise-linear hats on 7 nodes),
//     F(z) = sum_s ((u(x_s) - d_s) / d_max)^2
//
// The state equation A(z) u = f is linear in u; z enters the operator, so the gradient
//     dF/dz_j = -sum_i psi_i c_i phi_j(x_i) u_i
// is bilinear in (u, psi). SOR with the relaxation of the Jacobi spectral radius at the current
// c (recomputed at each z). No error constants: gamma is calibrated from probe gradients.
#pragma once

#include "common.hpp"

namespace simopt::gallery {

class Reaction {
public:
    struct Options {
        int M = 127;          ///< interior nodes
        double eps = 0.01;    ///< diffusion
        double source = 1.0;  ///< f
        int sensors = 20;
        Vec zTrue = {0.5, 1.0, 0.2, -0.3, 0.6, 1.2, 0.4};
    };
    struct State {
        explicit State(int P) : u(P, 0.0), psi(P, 0.0), c(P, 0.0), d(P, 0.0) {}
        Vec u, psi;  ///< M + 2 entries with the (zero) Dirichlet values
        Vec c, d;    ///< c(x_i), misfit derivative
    };

    explicit Reaction(Options o) : opt_(std::move(o)), M_(opt_.M), h_(1.0 / (M_ + 1)) {
        require(M_ >= 8 && opt_.zTrue.size() >= 2 && opt_.eps > 0, "reaction: need M >= 8, eps > 0, 2+ hat nodes");
        for (int i = 0; i < M_ + 2; ++i) x_.push_back(i * h_);
        const int nh = static_cast<int>(opt_.zTrue.size());
        phi_.assign(M_ + 2, Vec(nh, 0.0));
        for (int i = 0; i < M_ + 2; ++i) {
            const double t = x_[i] * (nh - 1);
            const int j = std::min(static_cast<int>(t), nh - 2);
            phi_[i][j] = 1.0 - (t - j);
            phi_[i][j + 1] = t - j;
        }
        f_.assign(M_ + 2, opt_.source);
        for (int s : evenSensors(M_, opt_.sensors)) misfit_.sensors.push_back(s + 1);
        State st = makeState();
        solveState(opt_.zTrue, {1e-12, 10'000'000}, st);
        misfit_.setData(st.u);
    }

    std::string name() const { return "reaction"; }
    std::size_t designDim() const { return opt_.zTrue.size(); }
    std::size_t stateDim() const { return static_cast<std::size_t>(M_); }
    State makeState() const { return State(M_ + 2); }

    SolveReport solveState(const Vec& z, const SolveControl& ctl, State& s) const {
        rates(z, s.c);
        return sor(s.c, f_, s.u, ctl);
    }
    SolveReport solveAdjoint(const Vec& z, const SolveControl& ctl, State& s) const {
        rates(z, s.c);
        misfit_.derivative(s.u, s.d);
        return sor(s.c, s.d, s.psi, ctl);  // A(z) is symmetric
    }
    double objective(const Vec&, const State& s) const { return misfit_.value(s.u); }
    void gradient(const Vec& z, const State& s, Vec& g) const {
        g.assign(designDim(), 0.0);
        for (int i = 1; i <= M_; ++i) {
            const double ci = std::exp(dotPhi(z, i));
            const double w = s.psi[i] * ci * s.u[i];
            for (std::size_t j = 0; j < g.size(); ++j) g[j] -= w * phi_[i][j];
        }
    }
    void resetWarmStart(State& s, Equation eq) const {
        Vec& v = eq == Equation::State ? s.u : s.psi;
        std::fill(v.begin(), v.end(), 0.0);
    }

    Field stateField(const State& s) const { return {"u", M_ + 2, 1, x_, s.u}; }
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
        return {{"type", "reaction"},
                {"title", "absorption coefficient of a reactive medium"},
                {"M", std::to_string(M_)},
                {"eps", std::format("{:g}", opt_.eps)},
                {"hat_nodes", std::to_string(opt_.zTrue.size())},
                {"sensors", std::to_string(misfit_.sensors.size())},
                {"z_true", fmtVec(opt_.zTrue)},
                {"z_label", "log reaction rate at the hat nodes"}};
    }

private:
    double dotPhi(const Vec& z, int i) const {
        double a = 0.0;
        for (std::size_t j = 0; j < z.size(); ++j) a += z[j] * phi_[i][j];
        return a;
    }
    void rates(const Vec& z, Vec& c) const {
        for (int i = 1; i <= M_; ++i) c[i] = std::exp(dotPhi(z, i));
    }
    double residual(const Vec& c, const Vec& f, const Vec& u) const {
        const double d = opt_.eps / (h_ * h_);
        double r2 = 0.0;
        for (int i = 1; i <= M_; ++i) {
            const double r = (2.0 * d + c[i]) * u[i] - d * (u[i - 1] + u[i + 1]) - f[i];
            r2 += r * r;
        }
        return std::sqrt(r2);
    }
    /// SOR with omega = 2 / (1 + sqrt(1 - rho^2)), rho = the Jacobi spectral radius bound
    /// 2d cos(pi h) / (2d + min c); stops on ||A u - f||_2 < tol.
    SolveReport sor(const Vec& c, const Vec& f, Vec& u, const SolveControl& ctl) const {
        const double d = opt_.eps / (h_ * h_);
        const double cmin = *std::min_element(c.begin() + 1, c.begin() + M_ + 1);
        const double rho = 2.0 * d * std::cos(std::numbers::pi * h_) / (2.0 * d + cmin);
        const double omega = 2.0 / (1.0 + std::sqrt(1.0 - rho * rho));
        SolveReport rep;
        double rn = residual(c, f, u);
        rep.initialResidual = rn;
        StallGuard guard;
        while (rn >= ctl.tol && rep.iters < ctl.maxIters) {
            for (int i = 1; i <= M_; ++i) {
                const double diag = 2.0 * d + c[i];
                const double r = diag * u[i] - d * (u[i - 1] + u[i + 1]) - f[i];
                u[i] -= omega * r / diag;
            }
            rn = residual(c, f, u);
            ++rep.iters;
            if (!std::isfinite(rn)) {
                rep.status = SolveStatus::Diverged;
                break;
            }
            if (guard.stalled(rn)) {
                rep.status = SolveStatus::Stagnated;
                break;
            }
        }
        if (rep.status == SolveStatus::Converged && rn >= ctl.tol) rep.status = SolveStatus::MaxIterations;
        rep.residual = rn;
        rep.work = 14.0 * M_ * static_cast<double>(rep.iters + 1);
        return rep;
    }

    Options opt_;
    int M_;
    double h_;
    Vec x_, f_;
    std::vector<Vec> phi_;  ///< phi_[i][j]: hat j at node i
    Misfit misfit_;
};

}  // namespace simopt::gallery
