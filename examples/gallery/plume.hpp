// Finding pollution sources in a river: recover the emission rates of 6 candidate sources from
// concentration samples of a plume carried by a constant wind (advection-diffusion).
//
//     -eps Laplace(u) + w . grad(u) = sum_j z_j G_j(x, y)   in (0,1)^2,   u = 0 on the boundary,
//     G_j: Gaussian bumps at the candidate sites,   F(z) = sum_s ((u_s - d_s) / d_max)^2
//
// First-order upwind differences make A a non-symmetric M-matrix; the state is solved by GMRES
// preconditioned with one Gauss-Seidel sweep and the adjoint by the same method on A^T (the
// stencil with west/east and south/north swapped). A and b'(z) = [G_1 ... G_6] are constant, so
// the certified constants ||A^-1 G|| and ||A^-T P A^-1 G|| are computed once, by a banded LU.
#pragma once

#include "common.hpp"
#include "simopt/linalg/gmres.hpp"

namespace simopt::gallery {

class Plume {
public:
    struct Options {
        int N = 47;
        double eps = 0.02;
        double wx = 1.0, wy = 0.4;
        double width = 0.05;  ///< Gaussian width of the sources
        int sensors = 8;      ///< sensors x sensors lattice
        Vec zTrue = {0.0, 3.0, 0.0, 0.0, 1.5, 0.0};
        int restart = 20;
    };
    struct State {
        State(std::size_t n, std::size_t P2) : u(n, 0.0), psi(n, 0.0), f(n, 0.0), d(n, 0.0), du(P2, 0.0), dd(P2, 0.0) {}
        Vec u, psi, f, d;  ///< interior unknowns (N^2)
        Vec du, dd;        ///< padded work vectors for the misfit
        mutable linalg::GmresWorkspace ws;
    };

    explicit Plume(Options o) : opt_(std::move(o)), N_(opt_.N), P_(N_ + 2), h_(1.0 / (N_ + 1)) {
        require(N_ >= 8 && opt_.zTrue.size() == sites_.size(), "plume: need N >= 8 and 6 entries in z_true");
        const double d = opt_.eps / (h_ * h_);
        A_ = {4.0 * d + (opt_.wx + opt_.wy) / h_, -d - opt_.wx / h_, -d, -d - opt_.wy / h_, -d};
        lu_ = stencilLU(A_, N_);
        for (int i = 0; i < P_; ++i) x_.push_back(i * h_);
        for (const auto& [sx, sy] : sites_) {
            Vec g(static_cast<std::size_t>(N_) * N_);
            for (int ix = 1, k = 0; ix <= N_; ++ix)
                for (int iy = 1; iy <= N_; ++iy, ++k) {
                    const double r2 = std::pow(x_[ix] - sx, 2) + std::pow(x_[iy] - sy, 2);
                    g[k] = std::exp(-0.5 * r2 / (opt_.width * opt_.width)) / (opt_.width * opt_.width);
                }
            G_.push_back(std::move(g));
        }
        misfit_.sensors = latticeSensors(N_, opt_.sensors);
        State st = makeState();
        solveState(opt_.zTrue, {1e-12, 10'000'000}, st);
        misfit_.setData(padded(st.u, N_));
        constants_ = exactConstants();
    }

    std::string name() const { return "plume"; }
    std::size_t designDim() const { return G_.size(); }
    std::size_t stateDim() const { return static_cast<std::size_t>(N_) * N_; }
    State makeState() const { return State(stateDim(), static_cast<std::size_t>(P_) * P_); }
    bool constantHessian() const { return true; }  // u is linear in z: F is quadratic

    SolveReport solveState(const Vec& z, const SolveControl& ctl, State& s) const {
        std::fill(s.f.begin(), s.f.end(), 0.0);
        for (std::size_t j = 0; j < G_.size(); ++j)
            for (std::size_t k = 0; k < s.f.size(); ++k) s.f[k] += z[j] * G_[j][k];
        return solve(A_, s.f, s.u, s.ws, ctl);
    }
    SolveReport solveAdjoint(const Vec&, const SolveControl& ctl, State& s) const {
        s.du = padded(s.u, N_);
        misfit_.derivative(s.du, s.dd);
        s.d = interior(s.dd, N_);
        return solve(A_.transposed(), s.d, s.psi, s.ws, ctl);
    }
    double objective(const Vec&, const State& s) const { return misfit_.value(padded(s.u, N_)); }
    void gradient(const Vec&, const State& s, Vec& g) const {
        g.resize(G_.size());
        for (std::size_t j = 0; j < G_.size(); ++j) g[j] = dot(G_[j], s.psi);
    }
    /// State and adjoint by banded LU of A and A^T (exact reference gradients).
    bool solveExact(const Vec& z, State& s) const {
        std::fill(s.u.begin(), s.u.end(), 0.0);
        for (std::size_t j = 0; j < G_.size(); ++j)
            for (std::size_t k = 0; k < s.u.size(); ++k) s.u[k] += z[j] * G_[j][k];
        s.f = s.u;
        lu_.solve(s.u.data());
        s.du = padded(s.u, N_);
        misfit_.derivative(s.du, s.dd);
        s.psi = interior(s.dd, N_);
        s.d = s.psi;
        lu_.solveTransposed(s.psi.data());
        return true;
    }
    void resetWarmStart(State& s, Equation eq) const {
        Vec& v = eq == Equation::State ? s.u : s.psi;
        std::fill(v.begin(), v.end(), 0.0);
    }
    std::optional<ErrorConstants> errorConstants(const Vec&) const { return constants_; }

    Field stateField(const State& s) const { return {"u", P_, P_, x_, padded(s.u, N_)}; }
    bool setData(const Vec& d) { return misfit_.replace(d); }
    Measurements measurements() const {
        Measurements m;
        for (std::size_t k = 0; k < misfit_.sensors.size(); ++k) {
            const int i = misfit_.sensors[k];
            m.index.push_back(i);
            m.x.push_back(x_[i / P_]);
            m.y.push_back(x_[i % P_]);
            m.target.push_back(misfit_.data[k]);
        }
        return m;
    }
    Describe describe() const {
        std::string sites;
        for (const auto& [sx, sy] : sites_) sites += std::format("{}({:g},{:g})", sites.empty() ? "" : ";", sx, sy);
        return {{"type", "plume"},
                {"title", "finding pollution sources in a plume"},
                {"N", std::to_string(N_)},
                {"eps", std::format("{:g}", opt_.eps)},
                {"wind", std::format("({:g},{:g})", opt_.wx, opt_.wy)},
                {"sites", sites},
                {"sensors", std::to_string(misfit_.sensors.size())},
                {"z_true", fmtVec(opt_.zTrue)},
                {"z_label", "emission rate of each candidate source"}};
    }

private:
    /// GMRES on the stencil, preconditioned with one forward Gauss-Seidel sweep (D + L)^-1.
    SolveReport solve(const Stencil5& S, const Vec& b, Vec& x, linalg::GmresWorkspace& ws,
                      const SolveControl& ctl) const {
        const int N = N_;
        auto applyA = [N, S](const double* v, double* y) {
            for (int ix = 0, k = 0; ix < N; ++ix)
                for (int iy = 0; iy < N; ++iy, ++k) {
                    double r = S.c * v[k];
                    if (ix > 0) r += S.w * v[k - N];
                    if (ix + 1 < N) r += S.e * v[k + N];
                    if (iy > 0) r += S.s * v[k - 1];
                    if (iy + 1 < N) r += S.n * v[k + 1];
                    y[k] = r;
                }
        };
        auto applyP = [N, S](const double* v, double* z) {
            for (int ix = 0, k = 0; ix < N; ++ix)
                for (int iy = 0; iy < N; ++iy, ++k) {
                    double r = v[k];
                    if (ix > 0) r -= S.w * z[k - N];
                    if (iy > 0) r -= S.s * z[k - 1];
                    z[k] = r / S.c;
                }
        };
        linalg::GmresRestart rule;
        rule.m = opt_.restart;
        rule.maxRestarts = 1000;  // rounding level: stop instead of cycling
        const linalg::GmresCost cost{9.0 * N * N, 5.0 * N * N};
        return linalg::gmres(applyA, applyP, b.data(), x.data(), N * N, rule, ctl, ws, cost);
    }

    ErrorConstants exactConstants() const {
        const BandLU& lu = lu_;
        std::vector<Vec> W, V;
        for (const Vec& g : G_) {
            Vec w = g;
            lu.solve(w.data());
            Vec v = interior(misfit_.project(padded(w, N_)), N_);
            lu.solveTransposed(v.data());
            W.push_back(std::move(w));
            V.push_back(std::move(v));
        }
        ErrorConstants c;
        c.adjoint = spectralNormRows(W);
        c.state = spectralNormRows(V);
        c.dependsOnZ = false;
        return c;
    }

    inline static const std::vector<std::pair<double, double>> sites_ = {{0.15, 0.25}, {0.15, 0.55}, {0.30, 0.80},
                                                                         {0.40, 0.35}, {0.55, 0.60}, {0.65, 0.20}};
    Options opt_;
    int N_, P_;
    double h_;
    Stencil5 A_;
    BandLU lu_;
    Vec x_;
    std::vector<Vec> G_;
    Misfit misfit_;
    ErrorConstants constants_;
};

}  // namespace simopt::gallery
