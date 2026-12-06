// Locating a heat source in a plate: recover the power, position and width of a Gaussian source
// from a lattice of temperature sensors. The source is parametrized by its total power rather than
// its peak value: far from the source the data see only the power, so (peak, width) would be a
// nearly flat valley of F (condition number ~10^3) while (power, width) are almost decoupled.
//
//     -Laplace(u) = Q / (2 pi s^2) exp(-((x - z_1)^2 + (y - z_2)^2) / (2 s^2))   in (0,1)^2,
//     Q = exp(z_0) (total power),  s = exp(z_3) (width)
//     u = 0 on the boundary,     F(z) = sum_s ((u(x_s, y_s) - d_s) / d_max)^2
//
// The source depends nonlinearly on z but the operator does not: R = A u - b(z), so the gradient
// error is still linear in the residuals, with constants ||A^-1 b'(z)|| and ||A^-1 P A^-1 b'(z)||
// (A symmetric). They are bounded at each z in O(n) by ||b'(z)|| / lambda_min and
// ||P|| ||b'(z)|| / lambda_min^2, lambda_min = 8 sin^2(pi h / 2) / h^2 the smallest eigenvalue of
// A (known in closed form): rigorous, and tight because the Gaussian source is smooth (mostly the
// low modes of A). Certified gamma; SOR for the state and the adjoint.
#pragma once

#include "common.hpp"

namespace simopt::gallery {

class HeatSource {
public:
    struct Options {
        int N = 63;          ///< interior points per direction
        int sensors = 9;     ///< sensors x sensors lattice
        Vec zTrue = {std::log(0.4), 0.62, 0.35, std::log(0.08)};
    };
    struct State {
        explicit State(std::size_t P2) : u(P2, 0.0), psi(P2, 0.0), f(P2, 0.0), d(P2, 0.0) {}
        Vec u, psi, f, d;
    };

    explicit HeatSource(Options o) : opt_(std::move(o)), N_(opt_.N), P_(N_ + 2), h_(1.0 / (N_ + 1)) {
        require(N_ >= 8 && opt_.zTrue.size() == 4, "heat_source: need N >= 8 and z_true with 4 entries");
        const double ih2 = 1.0 / (h_ * h_);
        A_ = {4.0 * ih2, -ih2, -ih2, -ih2, -ih2};
        lu_ = stencilLU(A_, N_);
        omega_ = 2.0 / (1.0 + std::sin(std::numbers::pi * h_));
        for (int i = 0; i < P_; ++i) x_.push_back(i * h_);
        misfit_.sensors = latticeSensors(N_, opt_.sensors);
        State st = makeState();
        solveState(opt_.zTrue, {1e-12, 10'000'000}, st);
        misfit_.setData(st.u);
    }

    std::string name() const { return "heat_source"; }
    std::size_t designDim() const { return 4; }
    std::size_t stateDim() const { return static_cast<std::size_t>(N_) * N_; }
    State makeState() const { return State(static_cast<std::size_t>(P_) * P_); }

    SolveReport solveState(const Vec& z, const SolveControl& ctl, State& s) const {
        source(z, s.f);
        return A_.sor(omega_, s.f, s.u, N_, ctl);
    }
    SolveReport solveAdjoint(const Vec&, const SolveControl& ctl, State& s) const {
        misfit_.derivative(s.u, s.d);
        return A_.sor(omega_, s.d, s.psi, N_, ctl);  // A is symmetric
    }
    double objective(const Vec&, const State& s) const { return misfit_.value(s.u); }
    /// grad F = b'(z)' psi
    void gradient(const Vec& z, const State& s, Vec& g) const {
        g.assign(4, 0.0);
        forEachDerivative(z, [&](int k, const double (&db)[4]) {
            for (int j = 0; j < 4; ++j) g[j] += db[j] * s.psi[k];
        });
    }
    void resetWarmStart(State& s, Equation eq) const {
        Vec& v = eq == Equation::State ? s.u : s.psi;
        std::fill(v.begin(), v.end(), 0.0);
    }

    /// State and adjoint by banded LU of the 5-point Laplacian (exact reference gradients).
    bool solveExact(const Vec& z, State& s) const {
        std::fill(s.f.begin(), s.f.end(), 0.0);
        source(z, s.f);
        Vec w = interior(s.f, N_);
        lu_.solve(w.data());
        s.u = padded(w, N_);
        misfit_.derivative(s.u, s.d);
        w = interior(s.d, N_);
        lu_.solve(w.data());  // A is symmetric
        s.psi = padded(w, N_);
        return true;
    }

    std::optional<ErrorConstants> errorConstants(const Vec& z) const {
        std::vector<Vec> B(4, Vec(static_cast<std::size_t>(P_) * P_, 0.0));
        forEachDerivative(z, [&](int k, const double (&db)[4]) {
            for (int j = 0; j < 4; ++j) B[j][k] = db[j];
        });
        const double nb = spectralNormRows(B);  // ||b'(z)||_2
        const double lmin = 8.0 * std::pow(std::sin(0.5 * std::numbers::pi * h_), 2) / (h_ * h_);
        const double nP = 2.0 / (misfit_.scale * misfit_.scale);
        ErrorConstants c;
        c.adjoint = nb / lmin;
        c.state = nP * nb / (lmin * lmin);
        c.dependsOnZ = true;
        return c;
    }

    Field stateField(const State& s) const { return {"u", P_, P_, x_, s.u}; }
    bool setData(const Vec& d) { return misfit_.replace(d); }
    void predictions(const State& s, Vec& out) const { misfit_.predict(s.u, out); }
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
        return {{"type", "heat_source"},
                {"title", "locating a heat source in a plate"},
                {"N", std::to_string(N_)},
                {"sensors", std::to_string(misfit_.sensors.size())},
                {"z_true", fmtVec(opt_.zTrue)},
                {"z_label", "log power, x0, y0, log width"}};
    }

private:
    /// b(z) at every interior node and its four partial derivatives
    template <class Fn>
    void forEachDerivative(const Vec& z, Fn&& fn) const {
        const double s2 = std::exp(2.0 * z[3]), amp = std::exp(z[0]) / (2.0 * std::numbers::pi * s2);
        for (int ix = 1; ix <= N_; ++ix)
            for (int iy = 1; iy <= N_; ++iy) {
                const double dx = x_[ix] - z[1], dy = x_[iy] - z[2], r2 = dx * dx + dy * dy;
                const double b = amp * std::exp(-0.5 * r2 / s2);
                const double db[4] = {b, b * dx / s2, b * dy / s2, b * (r2 / s2 - 2.0)};
                fn(ix * P_ + iy, db);
            }
    }
    void source(const Vec& z, Vec& f) const {
        forEachDerivative(z, [&](int k, const double (&db)[4]) { f[k] = db[0]; });
    }

    Options opt_;
    int N_, P_;
    double h_, omega_;
    Stencil5 A_;
    BandLU lu_;
    Vec x_;
    Misfit misfit_;
};

}  // namespace simopt::gallery
