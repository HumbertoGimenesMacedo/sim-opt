// Damage detection in a beam: recover the bending flexibility of 6 segments of a simply supported
// Euler-Bernoulli beam from deflection measurements under a known load.
//
//     -u''(x) = -m(x) z(x),   u(0) = u(1) = 0,      z = 1 / EI (flexibility), constant per segment,
//     m(x) = m_0 + x (1 - x) / 2   (equal end moments m_0 and a uniform unit load),
//     F(z) = sum_s ((u(x_s) - d_s) / d_max)^2
//
// Where the design sits in the equation: with the flexibility the deflection is LINEAR in z, so F is
// a convex quadratic with a unique minimizer (z_true, the data being noise-free) and a constant
// Hessian (exact Lipschitz constant, theory step theta = 0.99). With the stiffness or its logarithm
// (u depends on exp(-z)) F would be non-convex and less well conditioned away from z_true.
//
// The data are a double integral of the curvature m z, so each extra segment costs a factor of
// several in the condition number of F: the design is kept coarse (6 segments, 2.7e3), and the end
// moments make the segments next to the supports, where x (1 - x) / 2 vanishes, visible in the
// data. A and b'(z) are constant: the error constants ||A^-1 B|| and ||A^-1 P A^-1 B|| are exact,
// computed once by Thomas. Certified gamma.
#pragma once

#include "common.hpp"
#include "simopt/linalg/sor.hpp"
#include "simopt/linalg/thomas.hpp"

namespace simopt::gallery {

class Beam {
public:
    struct Options {
        int M = 127;        ///< interior nodes
        int sensors = 15;
        double endMoment = 0.5;  ///< m_0: keeps the segments next to the supports visible in the data
        Vec zTrue = {1.0, 1.0, 2.0, 1.0, 1.0 / 0.7, 1.0};  ///< one entry per segment; two damaged (EI halved, -30%)
    };
    struct State {
        explicit State(int P) : u(P, 0.0), psi(P, 0.0), f(P, 0.0), d(P, 0.0), c(P, 0.0) {}
        Vec u, psi;  ///< M + 2 entries with the (zero) Dirichlet values
        Vec f, d, c;
    };

    explicit Beam(Options o) : opt_(std::move(o)), M_(opt_.M), h_(1.0 / (M_ + 1)) {
        segments_ = static_cast<int>(opt_.zTrue.size());
        require(M_ >= 8 && segments_ >= 1 && segments_ <= M_, "beam: need M >= 8 and 1 to M segments (z_true)");
        omega_ = 2.0 / (1.0 + std::sin(std::numbers::pi * h_));
        exact_ = linalg::ToeplitzThomas(M_, -1.0 / (h_ * h_), 2.0 / (h_ * h_), -1.0 / (h_ * h_));
        x_.resize(M_ + 2);
        for (int i = 0; i < M_ + 2; ++i) x_[i] = i * h_;
        seg_.assign(M_ + 2, 0);
        for (int i = 1; i <= M_; ++i) seg_[i] = std::min(static_cast<int>(x_[i] * segments_), segments_ - 1);
        for (int s : evenSensors(M_, opt_.sensors)) misfit_.sensors.push_back(s + 1);
        State st = makeState();
        solveState(opt_.zTrue, {1e-13, 10'000'000}, st);
        misfit_.setData(st.u);
        constants_ = exactConstants();
    }

    std::string name() const { return "beam"; }
    std::size_t designDim() const { return static_cast<std::size_t>(segments_); }
    std::size_t stateDim() const { return static_cast<std::size_t>(M_); }
    State makeState() const { return State(M_ + 2); }

    SolveReport solveState(const Vec& z, const SolveControl& ctl, State& s) const {
        for (int i = 1; i <= M_; ++i) s.f[i] = rhs(z, i);
        return linalg::sorTridiagonal(-1.0 / (h_ * h_), 2.0 / (h_ * h_), -1.0 / (h_ * h_), omega_, s.f.data(),
                                      s.u.data(), s.c.data(), M_, ctl);
    }
    SolveReport solveAdjoint(const Vec&, const SolveControl& ctl, State& s) const {
        misfit_.derivative(s.u, s.d);  // A is symmetric
        return linalg::sorTridiagonal(-1.0 / (h_ * h_), 2.0 / (h_ * h_), -1.0 / (h_ * h_), omega_, s.d.data(),
                                      s.psi.data(), s.c.data(), M_, ctl);
    }
    double objective(const Vec&, const State& s) const { return misfit_.value(s.u); }
    /// R = A u - b(z), b_i = -m_i z_seg(i): grad F = (db/dz)' psi = -sum_{i in segment j} m_i psi_i
    void gradient(const Vec&, const State& s, Vec& g) const {
        g.assign(designDim(), 0.0);
        for (int i = 1; i <= M_; ++i) g[seg_[i]] -= moment(x_[i]) * s.psi[i];
    }
    bool constantHessian() const { return true; }  // u is linear in z: F is quadratic
    void resetWarmStart(State& s, Equation eq) const {
        Vec& v = eq == Equation::State ? s.u : s.psi;
        std::fill(v.begin(), v.end(), 0.0);
    }

    std::optional<ErrorConstants> errorConstants(const Vec&) const { return constants_; }
    /// State and adjoint by Thomas (exact reference gradients).
    bool solveExact(const Vec& z, State& s) const {
        for (int i = 1; i <= M_; ++i) s.u[i] = rhs(z, i);
        s.u[0] = s.u[M_ + 1] = 0.0;
        exact_.solve(s.u.data() + 1);
        misfit_.derivative(s.u, s.psi);
        exact_.solve(s.psi.data() + 1);
        return true;
    }

    Field stateField(const State& s) const { return {"u", M_ + 2, 1, x_, s.u}; }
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
        return {{"type", "beam"},
                {"title", "damage detection in an Euler-Bernoulli beam"},
                {"M", std::to_string(M_)},
                {"segments", std::to_string(segments_)},
                {"sensors", std::to_string(misfit_.sensors.size())},
                {"z_true", fmtVec(opt_.zTrue)},
                {"z_label", "flexibility 1/EI of each segment"}};
    }
    const Options& options() const { return opt_; }

private:
    double moment(double x) const { return opt_.endMoment + 0.5 * x * (1.0 - x); }
    double rhs(const Vec& z, int i) const { return -moment(x_[i]) * z[seg_[i]]; }

    /// D_psi = ||B' A^-1||, D_R = ||B' A^-1 P A^-1|| with B = db/dz (A symmetric): rows A^-1 B_j and
    /// A^-1 P A^-1 B_j
    ErrorConstants exactConstants() const {
        const auto n = designDim();
        std::vector<Vec> W(n, Vec(M_, 0.0)), V(n);
        for (int i = 1; i <= M_; ++i) W[seg_[i]][i - 1] = -moment(x_[i]);
        for (auto& w : W) exact_.solve(w.data());
        Vec full(M_ + 2, 0.0);
        for (std::size_t j = 0; j < n; ++j) {
            for (int i = 0; i < M_; ++i) full[i + 1] = W[j][i];
            const Vec pw = misfit_.project(full);
            V[j].resize(M_);
            for (int i = 0; i < M_; ++i) V[j][i] = pw[i + 1];
            exact_.solve(V[j].data());
        }
        ErrorConstants c;
        c.adjoint = spectralNormRows(W);
        c.state = spectralNormRows(V);
        c.dependsOnZ = false;
        return c;
    }

    Options opt_;
    int M_, segments_ = 0;
    double h_, omega_;
    linalg::ToeplitzThomas exact_;
    Vec x_;
    std::vector<int> seg_;
    Misfit misfit_;
    ErrorConstants constants_;
};

}  // namespace simopt::gallery
