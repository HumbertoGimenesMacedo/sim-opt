// A problem written from scratch for SimOpt: find the heat source of a rod from temperature
// samples. Nothing here comes from SimOpt except the types of the contract.
//
//     -u''(x) = f(x; z) = sum_{j=1}^{n} z_j sin(j pi x),  0 < x < 1,  u(0) = u(1) = 0
//     F(z)    = sum_i (u(x_i) - d_i)^2                     (d_i: measured temperatures)
//
// Discretized by finite differences on M interior nodes: A u = Phi z, A = tridiag(-1, 2, -1)/h^2.
// Reduced gradient (thesis, Sec. 2.2): with R(z, u) = A u - Phi z and the adjoint A^T psi = dF/du,
// grad F = -(dR/dz)^T psi = Phi^T psi.
#pragma once

#include <cmath>
#include <numbers>
#include <string>
#include <utility>
#include <vector>

#include "simopt/reduced_problem.hpp"

namespace rod {

using simopt::SolveControl;
using simopt::SolveReport;
using simopt::SolveStatus;
using simopt::Vec;

class HeatSource {
public:
    /// What a solve changes. SimOpt keeps one State per oracle and never looks inside.
    struct State {
        Vec u, psi;  // the last approximations are the warm starts of the next solves
    };

    HeatSource(int M, Vec zTrue, int samples) : M_(M), h_(1.0 / (M + 1)), n_(zTrue.size()) {
        omega_ = 2.0 / (1.0 + std::sin(std::numbers::pi * h_));  // optimal SOR weight for this A
        for (std::size_t j = 0; j < n_; ++j) {
            phi_.emplace_back(M_);
            for (int i = 0; i < M_; ++i) phi_[j][i] = std::sin((j + 1.0) * std::numbers::pi * x(i));
        }
        for (int s = 0; s < samples; ++s) sensors_.push_back((s + 1) * (M_ + 1) / (samples + 1) - 1);
        State st = makeState();                // synthetic data: the exact model at zTrue
        solveState(zTrue, {1e-12, 1'000'000}, st);
        for (int i : sensors_) data_.push_back(st.u[i]);
    }

    // ---------------------------------------------------------------- required by the contract
    std::size_t designDim() const { return n_; }
    State makeState() const { return {Vec(M_, 0.0), Vec(M_, 0.0)}; }

    /// A u = Phi z, by SOR until ||A u - Phi z||_2 < ctl.tol (the tolerance ARTEA chooses).
    SolveReport solveState(const Vec& z, const SolveControl& ctl, State& s) const {
        Vec b(M_, 0.0);
        for (std::size_t j = 0; j < n_; ++j)
            for (int i = 0; i < M_; ++i) b[i] += z[j] * phi_[j][i];
        return sor(b, ctl, s.u);
    }
    /// A psi = dF/du = 2 (u_i - d_i) at the sensors (A is symmetric).
    SolveReport solveAdjoint(const Vec&, const SolveControl& ctl, State& s) const {
        Vec b(M_, 0.0);
        for (std::size_t k = 0; k < sensors_.size(); ++k) b[sensors_[k]] = 2.0 * (s.u[sensors_[k]] - data_[k]);
        return sor(b, ctl, s.psi);
    }
    double objective(const Vec&, const State& s) const {
        double f = 0.0;
        for (std::size_t k = 0; k < sensors_.size(); ++k) f += std::pow(s.u[sensors_[k]] - data_[k], 2);
        return f;
    }
    void gradient(const Vec&, const State& s, Vec& g) const {
        g.assign(n_, 0.0);
        for (std::size_t j = 0; j < n_; ++j) g[j] = simopt::dot(phi_[j], s.psi);
    }

    // ---------------------------------------------------------------- optional members
    std::string name() const { return "rod_heat_source"; }
    std::size_t stateDim() const { return static_cast<std::size_t>(M_); }
    simopt::Field stateField(const State& s) const {
        Vec xs(M_);
        for (int i = 0; i < M_; ++i) xs[i] = x(i);
        return {"u", M_, 1, xs, s.u};
    }
    /// the data, for plots, noisy data and the discrepancy principle
    simopt::Measurements measurements() const {
        simopt::Measurements m;
        for (std::size_t k = 0; k < sensors_.size(); ++k) {
            m.index.push_back(sensors_[k]);
            m.x.push_back(x(sensors_[k]));
            m.target.push_back(data_[k]);
        }
        return m;
    }
    /// replace the data (simopt::addNoise)
    bool setData(const Vec& d) {
        if (d.size() != data_.size()) return false;
        data_ = d;
        return true;
    }
    /// u at the sensors (the data residual of the discrepancy principle)
    void predictions(const State& s, Vec& out) const {
        out.resize(sensors_.size());
        for (std::size_t k = 0; k < sensors_.size(); ++k) out[k] = s.u[sensors_[k]];
    }

private:
    double x(int i) const { return (i + 1) * h_; }

    double residual(const Vec& b, const Vec& u) const {
        double r2 = 0.0;
        for (int i = 0; i < M_; ++i) {
            const double au = (2.0 * u[i] - (i > 0 ? u[i - 1] : 0.0) - (i + 1 < M_ ? u[i + 1] : 0.0)) / (h_ * h_);
            r2 += (au - b[i]) * (au - b[i]);
        }
        return std::sqrt(r2);
    }

    SolveReport sor(const Vec& b, const SolveControl& ctl, Vec& u) const {
        SolveReport rep;
        rep.initialResidual = rep.residual = residual(b, u);
        while (rep.residual >= ctl.tol && rep.iters < ctl.maxIters) {
            for (int i = 0; i < M_; ++i) {
                const double gs = 0.5 * (h_ * h_ * b[i] + (i > 0 ? u[i - 1] : 0.0) + (i + 1 < M_ ? u[i + 1] : 0.0));
                u[i] += omega_ * (gs - u[i]);
            }
            ++rep.iters;
            rep.residual = residual(b, u);
        }
        rep.status = rep.residual < ctl.tol ? SolveStatus::Converged : SolveStatus::MaxIterations;
        rep.work = 9.0 * M_ * static_cast<double>(rep.iters);  // flops: the error budget is split by cost
        return rep;
    }

    int M_;
    double h_, omega_;
    std::size_t n_;
    std::vector<Vec> phi_;
    std::vector<int> sensors_;
    Vec data_;
};

}  // namespace rod
