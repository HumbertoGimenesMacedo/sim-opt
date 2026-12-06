// Contract tests every ReducedProblem must pass: the adjoint gradient equals finite differences of F,
// and the discretization reproduces the analytical solution at second order.
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <memory>

#include "simopt/problems/laplace2d.hpp"
#include "simopt/problems/second_order_ode.hpp"
#include "simopt/reduced_problem.hpp"

using namespace simopt;
using namespace simopt::problems;
using Catch::Approx;

namespace {

template <ReducedProblem P>
double fdError(const P& p, const Vec& z) {
    auto ws = p.makeState();
    SolveControl ctl;
    ctl.tol = 1e-12;
    p.solveState(z, ctl, ws);
    p.solveAdjoint(z, ctl, ws);
    Vec g;
    p.gradient(z, ws, g);
    Vec fd(z.size());
    for (std::size_t i = 0; i < z.size(); ++i) {
        const double h = 1e-6 * std::max(1.0, std::abs(z[i]));
        Vec zp = z, zm = z;
        zp[i] += h;
        zm[i] -= h;
        p.solveState(zp, ctl, ws);
        const double fp = p.objective(zp, ws);
        p.solveState(zm, ctl, ws);
        const double fm = p.objective(zm, ws);
        fd[i] = (fp - fm) / (2 * h);
    }
    return norm2(g - fd) / norm2(fd);
}

}  // namespace

TEST_CASE("ODE: adjoint gradient matches finite differences", "[problems][ode]") {
    for (auto guess : {InitialGuess::Zero, InitialGuess::Previous, InitialGuess::BoundaryInterpolation}) {
        SecondOrderOde::Options o;
        o.M = 24;
        o.stateGuess = guess;
        SecondOrderOde p(o);
        CHECK(fdError(p, {1.5, 2.0, -7.0, 0.2, -0.4, 0.1, 1.0, -0.2}) < 1e-6);
        o.lambda = 0.0;
        SecondOrderOde q(o);
        CHECK(fdError(q, {1.1, -2.0, -3.0, 0.5, 1.0, 2.0, 0.3, -0.4}) < 1e-6);
    }
}

TEST_CASE("ODE: discrete solution converges to the analytical one at second order", "[problems][ode]") {
    const Vec z = {1, -3, -4, 1, 1, 5, 0, 0};
    double prevErr = 0.0;
    for (int M : {31, 63, 127}) {
        SecondOrderOde::Options o;
        o.M = M;
        SecondOrderOde p(o);
        auto ws = p.makeState();
        SolveControl ctl;
        ctl.tol = 1e-8;  // residual carries 1/h^2: 1e-12 is below rounding at M = 127
        REQUIRE(p.solveState(z, ctl, ws).converged());
        const auto f = p.stateField(ws);
        double err = 0.0;
        for (int j = 0; j < f.rows; ++j)
            err = std::max(err, std::abs(f.values[j] - SecondOrderOde::analyticalSolution(z, f.x[j])));
        if (prevErr > 0) CHECK(prevErr / err > 3.5);  // ~4 for O(h^2)
        prevErr = err;
    }
}

TEST_CASE("ODE: relaxation factor follows eq. (2.48)", "[problems][ode]") {
    SecondOrderOde::Options o;
    o.M = 32;
    SecondOrderOde p(o);
    const Vec z = {1, 4, -1, 1, 0, -2, 0, 1};  // Fig. 2.4: r_opt = 1.7912
    CHECK(p.relaxation(z) == Approx(1.7912).margin(5e-4));
}

TEST_CASE("Laplace: adjoint gradient matches finite differences", "[problems][laplace]") {
    for (auto adj : {InitialGuess::Zero, InitialGuess::Previous}) {
        Laplace2D::Options o;
        o.M = 10;
        o.adjointGuess = adj;
        o.restart.m = 6;
        Laplace2D p(o);
        CHECK(fdError(p, {0.5, 1.0, 0.25}) < 1e-6);
    }
    Laplace2D::Options o;
    o.M = 9;
    o.degree = 3;
    o.zRef = {0.0, 1.0, 0.5, -1.5};
    o.nu = 2;
    o.restart.kind = linalg::GmresRestart::Kind::LegacyAdaptive;
    Laplace2D p(o);
    CHECK(fdError(p, {0.1, 0.5, -0.2, 0.3}) < 1e-6);
}

TEST_CASE("Laplace: series solution matches boundary data and the discrete solution", "[problems][laplace]") {
    const Vec z = {0.0, 1.0, -1.0};
    CHECK(Laplace2D::analyticalSolution(z, 1.0, 0.3) == Approx(0.3 * 0.7));
    CHECK(Laplace2D::analyticalSolution(z, 0.0, 0.3) == 0.0);
    // u(x,y) for f = y(1-y): known value at the centre from the series, compare with AF1 on a fine grid
    Laplace2D::Options o;
    o.M = 63;
    Laplace2D p(o);
    auto ws = p.makeState();
    SolveControl ctl;
    ctl.tol = 1e-9;
    REQUIRE(p.solveState(z, ctl, ws).converged());
    const auto f = p.stateField(ws);
    const int c = 32, r = 16;  // x = 0.5, y = 0.25
    const double exact = Laplace2D::analyticalSolution(z, f.x[c], f.x[r]);
    CHECK(f.values[static_cast<std::size_t>(c) * f.rows + r] == Approx(exact).margin(1e-4));
}

TEST_CASE("Laplace: sampling is deterministic and counts nu(M+1)+2 points at most", "[problems][laplace]") {
    Laplace2D::Options o;
    o.M = 32;
    Laplace2D a(o), b(o);
    CHECK(a.measurements().index == b.measurements().index);
    CHECK(a.measuredCount() <= 4 * 33 + 2);
    CHECK(a.measuredCount() > 3 * 33);
    CHECK(a.alphas().size() == 5);
    CHECK(a.alphas().front() > a.alphas().back());  // eq. (2.106) starts at alpha_H
}

TEST_CASE("Laplace: preconditioner weight is the optimal line-SOR factor", "[problems][laplace]") {
    for (int M : {32, 64, 128}) {
        Laplace2D::Options o;
        o.M = M;
        const double h = 1.0 / (M + 1), cs = std::cos(M_PI * h), rho = cs / (2.0 - cs);
        CHECK(Laplace2D(o).precondOmega() == Approx(2.0 / (1.0 + std::sqrt(1.0 - rho * rho))));
    }
    Laplace2D::Options o;
    o.M = 32;
    CHECK(Laplace2D(o).precondOmega() == Approx(1.7637).margin(1e-4));
    o.precondRule = Laplace2D::Options::PrecondOmega::LegacyFit;
    CHECK(Laplace2D(o).precondOmega() == Approx(1.7620).margin(1e-4));
}
