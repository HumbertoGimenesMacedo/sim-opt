// Optimization invariants: BFGS secant equation and positive definiteness, the dual (inverse)
// form of Powell damping, the H.8 guarantees (5.10a)-(5.10b) for any inner rule, and IGDM-D
// convergence on a small instance.
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <cmath>

#include "simopt/optim/direction.hpp"
#include "simopt/optim/igdmd.hpp"
#include "simopt/oracle/artea.hpp"
#include "simopt/oracle/curvature.hpp"
#include "simopt/tools.hpp"
#include "simopt/problems/laplace2d.hpp"
#include "simopt/problems/second_order_ode.hpp"

using namespace simopt;
using namespace simopt::optim;
using Catch::Approx;

namespace {
bool positiveDefinite(const Mat& H) {  // Cholesky
    const std::size_t n = H.size();
    Mat L(n);
    for (std::size_t j = 0; j < n; ++j) {
        double s = H(j, j);
        for (std::size_t k = 0; k < j; ++k) s -= L(j, k) * L(j, k);
        if (s <= 0) return false;
        L(j, j) = std::sqrt(s);
        for (std::size_t i = j + 1; i < n; ++i) {
            double t = H(i, j);
            for (std::size_t k = 0; k < j; ++k) t -= L(i, k) * L(j, k);
            L(i, j) = t / L(j, j);
        }
    }
    return true;
}
/// a direction rule that proposes whatever it is told (to test the safeguard)
struct Fixed final : DirectionRule {
    Vec d;
    void propose(const IterState&, Vec& s) override { s = d; }
    std::string describe() const override { return "fixed"; }
};
}  // namespace

TEST_CASE("BFGS: secant equation H+ y = s and SPD after each accepted update", "[optim][bfgs]") {
    Bfgs b(3, BfgsOptions{});
    const Vec pairs[3][2] = {{{1, 0.5, -0.2}, {2, 0.3, 0.1}}, {{-0.3, 1, 0.4}, {0.1, 1.5, 0.6}}, {{0.2, -0.1, 1}, {0.3, 0.2, 2.2}}};
    for (const auto& pr : pairs) {
        b.observe(pr[0], pr[1], {1.0, 1.0, 0.0});
        const Vec Hy = b.inverseHessian() * pr[1];
        for (int i = 0; i < 3; ++i) CHECK(Hy[i] == Approx(pr[0][i]).margin(1e-12));
        CHECK(positiveDefinite(b.inverseHessian()));
    }
    CHECK(b.updates() == 3);
}

TEST_CASE("BFGS: negative curvature is skipped, H stays SPD", "[optim][bfgs]") {
    Bfgs b(2, BfgsOptions{});
    b.observe({1, 0}, {-1, 0}, {1, 1, 0});
    CHECK(b.updates() == 0);
    CHECK(b.skips() == 1);
    CHECK(positiveDefinite(b.inverseHessian()));
}

TEST_CASE("BFGS: Powell damping in inverse form damps s, giving s~'y = 0.2 y'Hy", "[optim][bfgs]") {
    BfgsOptions o;
    o.curvature = CurvaturePolicy::PowellDamping;
    Bfgs b(2, o);
    const Vec s = {1.0, 0.0}, y = {0.05, 1.0};  // s'y = 0.05 < 0.2 y'Hy = 0.2005
    b.observe(s, y, {1, 1, 0});
    REQUIRE(b.updates() == 1);
    // H+ y = s~ with s~ = theta s + (1-theta) y (H = I), theta = 0.8 y'y / (y'y - s'y)
    const double yy = 1.0025, sy = 0.05, theta = 0.8 * yy / (yy - sy);
    const Vec Hy = b.inverseHessian() * y;
    CHECK(Hy[0] == Approx(theta * s[0] + (1 - theta) * y[0]).margin(1e-12));
    CHECK(Hy[1] == Approx(theta * s[1] + (1 - theta) * y[1]).margin(1e-12));
    CHECK(dot(Hy, y) == Approx(0.2 * yy).epsilon(1e-12));
    CHECK(positiveDefinite(b.inverseHessian()));
}

TEST_CASE("BFGS: noise-aware skip rejects pairs inside the gradient-error band", "[optim][bfgs]") {
    BfgsOptions o;
    o.curvature = CurvaturePolicy::NoiseAwareSkip;
    Bfgs b(2, o);
    // s'y = 0.01, noise bound = 2 * 1 * (0.1/0.9) * (1 + 1) = 0.44 -> skip
    b.observe({1, 0}, {0.01, 0.0}, {1.0, 1.0, 0.1});
    CHECK(b.skips() == 1);
    b.observe({1, 0}, {1.0, 0.0}, {1.0, 1.0, 0.1});
    CHECK(b.updates() == 1);
}

TEST_CASE("H.8 safeguard: (5.10a)-(5.10b) hold for any proposal", "[optim][h8]") {
    const Vec g = {1.0, -2.0, 0.5};
    const double gn = norm2(g);
    const Vec proposals[] = {{-1, 2, -0.5}, {1, 0, 0}, {-100, 3, 0}, {0, 0, 0}, {-1e-9, 2e-9, 0}, {NAN, 1, 1}};
    for (auto test : {H8Params::TestPoint::AfterLength, H8Params::TestPoint::BeforeLength})
        for (auto len : {H8Params::Length::Normalize, H8Params::Length::Clip})
            for (const auto& d : proposals) {
                auto inner = std::make_unique<Fixed>();
                inner->d = d;
                H8Params p;
                p.c1p = 0.1;
                p.length = len;
                p.test = test;
                H8Safeguard sg(std::move(inner), p);
                Vec s;
                sg.propose({0, g, g, gn}, s);
                CHECK(-dot(g, s) >= p.c1p * gn * gn - 1e-14);  // (5.10a)
                CHECK(norm2(s) <= p.c2p * gn + 1e-14);         // (5.10b)
            }
}

TEST_CASE("H.8: the test after normalization accepts good directions of any scale", "[optim][h8]") {
    // A quasi-Newton direction -Hg with H of small scale: it points almost along -g, but before
    // normalization -g's ~ ||H|| ||g||^2 < c1' ||g||^2 and it is rejected; after normalization the
    // test measures only the angle and accepts it.
    const Vec g = {1.0, 1e-3};
    const Vec d = {-1e-4, -1e-5};
    for (auto [test, expectFallback] : {std::pair{H8Params::TestPoint::AfterLength, false},
                                        std::pair{H8Params::TestPoint::BeforeLength, true}}) {
        auto inner = std::make_unique<Fixed>();
        inner->d = d;
        H8Params p;
        p.c1p = 1e-3;
        p.test = test;
        H8Safeguard sg(std::move(inner), p);
        Vec s;
        sg.propose({0, g, g, norm2(g)}, s);
        CHECK(sg.lastWasFallback() == expectFallback);
    }
}

TEST_CASE("IGDM-D with IBFGS converges on the ODE problem", "[optim][integration]") {
    problems::SecondOrderOde::Options po;
    po.M = 16;
    const auto pp = makeProblem(problems::SecondOrderOde(po));
    const problems::Problem& p = *pp;
    oracle::ArteaOracle o(p, std::make_unique<oracle::FixedGamma>(1e-3, 1e-3), oracle::ArteaParams{});
    BfgsOptions bo;
    auto dir = std::make_unique<H8Safeguard>(std::make_unique<Bfgs>(8, bo), H8Params{});
    StepRule step;
    step.t = 1.15 / 12;
    StoppingRule stop;
    stop.gradTol = 1e-5;
    stop.maxIters = 200000;
    Igdmd opt(o, std::move(dir), step, stop);
    const auto r = opt.run({1.5, 2.0, -7.0, 0.2, -0.4, 0.1, 1.0, -0.2});
    CHECK(r.converged);
    const auto ref = oracle::referenceGradient(p, r.z);
    CHECK(ref.gradNorm < 2e-5);
}

TEST_CASE("Theory step: admissible factor follows Thm. 6.4 and H.13", "[optim][step]") {
    // exact gradients, steepest descent: 2 c1 / c2^2 = 2
    CHECK(admissibleStepFactor(1.0, 1.0, 0.0) == Approx(2.0));
    // zeta = 0.1, c1' = 0.5, c2' = 1: c1 = 0.4/1.21, c2 = 1/0.9
    CHECK(admissibleStepFactor(0.5, 1.0, 0.1) == Approx(2.0 * (0.4 / 1.21) * 0.81));
    CHECK_THROWS(admissibleStepFactor(0.5, 1.0, 0.5));  // zeta must be < c1'/c2'
    // L is estimated at z0, re-estimated at k = 100, 400, ... and never decreases
    StepRule r;
    r.kind = StepRule::Kind::Theory;
    r.factor = 2.0;
    double next = 2.0;
    r.lipschitzAt = [&next](const Vec&) { return next; };
    r.update(0, {0.0});
    CHECK(r.lipschitz == 2.0);
    next = 5.0;
    r.update(99, {0.0});
    CHECK(r.lipschitz == 2.0);  // not on the schedule
    r.update(100, {0.0});
    CHECK(r.lipschitz == 5.0);
    next = 1.0;
    r.update(400, {0.0});
    CHECK(r.lipschitz == 5.0);  // non-increasing step
    CHECK(r(400) == Approx(0.9 * 2.0 / 5.0));
}

TEST_CASE("Curvature estimate: the ODE Hessian at the reference parameters is PSD", "[oracle][step]") {
    problems::SecondOrderOde::Options po;
    po.M = 16;
    problems::SecondOrderOde p(po);
    const auto c = simopt::estimateCurvature(p, {1, -3, -4, 1, 1, 5, 0, 0});
    REQUIRE(c.eigenvalues.size() == 8);
    CHECK(c.lipschitz > 0);
    for (std::size_t i = 0; i < 8; ++i)  // Hessian of a least-squares objective near its minimum: ~PSD
        CHECK(c.eigenvalues[i] > -1e-3 * c.lipschitz);
}

TEST_CASE("Curvature estimate: Laplace declares a constant Hessian and it is", "[oracle][step]") {
    problems::Laplace2D::Options lo;
    lo.M = 12;
    problems::Laplace2D p(lo);
    REQUIRE(p.constantHessian());
    const auto a = simopt::estimateCurvature(p, {0.5, 1.0, 0.25});
    const auto b = simopt::estimateCurvature(p, {-2.0, 3.0, 1.5});
    CHECK(a.lipschitz == Approx(b.lipschitz).epsilon(1e-5));
    problems::SecondOrderOde::Options po;
    po.M = 16;
    CHECK_FALSE(makeProblem(problems::SecondOrderOde(po))->constantHessian());  // optional member absent
}
