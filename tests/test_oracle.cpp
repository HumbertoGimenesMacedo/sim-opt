// Oracle invariants: ARTEA's acceptance tests (Alg. 7), the error condition H.12 when certified
// with gamma <= zeta/(2D), and the bookkeeping fixed in this version.
#include <cstdio>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <cmath>

#include "simopt/oracle/artea.hpp"
#include "simopt/oracle/calibrated_gamma.hpp"
#include "simopt/oracle/certified_gamma.hpp"
#include "simopt/problems/laplace2d.hpp"
#include "simopt/problems/second_order_ode.hpp"
#include "simopt/reduced_problem.hpp"

using namespace simopt;
using namespace simopt::oracle;
using Catch::Approx;

namespace {
std::shared_ptr<const problems::Problem> smallOde(int M = 32) {
    problems::SecondOrderOde::Options o;
    o.M = M;
    return makeProblem(problems::SecondOrderOde(o));
}
const Vec kZ0 = {1.5, 2.0, -7.0, 0.2, -0.4, 0.1, 1.0, -0.2};
}  // namespace

TEST_CASE("ARTEA: a certified gradient satisfies the acceptance tests of Alg. 7", "[oracle]") {
    const auto pp = smallOde();
    const auto& p = *pp;
    ArteaParams prm;
    ArteaOracle o(p, std::make_unique<FixedGamma>(1e-3, 1e-3), prm);
    const auto r = o.evaluate({kZ0, 0, kNaN, 1e-3});
    REQUIRE(r.ok);
    REQUIRE(r.certified);
    CHECK(r.stats.stateResidual <= 1e-3 * r.gradNorm);
    CHECK(r.stats.adjointResidual <= 1e-3 * r.gradNorm);
    // next iteration starts from tau = 0.5 gamma g_{k-1} (lines 4 and 12)
    const auto r2 = o.evaluate({kZ0, 1, r.gradNorm, 1e-3});
    CHECK(r2.certified);
}

TEST_CASE("ARTEA: H.12 holds when gamma <= zeta/(2D)", "[oracle][theory]") {
    // Measure D_R, D_psi with the calibrating controller, then run ARTEA with the admissible
    // gamma and compare with a tight reference gradient: ||g~ - grad F|| <= zeta ||grad F||.
    for (int M : {32, 64}) {
        const auto pp = smallOde(M);
        const auto& p = *pp;
        CalibratedGamma::Options co;
        co.costSplit = "equal";
        ArteaOracle o(p, std::make_unique<CalibratedGamma>(co), ArteaParams{});
        const double zeta = 0.1;
        Vec z = kZ0;
        const auto r = o.evaluate({z, 0, kNaN, zeta});
        REQUIRE(r.certified);
        const auto ref = referenceGradient(p, z, 1e-12);
        CHECK(norm2(r.grad - ref.grad) <= zeta * ref.gradNorm);
    }
}

TEST_CASE("ARTEA: floor stops pointless retries and reports not certified", "[oracle]") {
    const auto pp = smallOde();
    const auto& p = *pp;
    ArteaParams prm;
    prm.floorR = prm.floorPsi = 1e-2;  // floor far above gamma g: tests can never pass
    ArteaOracle o(p, std::make_unique<FixedGamma>(1e-9, 1e-9), prm);
    const auto r = o.evaluate({kZ0, 0, kNaN, 1e-3});
    CHECK(r.ok);
    CHECK_FALSE(r.certified);
    CHECK(r.stats.stateSolves == 1);    // no retry: the tolerance is already at the floor
    CHECK(r.stats.adjointSolves == 1);
}

TEST_CASE("ARTEA: the adjoint counter restarts for every new state (Alg. 7, line 14)", "[oracle]") {
    const auto pp = smallOde();
    const auto& p = *pp;
    ArteaParams prm;
    prm.maxStateTries = 3;
    prm.maxAdjointTries = 2;
    prm.floorR = prm.floorPsi = 1e-300;
    // gamma so small that both tests fail until the solvers hit rounding
    ArteaOracle o(p, std::make_unique<FixedGamma>(1e-18, 1e-18), prm);
    const auto r = o.evaluate({kZ0, 0, kNaN, 1e-3});
    CHECK(r.stats.stateSolves <= 3);
    CHECK(r.stats.adjointSolves <= 2 * r.stats.stateSolves);
    CHECK(r.stats.adjointSolves >= r.stats.stateSolves);  // every state gets its own adjoint loop
}

TEST_CASE("Fixed-tolerance oracle solves once per equation", "[oracle]") {
    problems::Laplace2D::Options lo;
    lo.M = 12;
    const auto pp = makeProblem(problems::Laplace2D(lo));
    const auto& p = *pp;
    FixedToleranceOracle o(p, 1e-9, 1e-9);
    const auto r = o.evaluate({Vec{0.5, 1.0, 0.25}, 0, kNaN, 0.0});
    CHECK(r.certified);
    CHECK(r.stats.stateSolves == 1);
    CHECK(r.stats.adjointSolves == 1);
    const auto ref = referenceGradient(p, {0.5, 1.0, 0.25}, 1e-12);
    CHECK(norm2(r.grad - ref.grad) <= 1e-6 * ref.gradNorm);
}

TEST_CASE("Laplace error constants bound the gradient error for any residuals", "[oracle][theory]") {
    problems::Laplace2D::Options lo;
    lo.M = 20;
    const auto pp = makeProblem(problems::Laplace2D(lo));
    const auto& p = *pp;
    const auto c = p.errorConstants({});
    REQUIRE(c.has_value());
    CHECK_FALSE(c->dependsOnZ);
    const Vec z = {0.5, 1.0, 0.25};
    const auto ref = referenceGradient(p, z, 1e-12);
    for (double tR : {1e-1, 1e-3, 1e-12})
        for (double tP : {1e-1, 1e-3, 1e-12})
            for (bool warm : {false, true}) {  // cold start, or warm start from another z
                auto ws = p.makeWorkspace();
                SolveControl ctl;
                if (warm) {
                    ctl.tol = 1e-10;
                    p.solveState({-1.0, 2.0, 3.0}, ctl, *ws);
                    p.solveAdjoint({-1.0, 2.0, 3.0}, ctl, *ws);
                }
                ctl.tol = tR;
                const auto rs = p.solveState(z, ctl, *ws);
                ctl.tol = tP;
                const auto ra = p.solveAdjoint(z, ctl, *ws);
                Vec g;
                p.reducedGradient(z, *ws, g);
                const double err = norm2(g - ref.grad);
                CHECK(err <= c->state * rs.residual + c->adjoint * ra.residual + 1e-10);
            }
}

TEST_CASE("Certified gamma: H.12 holds at every iteration (Laplace)", "[oracle][theory]") {
    problems::Laplace2D::Options lo;
    lo.M = 16;
    const auto pp = makeProblem(problems::Laplace2D(lo));
    const auto& p = *pp;
    CertifiedGamma::Options co;
    co.safety = 1.0 - 1e-9;  // zeta = req.zeta
    ArteaOracle o(p, std::make_unique<CertifiedGamma>(p, co), ArteaParams{});
    const double zeta = 0.05;
    Vec z = {0.5, 1.0, 0.25};
    double gPrev = kNaN, worst = 0.0;
    int certified = 0;
    for (int k = 0; k < 300; ++k) {
        const auto r = o.evaluate({z, k, gPrev, zeta});
        REQUIRE(r.ok);
        if (r.certified) {
            ++certified;
            const auto ref = referenceGradient(p, z, 1e-12);
            worst = std::max(worst, norm2(r.grad - ref.grad) / ref.gradNorm);
        }
        for (std::size_t i = 0; i < z.size(); ++i) z[i] -= 0.02 * r.grad[i];
        gPrev = r.gradNorm;
    }
    CHECK(certified == 300);
    CHECK(worst <= zeta);
}

TEST_CASE("ODE error constants bound the gradient error for any residuals", "[oracle][theory]") {
    const auto pp = smallOde(24);
    const auto& p = *pp;
    const auto c = p.errorConstants(kZ0);
    REQUIRE(c.has_value());
    const auto ref = referenceGradient(p, kZ0, 1e-12);
    CHECK(c->gradNorm == Approx(ref.gradNorm).epsilon(1e-6));
    for (double tR : {1e-1, 1e-3, 1e-12})
        for (double tP : {1e-1, 1e-3, 1e-12})
            for (bool warm : {false, true}) {
                auto ws = p.makeWorkspace();
                SolveControl ctl;
                if (warm) {
                    ctl.tol = 1e-10;
                    const Vec zo = {1, -3, -4, 1, 1, 5, 0, 0};
                    p.solveState(zo, ctl, *ws);
                    p.solveAdjoint(zo, ctl, *ws);
                }
                ctl.tol = tR;
                const auto rs = p.solveState(kZ0, ctl, *ws);
                ctl.tol = tP;
                const auto ra = p.solveAdjoint(kZ0, ctl, *ws);
                Vec g;
                p.reducedGradient(kZ0, *ws, g);
                const double R = rs.residual, r = ra.residual;
                const double bound = c->state * R + c->adjoint * r + c->quadratic * R * (c->stateGain * R + r);
                CHECK(norm2(g - ref.grad) <= bound + 1e-9);
            }
}

TEST_CASE("ODE perturbation bounds hold at points near the anchor", "[oracle][theory]") {
    const auto pp = smallOde(24);
    const auto& p = *pp;
    const auto c = p.errorConstants(kZ0);
    REQUIRE(c.has_value());
    REQUIRE(c->near);
    const auto same = c->near(kZ0);  // at the anchor the bounds are the anchor's constants
    REQUIRE(same.has_value());
    CHECK(same->state == Approx(c->state));
    CHECK(same->adjoint == Approx(c->adjoint));
    const Vec dir = {0.3, -1.0, 0.7, 0.5, -0.8, 0.2, 1.0, -0.6};
    for (double eps : {1e-6, 1e-5, 1e-4, 1e-3, 1e-2}) {
        Vec z = kZ0;
        for (std::size_t i = 0; i < z.size(); ++i) z[i] += eps * dir[i];
        const auto b = c->near(z);
        if (!b) continue;  // outside the region where the bounds hold
        const auto exact = p.errorConstants(z);
        CHECK(b->state >= exact->state);
        CHECK(b->adjoint >= exact->adjoint);
        CHECK(b->stateGain >= exact->stateGain * (1 - 1e-9));
        const auto ref = referenceGradient(p, z, 1e-12);
        for (double tR : {1e-1, 1e-3})
            for (double tP : {1e-1, 1e-3}) {
                auto ws = p.makeWorkspace();
                SolveControl ctl;
                ctl.tol = tR;
                const auto rs = p.solveState(z, ctl, *ws);
                ctl.tol = tP;
                const auto ra = p.solveAdjoint(z, ctl, *ws);
                Vec g;
                p.reducedGradient(z, *ws, g);
                const double R = rs.residual, r = ra.residual;
                const double bound = b->state * R + b->adjoint * r + b->quadratic * R * (b->stateGain * R + r);
                CHECK(norm2(g - ref.grad) <= bound + 1e-9);
            }
    }
    Vec far = kZ0;
    far[0] = 0.2;  // a large move: the bounds must refuse rather than extrapolate
    CHECK_FALSE(c->near(far).has_value());
}

TEST_CASE("Certified gamma: H.12 holds at every iteration (ODE)", "[oracle][theory]") {
    const auto pp = smallOde(16);
    const auto& p = *pp;
    CertifiedGamma::Options co;
    co.safety = 1.0 - 1e-9;
    auto ctlr = std::make_unique<CertifiedGamma>(p, co);
    const CertifiedGamma* cg = ctlr.get();
    ArteaOracle o(p, std::move(ctlr), ArteaParams{});
    const double zeta = 0.05;
    Vec z = kZ0;
    double gPrev = kNaN, worst = 0.0;
    int certified = 0;
    for (int k = 0; k < 400; ++k) {
        const auto r = o.evaluate({z, k, gPrev, zeta});
        REQUIRE(r.ok);
        if (r.certified) {
            ++certified;
            const auto ref = referenceGradient(p, z, 1e-12);
            worst = std::max(worst, norm2(r.grad - ref.grad) / ref.gradNorm);
        }
        for (std::size_t i = 0; i < z.size(); ++i) z[i] -= 0.04 * r.grad[i];
        gPrev = r.gradNorm;
    }
    CHECK(certified == 400);
    CHECK(worst <= zeta);
    CHECK(cg->gradientBoundMisses() == 0);
    CHECK(cg->recomputations() < 400);  // the perturbation bounds avoid most recomputations
    INFO("recomputations " << cg->recomputations());
}

TEST_CASE("Certified gamma with the work split is deterministic", "[oracle]") {
    // the split must not depend on timing: two runs give bit-identical iterates
    auto run = [](const problems::Problem& p, Vec z, double step) {
        CertifiedGamma::Options co;
        co.costSplit = "work";
        ArteaOracle o(p, std::make_unique<CertifiedGamma>(p, co), ArteaParams{});
        double gPrev = kNaN;
        for (int k = 0; k < 200; ++k) {
            const auto r = o.evaluate({z, k, gPrev, 0.05});
            for (std::size_t i = 0; i < z.size(); ++i) z[i] -= step * r.grad[i];
            gPrev = r.gradNorm;
        }
        return z;
    };
    auto ode = smallOde(16);
    CHECK(run(*ode, kZ0, 0.04) == run(*ode, kZ0, 0.04));
    problems::Laplace2D::Options lo;
    lo.M = 16;
    const auto lap = makeProblem(problems::Laplace2D(lo));
    CHECK(run(*lap, {0.5, 1.0, 0.25}, 0.02) == run(*lap, {0.5, 1.0, 0.25}, 0.02));
}
