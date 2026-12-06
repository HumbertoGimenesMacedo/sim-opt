// The gallery problems and the thesis problems against their exact gradients: the direct solvers
// (Problem::solveExact) agree with the iterative solvers, the adjoint gradient passes the Taylor
// test (second order of the remainder) and a wrong one fails it, the error constants of the
// operator-design problems bound the gradient error for any residuals, and the certified gamma keeps
// H.12 at every iteration, measured against the exact gradient from the direct solver.
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <limits>

#include "gallery.hpp"
#include "simopt/oracle/artea.hpp"
#include "simopt/oracle/certified_gamma.hpp"
#include "simopt/problems/laplace2d.hpp"
#include "simopt/problems/second_order_ode.hpp"
#include "simopt/tools.hpp"

using namespace simopt;
using namespace simopt::gallery;

namespace {

Reaction smallReaction() {
    Reaction::Options o;
    o.M = 63;
    return Reaction(o);
}
Conductivity smallConductivity() {
    Conductivity::Options o;
    o.N = 48;
    return Conductivity(o);
}
OdeExperiments smallOde() {
    OdeExperiments::Options o;
    o.M = 63;
    return OdeExperiments(o);
}
Beam smallBeam() {
    Beam::Options o;
    o.M = 63;
    return Beam(o);
}
HeatSource smallHeat() {
    HeatSource::Options o;
    o.N = 23;
    o.sensors = 5;
    return HeatSource(o);
}
Plume smallPlume() {
    Plume::Options o;
    o.N = 23;
    o.sensors = 5;
    return Plume(o);
}

const Vec kReactionZ = {0.2, 0.5, 0.1, 0.0, 0.3, 0.6, 0.2};
const Vec kConductivityZ = {0.1, 0.3, 0.2, -0.1, 0.0};
const Vec kOdeZ = {-1.0, -2.0, 1.0, 1.0, 1.0};

/// direct and iterative reference gradients agree; the Taylor test passes
void checkExact(const problems::Problem& p, const Vec& z) {
    INFO(p.name());
    REQUIRE(p.providesExactSolve());
    const auto direct = oracle::referenceGradient(p, z, 1e-12);
    REQUIRE(direct.direct);
    REQUIRE(direct.ok);
    // the iterative reference, forced by a view without the direct solver
    struct Iterative final : problems::Problem {
        explicit Iterative(const problems::Problem& q) : q(q) {}
        const problems::Problem& q;
        std::string name() const override { return q.name(); }
        std::size_t designDim() const override { return q.designDim(); }
        std::size_t stateDim() const override { return q.stateDim(); }
        std::unique_ptr<problems::Workspace> makeWorkspace() const override { return q.makeWorkspace(); }
        SolveReport solveState(const Vec& zz, const SolveControl& c, problems::Workspace& w) const override {
            return q.solveState(zz, c, w);
        }
        SolveReport solveAdjoint(const Vec& zz, const SolveControl& c, problems::Workspace& w) const override {
            return q.solveAdjoint(zz, c, w);
        }
        void reducedGradient(const Vec& zz, const problems::Workspace& w, Vec& g) const override {
            q.reducedGradient(zz, w, g);
        }
        double objective(const Vec& zz, const problems::Workspace& w) const override { return q.objective(zz, w); }
        void resetWarmStart(problems::Workspace& w, Equation eq) const override { q.resetWarmStart(w, eq); }
        Field stateField(const problems::Workspace& w) const override { return q.stateField(w); }
        Measurements measurements() const override { return q.measurements(); }
        std::vector<std::pair<std::string, std::string>> describe() const override { return q.describe(); }
    } it(p);
    const auto iter = oracle::referenceGradient(it, z, 1e-12);
    REQUIRE_FALSE(iter.direct);
    INFO("direct |g| " << direct.gradNorm << ", iterative |g| " << iter.gradNorm);
    CHECK(norm2(direct.grad - iter.grad) <= 1e-6 * direct.gradNorm);
    CHECK(std::abs(direct.objective - iter.objective) <= 1e-8 * std::abs(direct.objective) + 1e-14);

    const TaylorTest t = taylorTest(p, z);
    INFO("Taylor order " << t.order);
    CHECK(t.direct);
    CHECK(t.passed);
}

/// A problem whose gradient is wrong by 1 % of its norm in its first component.
template <class P>
struct WrongGradient {
    using State = typename P::State;
    P p;
    std::size_t designDim() const { return p.designDim(); }
    State makeState() const { return p.makeState(); }
    SolveReport solveState(const Vec& z, const SolveControl& c, State& s) const { return p.solveState(z, c, s); }
    SolveReport solveAdjoint(const Vec& z, const SolveControl& c, State& s) const { return p.solveAdjoint(z, c, s); }
    double objective(const Vec& z, const State& s) const { return p.objective(z, s); }
    bool solveExact(const Vec& z, State& s) const { return p.solveExact(z, s); }
    void gradient(const Vec& z, const State& s, Vec& g) const {
        p.gradient(z, s, g);
        g[0] += 0.01 * norm2(g);
    }
};

/// ||g~ - grad F|| <= D_R ||R|| + D_psi ||r|| + q ||R|| (s ||R|| + ||r||) for solves stopped at any
/// tolerance, from cold and warm starts
void checkBound(const problems::Problem& p, const Vec& z, const Vec& zOther, const problems::ErrorConstants& c) {
    INFO(p.name());
    const auto ref = oracle::referenceGradient(p, z, 1e-12);
    REQUIRE(ref.direct);
    CHECK(std::abs(c.gradNorm - ref.gradNorm) <= 1e-8 * ref.gradNorm);
    for (double tR : {1e-1, 1e-3, 1e-6, 1e-10})
        for (double tP : {1e-1, 1e-3, 1e-6, 1e-10})
            for (bool warm : {false, true}) {
                auto ws = p.makeWorkspace();
                SolveControl ctl;
                if (warm) {
                    ctl.tol = 1e-10;
                    p.solveState(zOther, ctl, *ws);
                    p.solveAdjoint(zOther, ctl, *ws);
                }
                ctl.tol = tR;
                const auto rs = p.solveState(z, ctl, *ws);
                ctl.tol = tP;
                const auto ra = p.solveAdjoint(z, ctl, *ws);
                Vec g;
                p.reducedGradient(z, *ws, g);
                const double R = rs.residual, r = ra.residual;
                const double bound = c.state * R + c.adjoint * r + c.quadratic * R * (c.stateGain * R + r);
                INFO("tolR " << tR << " tolPsi " << tP << " warm " << warm);
                CHECK(norm2(g - ref.grad) <= bound * (1 + 1e-9) + 1e-13 * ref.gradNorm);
            }
}

/// Descent with the certified gamma: every gradient is certified and within zeta of the exact one.
void checkCertified(const problems::Problem& p, Vec z, int iters, double step) {
    INFO(p.name());
    oracle::CertifiedGamma::Options co;
    co.safety = 1.0 - 1e-9;
    auto ctlr = std::make_unique<oracle::CertifiedGamma>(p, co);
    const oracle::CertifiedGamma* cg = ctlr.get();
    oracle::ArteaOracle o(p, std::move(ctlr), oracle::ArteaParams{});
    const double zeta = 0.05;
    double gPrev = std::numeric_limits<double>::quiet_NaN(), worst = 0.0;
    int certified = 0, direct = 0;
    for (int k = 0; k < iters; ++k) {
        const auto r = o.evaluate({z, k, gPrev, zeta});
        REQUIRE(r.ok);
        if (r.certified) {
            ++certified;
            const auto ref = oracle::referenceGradient(p, z);
            direct += ref.direct;
            worst = std::max(worst, norm2(r.grad - ref.grad) / ref.gradNorm);
        }
        const double gn = norm2(r.grad);
        for (std::size_t i = 0; i < z.size(); ++i) z[i] -= step * r.grad[i] / gn;
        gPrev = r.gradNorm;
    }
    INFO("worst relative error " << worst << ", recomputations " << cg->recomputations());
    CHECK(certified == iters);
    CHECK(direct == certified);
    CHECK(worst <= zeta);
    CHECK(cg->gradientBoundMisses() == 0);
}

}  // namespace

TEST_CASE("exact solvers agree with the iterative ones and the Taylor test passes", "[gallery][exact]") {
    checkExact(*makeProblem(smallBeam()), {1.1, 0.8, 1.5, 1.2, 0.9, 1.3});
    checkExact(*makeProblem(smallHeat()), {std::log(0.3), 0.55, 0.4, std::log(0.1)});
    checkExact(*makeProblem(smallPlume()), {0.5, 1.0, -0.5, 0.2, 0.7, 0.1});
    checkExact(*makeProblem(smallConductivity()), kConductivityZ);
    checkExact(*makeProblem(smallReaction()), kReactionZ);
    checkExact(*makeProblem(smallOde()), kOdeZ);
    problems::SecondOrderOde::Options oo;
    oo.M = 32;
    checkExact(*makeProblem(problems::SecondOrderOde(oo)), {1.5, 2.0, -7.0, 0.2, -0.4, 0.1, 1.0, -0.2});
    problems::Laplace2D::Options lo;
    lo.M = 16;
    const problems::Laplace2D lap(lo);
    checkExact(*makeProblem(lap), Vec(lap.designDim(), 0.3));
}

TEST_CASE("the Taylor test rejects a wrong gradient", "[gallery][exact]") {
    const TaylorTest t = taylorTest(WrongGradient<Reaction>{smallReaction()}, kReactionZ);
    INFO("order " << t.order);
    CHECK_FALSE(t.passed);
    CHECK(t.order < 1.3);
}

TEST_CASE("operator-design error constants bound the gradient error for any residuals", "[gallery][theory]") {
    {
        const auto p = makeProblem(smallReaction());
        const auto c = p->errorConstants(kReactionZ);
        REQUIRE(c.has_value());
        checkBound(*p, kReactionZ, Vec(kReactionZ.size(), 0.0), *c);
    }
    {
        const auto p = makeProblem(smallConductivity());
        const auto c = p->errorConstants(kConductivityZ);
        REQUIRE(c.has_value());
        checkBound(*p, kConductivityZ, Vec(kConductivityZ.size(), 0.0), *c);
    }
    {
        const auto p = makeProblem(smallOde());
        const auto c = p->errorConstants(kOdeZ);
        REQUIRE(c.has_value());
        checkBound(*p, kOdeZ, {-3.0, -4.0, 3.0, 3.0, 1.0}, *c);
    }
}

TEST_CASE("ode_experiments: perturbation bounds hold near the anchor", "[gallery][theory]") {
    const auto p = makeProblem(smallOde());
    const auto c = p->errorConstants(kOdeZ);
    REQUIRE(c.has_value());
    REQUIRE(c->near);
    const auto same = c->near(kOdeZ);
    REQUIRE(same.has_value());
    CHECK(std::abs(same->state - c->state) <= 1e-12 * c->state);
    CHECK(std::abs(same->quadratic - c->quadratic) <= 1e-12 * c->quadratic);
    const Vec dir = {0.3, -1.0, 0.7, 0.5, -0.8};
    for (double eps : {1e-5, 1e-4, 1e-3, 1e-2}) {
        Vec z = kOdeZ;
        for (std::size_t i = 0; i < z.size(); ++i) z[i] += eps * dir[i];
        const auto b = c->near(z);
        if (!b) continue;  // outside the region where the bounds hold
        const auto exact = p->errorConstants(z);
        CHECK(b->quadratic >= exact->quadratic * (1 - 1e-9));
        CHECK(b->stateGain >= exact->stateGain * (1 - 1e-9));
        checkBound(*p, z, kOdeZ, *b);
    }
    Vec far = kOdeZ;
    far[0] = 3.0;  // a large move: the bounds must refuse rather than extrapolate
    CHECK_FALSE(c->near(far).has_value());
}

TEST_CASE("certified gamma: H.12 at every iteration against the exact gradient", "[gallery][theory]") {
    checkCertified(*makeProblem(smallReaction()), Vec(kReactionZ.size(), 0.0), 150, 0.01);
    checkCertified(*makeProblem(smallConductivity()), Vec(kConductivityZ.size(), 0.0), 150, 0.01);
    checkCertified(*makeProblem(smallOde()), Vec(kOdeZ.size(), 0.0), 150, 0.02);
}
