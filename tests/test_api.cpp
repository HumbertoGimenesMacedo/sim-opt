// The public API on a problem written from scratch (toy_problem.hpp): the ReducedProblem contract,
// minimize() with every option family, callbacks, and the checking tools.
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <cmath>

#include "simopt/minimize.hpp"
#include "simopt/tools.hpp"
#include "toy_problem.hpp"

using namespace simopt;
using Catch::Approx;

namespace {

const Vec kZRef = {1.0, -2.0, 3.0};
const Vec kZ0 = {0.0, 0.0, 0.0};

double distance(const Vec& a, const Vec& b) { return norm2(a - b) / norm2(b); }

Options tight(Options o) {
    o.stop.gradTol = 1e-9;
    o.stop.maxIters = 200000;
    // Obs. 4.3 floors below the tolerances needed at ||g~|| = 1e-9 (the default, 1e-9, suits
    // residuals of order one at the stopping point, as in the thesis problems)
    o.oracle.artea.floorR = o.oracle.artea.floorPsi = 1e-12;
    return o;
}

}  // namespace

static_assert(ReducedProblem<toy::Helmholtz1D>);
static_assert(ReducedProblem<toy::Bare>);
static_assert(!ReducedProblem<int>);

TEST_CASE("API: optional members are detected at compile time", "[api]") {
    const auto full = makeProblem(toy::Helmholtz1D());
    const auto bare = makeProblem(toy::Bare());
    CHECK(full->name() == "toy_helmholtz");
    CHECK(bare->name() == "custom");
    CHECK(full->providesErrorConstants());
    CHECK_FALSE(bare->providesErrorConstants());
    CHECK(full->constantHessian());
    CHECK_FALSE(bare->constantHessian());
    CHECK(full->stateDim() == 15);
    CHECK(bare->stateDim() == 0);
    CHECK(full->stateField(*full->makeWorkspace()).rows == 15);
    CHECK(bare->stateField(*bare->makeWorkspace()).values.empty());
    CHECK_FALSE(bare->suggestedStep().has_value());
}

TEST_CASE("API: adjoint gradient of the user problem matches finite differences", "[api][tools]") {
    const toy::Helmholtz1D p;
    CHECK(checkGradient(p, {0.3, 0.1, -0.7}).relativeError < 1e-6);
    const auto ref = referenceGradient(p, kZRef);
    CHECK(ref.ok);
    CHECK(ref.gradNorm < 1e-9);  // z_ref generated the data
}

TEST_CASE("API: default options (IBFGS, certified gamma, theory step) recover z_ref", "[api]") {
    const toy::Helmholtz1D p;
    Minimizer m(p, tight(Options{}));
    const Result r = m.run(kZ0);
    CHECK(r.converged());
    CHECK(distance(r.z(), kZRef) < 1e-4);
    CHECK(r.oracle == "artea");
    CHECK(r.gamma.find("certified") != std::string::npos);
    CHECK(m.step().theta == 0.99);  // constant Hessian: exact L, no re-estimates
    CHECK_FALSE(m.step().adapt);
    CHECK(r.summary.uncertified == 0);
}

TEST_CASE("API: without error constants, auto gamma calibrates", "[api]") {
    const toy::Bare p;
    const Result r = minimize(p, kZ0, tight(Options{}));
    CHECK(r.converged());
    CHECK(r.gamma.find("calibrated") != std::string::npos);
    CHECK(distance(r.z(), kZRef) < 1e-3);
}

TEST_CASE("API: GD and IGD presets converge", "[api]") {
    const toy::Helmholtz1D p;
    for (const Options& o : {Options::gd(), Options::igd()}) {
        const Result r = minimize(p, kZ0, tight(o));
        CHECK(r.converged());
        CHECK(distance(r.z(), kZRef) < 1e-3);
        CHECK(r.direction.find("steepest_descent") != std::string::npos);
    }
    CHECK(minimize(p, kZ0, tight(Options::gd())).oracle == "fixed_tolerance");
}

TEST_CASE("API: constant and diminishing steps", "[api][step]") {
    const toy::Helmholtz1D p;
    const StepBound b = admissibleStep(p, kZ0, Options::igd());
    REQUIRE(b.tMax > 0);
    SECTION("constant step below the H.13 bound converges, without warnings") {
        Options o = tight(Options::igd());
        o.step.kind = StepOptions::Kind::Constant;
        o.step.t = 0.5 * b.tMax;
        o.step.checkAdmissible = true;
        const Result r = minimize(p, kZ0, o);
        CHECK(r.converged());
        CHECK(r.warnings.empty());
        CHECK(r.summary.stepInitial == o.step.t);
        CHECK(r.summary.stepFinal == o.step.t);
    }
    SECTION("diminishing step t/(k+b) decreases F and follows 1/(k+b)") {
        Options o = Options::igd();
        o.step.kind = StepOptions::Kind::Diminishing;
        o.step.b = 100.0;
        o.step.t = 0.9 * b.tMax * o.step.b;  // t_0 = 0.9 t_max, then O(1/k) (Sec. 6.2.2)
        o.stop.maxIters = 2000;
        double f0 = 0.0, fLast = 0.0;
        const Result r = minimize(p, kZ0, o, [&](const IterationEvent& e) {
            if (e.k == 0) f0 = e.objective;
            fLast = e.objective;
            return true;
        });
        CHECK(r.summary.reason == StopReason::MaxIterations);
        CHECK(fLast < 0.5 * f0);
        CHECK(r.summary.stepInitial == Approx(0.9 * b.tMax));
        CHECK(r.summary.stepFinal == Approx(o.step.t / (r.summary.iterations - 1 + o.step.b)));
    }
    SECTION("a constant step above the bound is reported") {
        Options o = Options::igd();
        o.step.kind = StepOptions::Kind::Constant;
        o.step.t = 3.0 * b.tMax;
        o.step.checkAdmissible = true;
        o.stop.maxIters = 5;
        const Result r = minimize(p, kZ0, o);
        REQUIRE(r.warnings.size() == 1);
        CHECK(r.warnings[0].find("H.13") != std::string::npos);
    }
    SECTION("t = auto needs suggestedStep()") {
        Options o = Options::igd();
        o.step.kind = StepOptions::Kind::Constant;
        CHECK_THROWS_AS((Minimizer(p, o)), ConfigError);
    }
}

TEST_CASE("API: curvature of the user problem", "[api][tools]") {
    const auto c = estimateCurvature(toy::Helmholtz1D(), kZ0);
    INFO("L = " << c.lipschitz << ", condition = " << c.condition);
    CHECK(c.lipschitz > 0);
    CHECK(c.condition > 1);
    CHECK(c.condition < 100);  // sine basis: well conditioned
}

TEST_CASE("API: a callback can stop the run", "[api]") {
    const toy::Helmholtz1D p;
    int calls = 0;
    const Result r = minimize(p, kZ0, Options{}, [&](const IterationEvent& e) {
        ++calls;
        CHECK(e.z != nullptr);
        CHECK(std::isfinite(e.objective));
        return e.k < 5;
    });
    CHECK(r.summary.reason == StopReason::UserRequested);
    CHECK(r.summary.iterations == 6);
    CHECK(calls == 6);
    CHECK_FALSE(r.converged());
}

TEST_CASE("API: custom direction and custom gamma", "[api]") {
    const toy::Helmholtz1D p;
    Options o = tight(Options{});
    o.direction.kind = DirectionOptions::Kind::Custom;
    o.direction.custom = [](std::size_t) { return std::make_unique<optim::SteepestDescent>(); };
    o.direction.h8 = optim::H8Params{1.0, 1.0};
    o.oracle.gamma.kind = GammaOptions::Kind::Custom;
    o.oracle.gamma.custom = [](const problems::Problem&) { return std::make_unique<oracle::FixedGamma>(1e-3, 1e-3); };
    CHECK_THROWS_AS((Minimizer(p, o)), ConfigError);  // theory step: zeta unknown for a custom gamma
    o.step.zeta = 0.1;
    const Result r = minimize(p, kZ0, o);
    CHECK(r.converged());
    CHECK(r.gamma == "fixed(0.001,0.001)");
}

TEST_CASE("API: a solver that reports no work is charged its iterations", "[api][oracle]") {
    const toy::Helmholtz1D p(15, kZRef, /*reportWork=*/false);
    Minimizer m(p, tight(Options{}));
    const Result r = m.run(kZ0);
    CHECK(r.converged());
    const auto* cg = dynamic_cast<const oracle::CertifiedGamma*>(m.controller());
    REQUIRE(cg != nullptr);
    CHECK(std::isfinite(cg->weightR()));
    CHECK(cg->weightR() > 0.0);
}

/// Reports only what the contract requires: the final residual.
struct OnlyResidual {
    using State = toy::Helmholtz1D::State;
    toy::Helmholtz1D p;
    mutable bool sane = true;
    std::size_t designDim() const { return p.designDim(); }
    State makeState() const { return p.makeState(); }
    SolveReport solveState(const Vec& z, const SolveControl& c, State& s) const {
        sane = sane && c.tol > 0.0;  // false for NaN
        return bare(p.solveState(z, c, s));
    }
    SolveReport solveAdjoint(const Vec& z, const SolveControl& c, State& s) const {
        sane = sane && c.tol > 0.0;
        return bare(p.solveAdjoint(z, c, s));
    }
    double objective(const Vec& z, const State& s) const { return p.objective(z, s); }
    void gradient(const Vec& z, const State& s, Vec& g) const { p.gradient(z, s, g); }
    static SolveReport bare(const SolveReport& r) {
        SolveReport b;
        b.residual = r.residual;
        b.status = r.status;
        return b;
    }
};

TEST_CASE("API: calibration asks a solver that reports only its residual for finite tolerances", "[api][oracle]") {
    const OnlyResidual p{toy::Helmholtz1D()};
    const Result r = minimize(p, Vec(3, 0.0));
    CHECK(r.converged());
    CHECK(p.sane);
    CHECK(r.z()[1] == Approx(-2.0).margin(1e-4));
}

TEST_CASE("API: interrupt abandons a run by throwing", "[api]") {
    Options opt;
    opt.stop.gradTol = 1e-300;  // never converges
    opt.stop.interrupt = [] { throw std::runtime_error("interrupted"); };
    CHECK_THROWS_AS(minimize(toy::Helmholtz1D(), Vec(3, 0.0), opt), std::runtime_error);
}

TEST_CASE("API: a Minimizer runs once", "[api]") {
    const toy::Helmholtz1D p;
    Options o;
    o.stop.maxIters = 3;
    Minimizer m(p, o);
    m.run(kZ0);
    CHECK_THROWS_AS(m.run(kZ0), ConfigError);
    CHECK_THROWS_AS((Minimizer(p, o).run({1.0})), ConfigError);
}
