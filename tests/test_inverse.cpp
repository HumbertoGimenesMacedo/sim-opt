// Noisy data and regularization: portable Gaussian samples, the data hooks of every problem
// (setData, predictions), the Tikhonov wrapper (gradient by the Taylor test, objective, certified
// gamma still keeping H.12), the discrepancy stop and Morozov's choice of alpha (configuration:
// test_app.cpp).
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <limits>

#include <sstream>
#include <string>
#include "gallery.hpp"
#include "simopt/core/rng.hpp"
#include "simopt/inverse.hpp"
#include "simopt/oracle/artea.hpp"
#include "simopt/oracle/certified_gamma.hpp"
#include "simopt/problems/laplace2d.hpp"
#include "simopt/problems/second_order_ode.hpp"
#include "simopt/tools.hpp"

using namespace simopt;
using namespace simopt::gallery;
using Catch::Approx;

namespace {

Reaction smallReaction() {
    Reaction::Options o;
    o.M = 63;
    return Reaction(o);
}

Vec zTrue(const problems::Problem& p) {
    for (const auto& [k, v] : p.describe())
        if (k == "z_true") {  // "[a,b,...]"
            std::string t = v;
            for (char& c : t)
                if (c == '[' || c == ']' || c == ',') c = ' ';
            std::istringstream in(t);
            Vec z;
            for (double x; in >> x;) z.push_back(x);
            return z;
        }
    return {};
}

/// the problem's own predictions agree with the generic ones (stateField at measurements().index)
void checkPredictions(const problems::Problem& p, const Vec& z) {
    INFO(p.name());
    auto ws = p.makeWorkspace();
    REQUIRE(p.solveExact(z, *ws));
    Vec own, generic;
    p.predictions(*ws, own);
    p.problems::Problem::predictions(*ws, generic);
    REQUIRE(own.size() == p.measurements().target.size());
    REQUIRE(own.size() == generic.size());
    for (std::size_t i = 0; i < own.size(); ++i) CHECK(own[i] == generic[i]);
}

}  // namespace

TEST_CASE("Gaussian samples are reproducible and standard normal", "[inverse]") {
    const auto a = gaussianSamples(20001, 7), b = gaussianSamples(20001, 7), c = gaussianSamples(20001, 8);
    CHECK(a == b);
    CHECK(a != c);
    double m = 0.0, v = 0.0;
    for (double x : a) m += x;
    m /= static_cast<double>(a.size());
    for (double x : a) v += (x - m) * (x - m);
    v /= static_cast<double>(a.size() - 1);
    CHECK(std::abs(m) < 0.03);
    CHECK(std::abs(v - 1.0) < 0.05);
}

TEST_CASE("every problem predicts its data and can replace it", "[inverse]") {
    std::vector<std::pair<std::shared_ptr<problems::Problem>, Vec>> all;
    all.emplace_back(makeProblem(Beam(Beam::Options{.M = 63})), Vec{});
    all.emplace_back(makeProblem(HeatSource(HeatSource::Options{.N = 23, .sensors = 5})), Vec{});
    all.emplace_back(makeProblem(Plume(Plume::Options{.N = 23, .sensors = 5})), Vec{});
    all.emplace_back(makeProblem(Conductivity(Conductivity::Options{.N = 48})), Vec{});
    all.emplace_back(makeProblem(smallReaction()), Vec{});
    all.emplace_back(makeProblem(OdeExperiments(OdeExperiments::Options{.M = 63})), Vec{});
    for (auto& [p, z] : all) {
        z = zTrue(*p);
        REQUIRE(z.size() == p->designDim());
        checkPredictions(*p, z);
        // noise-free data come from the same discretization: zero residual at z_true
        const Vec clean = p->measurements().target;
        double scale = 0.0;
        for (double d : clean) scale = std::max(scale, std::abs(d));
        CHECK(dataResidual(*p, z) <= 1e-10 * scale * std::sqrt(static_cast<double>(clean.size())));
        // noisy data: the residual at z_true is the noise norm
        const NoisyData n = addNoise(*p, 0.01, 3);
        CHECK(p->measurements().target == n.noisy);
        CHECK(n.delta > 0.0);
        CHECK(dataResidual(*p, z) == Approx(n.delta).epsilon(1e-8));
        CHECK_FALSE(p->setData(Vec(clean.size() + 1, 0.0)));
    }
    problems::SecondOrderOde::Options oo;
    oo.M = 32;
    auto ode = makeProblem(problems::SecondOrderOde(oo));
    checkPredictions(*ode, {1.5, 2.0, -7.0, 0.2, -0.4, 0.1, 1.0, -0.2});
    problems::Laplace2D::Options lo;
    lo.M = 16;
    auto lap = makeProblem(problems::Laplace2D(lo));
    checkPredictions(*lap, Vec(lap->designDim(), 0.3));
    for (auto* p : {ode.get(), lap.get()}) {
        const NoisyData n = addNoise(*p, 0.02, 5);
        CHECK(p->measurements().target == n.noisy);
    }
    // a view of an object owned elsewhere is not changed through the engine
    const Reaction r = smallReaction();
    auto view = problemRef(r);
    CHECK_FALSE(const_cast<problems::Problem&>(*view).setData(r.measurements().target));
}

TEST_CASE("the Tikhonov term: objective, gradient by the Taylor test, step and description", "[inverse]") {
    auto inner = makeProblem(smallReaction());
    const Vec z = {0.2, 0.5, 0.1, 0.0, 0.3, 0.6, 0.2};
    for (auto op :
         {problems::TikhonovOptions::Operator::Identity, problems::TikhonovOptions::Operator::FirstDifference}) {
        problems::TikhonovOptions t;
        t.alpha = 0.3;
        t.op = op;
        t.prior = {0.1, -0.2, 0.0, 0.4, 0.1, 0.0, -0.3};
        const auto p = problems::tikhonov(inner, t);
        const auto& tk = static_cast<const problems::Tikhonov&>(*p);
        double expect = 0.0;
        if (op == problems::TikhonovOptions::Operator::Identity)
            for (std::size_t i = 0; i < z.size(); ++i) expect += (z[i] - t.prior[i]) * (z[i] - t.prior[i]);
        else
            for (std::size_t i = 0; i + 1 < z.size(); ++i) {
                const double d = (z[i + 1] - t.prior[i + 1]) - (z[i] - t.prior[i]);
                expect += d * d;
            }
        CHECK(tk.penalty(z) == Approx(t.alpha * expect).epsilon(1e-14));
        const auto ri = oracle::referenceGradient(*inner, z);
        const auto rp = oracle::referenceGradient(*p, z);
        CHECK(rp.objective == Approx(ri.objective + tk.penalty(z)).epsilon(1e-13));
        const TaylorTest tt = taylorTest(*p, z);
        INFO("order " << tt.order);
        CHECK(tt.passed);
        CHECK(checkGradient(*p, z).relativeError < 1e-6);
        CHECK(p->providesExactSolve());
        CHECK(p->providesErrorConstants());
        bool described = false;
        for (const auto& [k, v] : p->describe()) described |= k == "tikhonov_alpha";
        CHECK(described);
    }
    CHECK_THROWS(problems::tikhonov(inner, {.alpha = -1.0}));
    CHECK_THROWS(problems::tikhonov(inner, {.alpha = 1.0, .prior = Vec(3, 0.0)}));
}

TEST_CASE("certified gamma keeps H.12 on a regularized problem", "[inverse]") {
    auto inner = makeProblem(smallReaction());
    addNoise(*inner, 0.01, 2);
    const auto p =
        problems::tikhonov(inner, {.alpha = 1e-3, .op = problems::TikhonovOptions::Operator::FirstDifference});
    oracle::CertifiedGamma::Options co;
    co.safety = 1.0 - 1e-9;
    auto ctlr = std::make_unique<oracle::CertifiedGamma>(*p, co);
    const oracle::CertifiedGamma* cg = ctlr.get();
    oracle::ArteaOracle o(*p, std::move(ctlr), oracle::ArteaParams{});
    const double zeta = 0.05;
    Vec z(p->designDim(), 0.0);
    double gPrev = std::numeric_limits<double>::quiet_NaN(), worst = 0.0;
    for (int k = 0; k < 120; ++k) {
        const auto r = o.evaluate({z, k, gPrev, zeta});
        REQUIRE(r.ok);
        REQUIRE(r.certified);
        const auto ref = oracle::referenceGradient(*p, z);
        REQUIRE(ref.direct);
        worst = std::max(worst, norm2(r.grad - ref.grad) / ref.gradNorm);
        const double gn = norm2(r.grad);
        for (std::size_t i = 0; i < z.size(); ++i) z[i] -= 0.01 * r.grad[i] / gn;
        gPrev = r.gradNorm;
    }
    INFO("worst " << worst);
    CHECK(worst <= zeta);
    CHECK(cg->gradientBoundMisses() == 0);
}

TEST_CASE("the discrepancy stop and Morozov's choice of alpha", "[inverse]") {
    auto p = makeProblem(smallReaction());
    const NoisyData n = addNoise(*p, 0.01, 1);
    const Vec z0(p->designDim(), 0.0);

    // without regularization the minimizer fits the noise: residual below delta
    const Result plain = minimize(std::shared_ptr<const problems::Problem>(p), z0);
    REQUIRE(plain.converged());
    CHECK(dataResidual(*p, plain.z()) < n.delta);

    // early stopping at tau delta
    Options early;
    early.stop.discrepancy = 1.1 * n.delta;
    const Result es = minimize(std::shared_ptr<const problems::Problem>(p), z0, early);
    CHECK(es.summary.reason == StopReason::Discrepancy);
    CHECK(es.converged());
    CHECK(es.summary.iterations < plain.summary.iterations);
    CHECK(es.summary.dataResidual <= 1.1 * n.delta);
    CHECK(dataResidual(*p, es.z()) == Approx(es.summary.dataResidual).epsilon(1e-3));
    CHECK(std::isnan(plain.summary.dataResidual));

    // Tikhonov with the largest alpha of the sequence whose minimizer fits the data to tau delta
    DiscrepancyOptions d;
    d.delta = n.delta;
    d.alpha0 = 1e-1;
    const DiscrepancyResult dr = discrepancyPrinciple(p, z0, d);
    REQUIRE(dr.found);
    REQUIRE(dr.chosen == static_cast<int>(dr.path.size()) - 1);
    CHECK(dr.step().residual <= 1.1 * n.delta);
    for (std::size_t j = 0; j + 1 < dr.path.size(); ++j) {
        CHECK(dr.path[j].residual > 1.1 * n.delta);
        CHECK(dr.path[j + 1].alpha == Approx(0.5 * dr.path[j].alpha));
        CHECK(dr.path[j + 1].start == dr.path[j].result.z());  // continuation
    }
    CHECK(dr.target == Approx(1.1 * n.delta));
    CHECK_THROWS(discrepancyPrinciple(p, z0, DiscrepancyOptions{}));
}
