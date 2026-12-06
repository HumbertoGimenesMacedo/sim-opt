// The gallery problems: adjoint gradients against finite differences, and recovery of the true
// parameters from noise-free data with the default method (IBFGS + ARTEA), on small grids: the
// minimizer is unique (noise-free data, identifiable designs), so z must reach z_true to ~1e-6.
#include <catch2/catch_test_macros.hpp>
#include <cmath>

#include "gallery.hpp"
#include "simopt/minimize.hpp"
#include "simopt/tools.hpp"

using namespace simopt;
using namespace simopt::gallery;

namespace {

double maxDiff(const Vec& a, const Vec& b) {
    double m = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) m = std::max(m, std::abs(a[i] - b[i]));
    return m;
}

template <class P>
void checkProblem(const P& p, const Vec& zTrue, const Vec& z0, const Vec& probe, double tol, double floor = 1e-12) {
    const auto chk = checkGradient(p, probe);
    INFO(p.name() << ": adjoint vs finite differences " << chk.relativeError);
    CHECK(chk.relativeError < 1e-6);

    // the configuration of configs/gallery: gradient tolerance 1e-9, ARTEA floors 1e-12 (so that the
    // floors do not limit the accuracy of the gradient near the solution), or ten times the rounding
    // level of the residual where that is higher
    Options opt;
    opt.oracle.artea.floorR = opt.oracle.artea.floorPsi = floor;
    opt.stop.gradTol = 1e-9;
    opt.stop.maxIters = 200000;
    const Result r = minimize(p, z0, opt);
    INFO(p.name() << ": " << instrument::toString(r.summary.reason) << " after " << r.summary.iterations
                  << " iterations, |z - z_true| = " << maxDiff(r.z(), zTrue));
    CHECK(r.converged());
    CHECK(maxDiff(r.z(), zTrue) < tol);
}

}  // namespace

TEST_CASE("gallery: beam", "[gallery]") {
    Beam::Options o;
    o.M = 63;
    const Beam p(o);
    REQUIRE(p.errorConstants(o.zTrue).has_value());
    checkProblem(p, o.zTrue, Vec(o.zTrue.size(), 1.0), Vec{1.1, 0.8, 1.5, 1.2, 0.9, 1.3}, 1e-6);
}

TEST_CASE("gallery: heat source", "[gallery]") {
    HeatSource::Options o;
    o.N = 31;
    o.sensors = 7;
    const HeatSource p(o);
    checkProblem(p, o.zTrue, {std::log(0.2), 0.5, 0.5, std::log(0.15)}, {std::log(0.3), 0.55, 0.4, std::log(0.1)}, 1e-6,
                 1e-11);
}

TEST_CASE("gallery: plume", "[gallery]") {
    Plume::Options o;
    o.N = 31;
    o.sensors = 6;
    const Plume p(o);
    checkProblem(p, o.zTrue, Vec(o.zTrue.size(), 0.0), Vec{0.5, 1.0, -0.5, 0.2, 0.7, 0.1}, 1e-6);
}

TEST_CASE("gallery: conductivity", "[gallery]") {
    Conductivity::Options o;
    o.N = 64;
    const Conductivity p(o);
    checkProblem(p, o.zTrue, Vec(o.zTrue.size(), 0.0), Vec{0.1, 0.3, 0.2, -0.1, 0.0}, 1e-6);
}

TEST_CASE("gallery: reaction", "[gallery]") {
    Reaction::Options o;
    o.M = 63;
    const Reaction p(o);
    checkProblem(p, o.zTrue, Vec(o.zTrue.size(), 0.0), Vec{0.2, 0.5, 0.1, 0.0, 0.3, 0.6, 0.2}, 1e-6);
}

// The ODE of the thesis with the leading coefficient fixed, a Legendre source and three experiments:
// unique minimizer, condition number ~4e2 (the thesis form with one experiment: ~1e11)
TEST_CASE("gallery: ode with three experiments", "[gallery]") {
    OdeExperiments::Options o;
    o.M = 63;
    const OdeExperiments p(o);
    checkProblem(p, o.zTrue, Vec(o.zTrue.size(), 0.0), Vec{-1.0, -2.0, 1.0, 1.0, 1.0}, 1e-6);
}
