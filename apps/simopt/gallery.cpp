// Registers the gallery problems (examples/gallery) as problem types of the command line:
//   simopt run - --set problem.type=beam
#include "gallery.hpp"

#include "simopt/app/config.hpp"

namespace simopt::app {

namespace {

template <class P>
std::shared_ptr<problems::Problem> own(P p) {
    return makeProblem(std::move(p));
}

Vec zeros(std::size_t n) { return Vec(n, 0.0); }
Vec ones(std::size_t n) { return Vec(n, 1.0); }

}  // namespace

void registerGallery() {
    using namespace simopt::gallery;
    {
        const Beam::Options d;
        registerProblem({"beam",
                         {{"M", d.M}, {"sensors", d.sensors}, {"end_moment", d.endMoment}, {"z_true", d.zTrue}},
                         ones(d.zTrue.size()),  // undamaged
                         [](const json& s) {
                             return own(Beam({s.at("M").get<int>(), s.at("sensors").get<int>(),
                                              s.at("end_moment").get<double>(), s.at("z_true").get<Vec>()}));
                         },
                         true});
    }
    {
        const HeatSource::Options d;
        registerProblem(
            {"heat_source",
             {{"N", d.N}, {"sensors", d.sensors}, {"z_true", d.zTrue}},
             {std::log(0.2), 0.5, 0.5, std::log(0.15)},
             [](const json& s) {
                 return own(HeatSource({s.at("N").get<int>(), s.at("sensors").get<int>(), s.at("z_true").get<Vec>()}));
             },
             true});
    }
    {
        const Plume::Options d;
        registerProblem({"plume",
                         {{"N", d.N},
                          {"eps", d.eps},
                          {"wind", {d.wx, d.wy}},
                          {"width", d.width},
                          {"sensors", d.sensors},
                          {"z_true", d.zTrue},
                          {"restart", d.restart}},
                         zeros(d.zTrue.size()),
                         [](const json& s) {
                             Plume::Options o;
                             o.N = s.at("N").get<int>();
                             o.eps = s.at("eps").get<double>();
                             o.wx = s.at("wind").at(0).get<double>();
                             o.wy = s.at("wind").at(1).get<double>();
                             o.width = s.at("width").get<double>();
                             o.sensors = s.at("sensors").get<int>();
                             o.zTrue = s.at("z_true").get<Vec>();
                             o.restart = s.at("restart").get<int>();
                             return own(Plume(o));
                         },
                         true});
    }
    {
        const Conductivity::Options d;
        registerProblem(
            {"conductivity",
             {{"N", d.N}, {"source", d.source}, {"flux", d.flux}, {"sensors", d.sensors}, {"z_true", d.zTrue}},
             zeros(d.zTrue.size()),
             [](const json& s) {
                 return own(
                     Conductivity({s.at("N").get<int>(), s.at("source").get<double>(), s.at("flux").get<double>(),
                                   s.at("sensors").get<int>(), s.at("z_true").get<Vec>()}));
             },
             true});
    }
    {
        const Reaction::Options d;
        registerProblem(
            {"reaction",
             {{"M", d.M}, {"eps", d.eps}, {"source", d.source}, {"sensors", d.sensors}, {"z_true", d.zTrue}},
             zeros(d.zTrue.size()),
             [](const json& s) {
                 return own(Reaction({s.at("M").get<int>(), s.at("eps").get<double>(), s.at("source").get<double>(),
                                      s.at("sensors").get<int>(), s.at("z_true").get<Vec>()}));
             },
             true});
    }
    {
        const OdeExperiments::Options d;
        registerProblem({"ode_experiments",
                         {{"M", d.M}, {"sensors", d.sensors}, {"boundary", d.boundary}, {"z_true", d.zTrue}},
                         zeros(d.zTrue.size()),
                         [](const json& s) {
                             OdeExperiments::Options o;
                             o.M = s.at("M").get<int>();
                             o.sensors = s.at("sensors").get<int>();
                             o.boundary = s.at("boundary").get<std::vector<std::pair<double, double>>>();
                             o.zTrue = s.at("z_true").get<Vec>();
                             return own(OdeExperiments(o));
                         },
                         true});
    }
    {
        const Leaks::Options d;
        registerProblem({"leaks",
                         {{"N", d.N},
                          {"eps", d.eps},
                          {"shear", d.shear},
                          {"swirl", d.swirl},
                          {"meander", d.meander},
                          {"width", d.width},
                          {"masts", {d.mastsX, d.mastsY}},
                          {"z_true", d.zTrue},
                          {"restart", d.restart},
                          {"coarsening", d.coarsening}},
                         {-0.5, 2.6, 4.5, 5.0, -0.5, 2.6, 5.5, 5.0},  // both near the middle of the box
                         [](const json& s) {
                             Leaks::Options o;
                             o.N = s.at("N").get<int>();
                             o.eps = s.at("eps").get<double>();
                             o.shear = s.at("shear").get<double>();
                             o.swirl = s.at("swirl").get<double>();
                             o.meander = s.at("meander").get<double>();
                             o.width = s.at("width").get<double>();
                             o.mastsX = s.at("masts").at(0).get<int>();
                             o.mastsY = s.at("masts").at(1).get<int>();
                             o.zTrue = s.at("z_true").get<Vec>();
                             o.restart = s.at("restart").get<int>();
                             o.coarsening = s.at("coarsening").get<int>();
                             return own(Leaks(o));
                         },
                         true,
                         1e-14,  // rows are flux balances of cells of volume N^-3: small numbers
                         1e-13,
                         0.05});  // E13: the longer step pays for the tighter solves
    }
}

}  // namespace simopt::app
