/// @file
/// Input layer: a run is described by one JSON document. Presets are JSON defaults; the user's
/// file and --set overrides are merged on top (RFC 7386 merge patch), and the fully resolved
/// document is stored with the results, so every run can be reproduced exactly.
#pragma once

#include <functional>
#include <memory>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "simopt/inverse.hpp"
#include "simopt/minimize.hpp"

namespace simopt::app {

using json = nlohmann::json;

/// A problem type the command line knows besides the two of the thesis (`ode`, `laplace`):
/// its configuration section with default values (every key it accepts), the default starting
/// point, and a factory from the resolved section. Registered types use the `recommended`
/// preset: certified gamma when the problem provides error constants, calibrated otherwise.
struct ProblemType {
    std::string name;
    json defaults;  ///< the "problem" section, including "type"
    Vec z0;
    std::function<std::shared_ptr<problems::Problem>(const json& section)> make;
    bool certified = false;  ///< the problem provides error constants
    /// ARTEA's floors, and the fixed tolerances of GD: above the rounding level of the residuals, and
    /// low enough for H.12 at the gradient tolerance (they depend on the units of the equations).
    double floorR = 1e-9, floorPsi = 1e-9;
    double safety = 0.2;  ///< zeta = safety c1'/c2' of the certified and calibrated gamma
};
void registerProblem(ProblemType type);
/// nullptr for an unknown name (and for the built-in thesis problems)
const ProblemType* findProblemType(const std::string& name);
std::vector<std::string> problemTypeNames();

/// Defaults for (preset, problem type, method). preset: "thesis" | "recommended";
/// problem: "ode" | "laplace"; method: "gd" | "igd" | "ibfgs".
json presetDefaults(const std::string& preset, const std::string& problem, const std::string& method);

/// Throws ConfigError for any key of the user document the builder does not read (with the
/// closest valid key as a suggestion). `defaults` supplies the types the user left out.
void checkKnownKeys(const json& user, const json& defaults);

/// user document (+ overrides "a.b.c=value") -> fully resolved configuration.
json resolve(const json& user, const std::vector<std::string>& overrides = {});

/// Applies "path.to.key=value" (value parsed as JSON, or taken as a string).
void applyOverride(json& doc, const std::string& assignment);

/// One run built from a resolved configuration: the problem, its starting point and the
/// Minimizer (oracle, controller, direction, step) the library builds from the translated Options.
struct Experiment {
    json config;  ///< the resolved configuration plus the *_value keys resolved by the library
    std::shared_ptr<const problems::Problem> problem;  ///< what is minimized (with the Tikhonov term, if any)
    std::shared_ptr<const problems::Problem> data;     ///< the problem without it (noisy data included)
    std::unique_ptr<Minimizer> minimizer;              ///< null while alpha is still to be chosen
    Vec z0;
    NoisyData noise;                                   ///< level 0: noise-free data
    /// regularization.alpha = "discrepancy" without a resolved alpha_value: the runner chooses
    /// alpha (discrepancyPrinciple) and builds the run with chooseAlpha()
    bool alphaByDiscrepancy = false;
    std::function<void()> interrupt;                   ///< StoppingRule::interrupt of every run
};

std::shared_ptr<problems::Problem> buildProblem(const json& problemCfg);
/// regularization section -> Tikhonov options (alpha from `alpha` or `alpha_value`; prior "z0" is z0)
problems::TikhonovOptions tikhonovFromJson(const json& resolved, const Vec& z0);
/// The discrepancy-principle settings of a resolved configuration, for noise norm `delta`.
DiscrepancyOptions discrepancyFromJson(const json& resolved, const Vec& z0, double delta);
/// The run with Tikhonov parameter `alpha` (sets problem, minimizer, regularization.alpha_value).
void finishBuild(Experiment& e, double alpha);
/// The oracle / direction / step / stop sections of a resolved configuration as Options.
Options optionsFromJson(const json& resolved);
Experiment build(const json& resolved, std::function<void()> interrupt = {});

}  // namespace simopt::app
