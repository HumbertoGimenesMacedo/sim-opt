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
    std::function<std::shared_ptr<const problems::Problem>(const json& section)> make;
    bool certified = false;  ///< the problem provides error constants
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
    std::shared_ptr<const problems::Problem> problem;
    std::unique_ptr<Minimizer> minimizer;
    Vec z0;
};

std::shared_ptr<const problems::Problem> buildProblem(const json& problemCfg);
/// The oracle / direction / step / stop sections of a resolved configuration as Options.
Options optionsFromJson(const json& resolved);
Experiment build(const json& resolved);

}  // namespace simopt::app
