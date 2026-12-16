// Preset defaults: the `thesis` preset reproduces Sec. 7.1 of the thesis; `recommended` holds the
// best value of every parameter consistent with H.8, H.12 and H.13 (docs/PARAMETERS.md).
#include "simopt/app/config.hpp"

#include <cmath>

namespace simopt::app {

// ------------------------------------------------------------------------------------ presets

namespace {

/// Noisy data and regularization (off by default: noise 0, alpha 0, no discrepancy stop).
void addInverseDefaults(json& c) {
    c["data"] = {{"noise", 0.0}, {"seed", 1}, {"tau", 1.1}};
    c["regularization"] = {{"alpha", 0.0},  {"operator", "identity"}, {"prior", "z0"},       {"alpha0", 1.0},
                           {"factor", 0.5}, {"max_steps", 40},        {"continuation", true}};
}

std::vector<ProblemType>& registry() {
    static std::vector<ProblemType> r;
    return r;
}

/// recommended preset of a registered problem type: the generic library defaults
json registeredDefaults(const ProblemType& t, const std::string& preset, const std::string& method) {
    require(preset == "recommended",
            "problem type '" + t.name +
                "' has only the 'recommended' preset (the thesis preset is defined for ode and laplace)");
    json c;
    c["schema_version"] = 1;
    c["preset"] = preset;
    c["method"] = method;
    c["problem"] = t.defaults;
    c["z0"] = t.z0;
    if (method == "gd") {
        c["oracle"] = {{"type", "fixed_tolerance"}, {"tau_R", t.floorR}, {"tau_psi", t.floorPsi}};
    } else {
        json gamma = t.certified
            ? json{{"type", "certified"}, {"zeta_safety", t.safety}, {"cost_split", "work"}, {"max_inflation", 0.3}}
            : json{{"type", "calibrated"}, {"zeta_safety", t.safety}};
        c["oracle"] = {{"type", "artea"},        {"gamma", gamma},        {"rho_R", 0.5},
                       {"rho_psi", 0.1},         {"floor_R", t.floorR},   {"floor_psi", t.floorPsi},
                       {"ceil_R", "initial"},    {"ceil_psi", "initial"}, {"max_state_tries", 20},
                       {"max_adjoint_tries", 20}};
    }
    json h8 = {
        {"c1p", method == "ibfgs" ? 0.8 : 1.0}, {"c2p", 1.0}, {"length", "normalize"}, {"test", "after"}, {"c3", 0.0}};
    if (method == "ibfgs")
        c["direction"] = {{"type", "bfgs"},   {"curvature", "skip_if_not_positive"}, {"kappa", 2.0},
                          {"h0", "identity"}, {"reset_after_fallbacks", 30},         {"h8", h8}};
    else
        c["direction"] = {{"type", "steepest_descent"}, {"h8", h8}};
    c["step"] = {{"type", "theory"}, {"theta", "auto"}, {"adapt", "auto"}, {"lipschitz", "hessian"}, {"zeta", "auto"}};
    c["stop"] = {{"grad_tol", 1e-6},           {"max_iters", 100000000},         {"max_time", 86400.0},
                 {"divergence_factor", 100.0}, {"stop_if_not_certified", false}, {"discrepancy", false}};
    c["output"] = {{"dir", ""},      {"iterations", true},         {"every", "auto"},
                   {"fields", true}, {"reference_gradient", true}, {"check_h12_every", 0},
                   {"snapshots", 0}};
    addInverseDefaults(c);
    return c;
}

}  // namespace

void registerProblem(ProblemType type) {
    require(type.name != "ode" && type.name != "laplace" && !findProblemType(type.name),
            "problem type '" + type.name + "' is already registered");
    require(static_cast<bool>(type.make), "problem type '" + type.name + "': no factory");
    type.defaults["type"] = type.name;
    registry().push_back(std::move(type));
}

const ProblemType* findProblemType(const std::string& name) {
    for (const auto& t : registry())
        if (t.name == name) return &t;
    return nullptr;
}

std::vector<std::string> problemTypeNames() {
    std::vector<std::string> n = {"ode", "laplace"};
    for (const auto& t : registry()) n.push_back(t.name);
    return n;
}

json presetDefaults(const std::string& preset, const std::string& problem, const std::string& method) {
    require(preset == "thesis" || preset == "recommended", "preset must be 'thesis' or 'recommended'");
    require(method == "gd" || method == "igd" || method == "ibfgs", "method must be gd | igd | ibfgs");
    if (const ProblemType* t = findProblemType(problem)) return registeredDefaults(*t, preset, method);
    if (problem != "ode" && problem != "laplace") {
        std::string names;
        for (const auto& n : problemTypeNames()) names += (names.empty() ? "" : " | ") + n;
        throw ConfigError("unknown problem.type '" + problem + "' (" + names + ")");
    }
    const bool thesis = preset == "thesis";
    json c;
    c["schema_version"] = 1;
    c["preset"] = preset;
    c["method"] = method;

    // ---- problem (Sec. 7.2.1 / 7.3.1) ----
    if (problem == "ode") {
        c["problem"] = {{"type", "ode"},
                        {"M", 64},
                        {"nP", 12},
                        {"z_ref", {1, -3, -4, 1, 1, 5, 0, 0}},
                        {"lambda", 10.0},
                        {"lambda_target", 1.0},
                        {"omega", "thesis"},
                        {"state_guess", thesis ? "boundary" : "previous"},
                        {"adjoint_guess", "previous"}};
        c["z0"] = {1.5, 2.0, -7.0, 0.2, -0.4, 0.1, 1.0, -0.2};
    } else {
        c["problem"] = {{"type", "laplace"},
                        {"M", 64},
                        {"degree", 2},
                        {"z_ref", {0.0, 1.0, -1.0}},
                        {"nu", 4},
                        {"seed", 1},
                        {"n_alpha", 5},
                        {"alpha_range", "thesis"},
                        {"state_guess", "previous"},
                        {"adjoint_guess", thesis ? "zero" : "previous"},
                        {"gmres_restart", thesis ? json("legacy_adaptive") : json(6)},  // E03b
                        {"gmres_max_restarts", 500},
                        {"gmres_reorth", "always"},
                        {"precond_omega", thesis ? "legacy_fit" : "line_sor"}};
        c["z0"] = {0.5, 1.0, 0.25};
    }

    // ---- oracle (Sec. 7.1) ----
    if (method == "gd") {
        c["oracle"] = {{"type", "fixed_tolerance"}, {"tau_R", 1e-9}, {"tau_psi", 1e-9}};
    } else {
        double g1 = 60.0, g2 = 3.0;
        if (method == "ibfgs") g1 = g2 = (problem == "ode") ? 1e-3 : 1e-1;
        c["oracle"] = {{"type", "artea"},       {"gamma", {{"type", "fixed"}, {"gamma1", g1}, {"gamma2", g2}}},
                       {"rho_R", 0.5},          {"rho_psi", 0.1},
                       {"floor_R", 1e-9},       {"floor_psi", 1e-9},
                       {"ceil_R", "initial"},   {"ceil_psi", "initial"},
                       {"max_state_tries", 20}, {"max_adjoint_tries", 20}};
    }

    // ---- direction (Sec. 7.1) ----
    json h8 = {{"c1p", 1e-3}, {"c2p", 1.0}, {"length", "normalize"}, {"test", "after"}, {"c3", 0.0}};
    if (method == "ibfgs") {
        c["direction"] = {{"type", "bfgs"},   {"curvature", "skip_if_not_positive"}, {"kappa", 2.0},
                          {"h0", "identity"}, {"reset_after_fallbacks", 30},         {"h8", h8}};
    } else {
        h8["c1p"] = 1.0;  // s = -g~ satisfies (5.10a)-(5.10b) with c1' = c2' = 1
        c["direction"] = {{"type", "steepest_descent"}, {"h8", h8}};
    }

    c["step"] = {{"type", "constant"}, {"t", "auto"}, {"b", 1.0}};

    // ---- recommended: every free constant chosen so that H.8, H.12 and H.13 hold together ----
    // (values set by the studies in experiments/, see docs/PARAMETERS.md)
    if (!thesis) {
        // gamma from the exact error constants (certified): H.12 holds at every iteration. The
        // safety factor (zeta = safety c1'/c2') and c1' are the fastest of E09d (M = 32, 48, 64).
        const bool ode = problem == "ode";
        if (method == "igd")
            c["oracle"]["gamma"] = {{"type", "certified"},
                                    {"zeta_safety", ode ? 0.15 : 0.3},
                                    {"cost_split", "work"},
                                    {"max_inflation", 0.3}};
        if (method == "ibfgs") {
            c["oracle"]["gamma"] = {{"type", "certified"},
                                    {"zeta_safety", ode ? 0.1 : 0.5},
                                    {"cost_split", "work"},
                                    {"max_inflation", 0.3}};
            c["direction"]["h8"]["c1p"] = ode ? 0.8 : 0.2;
            c["direction"]["curvature"] = "skip_if_not_positive";  // E05, E05c
            c["direction"]["h0"] = "identity";
        }
        c["step"] = {
            {"type", "theory"}, {"theta", "auto"}, {"adapt", "auto"}, {"lipschitz", "hessian"}, {"zeta", "auto"}};
    }
    c["stop"] = {{"grad_tol", 1e-6},           {"max_iters", 100000000},         {"max_time", 86400.0},
                 {"divergence_factor", 100.0}, {"stop_if_not_certified", false}, {"discrepancy", false}};
    c["output"] = {{"dir", ""},      {"iterations", true},         {"every", "auto"},
                   {"fields", true}, {"reference_gradient", true}, {"check_h12_every", 0},
                   {"snapshots", 0}};
    addInverseDefaults(c);
    return c;
}

}  // namespace simopt::app
