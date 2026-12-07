// Resolution of a configuration: --set overrides, preset defaults, merge patch, and the registry of
// known keys (a key the builder does not read is rejected with the closest valid key).
#include "simopt/app/config.hpp"

#include <algorithm>
#include <format>
#include <map>
#include <set>
#include <ranges>
#include <string_view>
#include <vector>

namespace simopt::app {

// ----------------------------------------------------------------------------- resolution

void applyOverride(json& doc, const std::string& assignment) {
    const auto eq = assignment.find('=');
    require(eq != std::string::npos && eq > 0, "override must look like key.sub=value: " + assignment);
    const std::string path = assignment.substr(0, eq), raw = assignment.substr(eq + 1);
    json value;
    try {
        value = json::parse(raw);
    } catch (...) {
        value = raw;
    }
    json* node = &doc;
    std::vector<std::string> parts;
    for (auto part : std::views::split(path, '.')) parts.emplace_back(std::string_view(part));
    for (std::size_t i = 0; i + 1 < parts.size(); ++i) node = &(*node)[parts[i]];
    (*node)[parts.back()] = value;
}

// ------------------------------------------------------------------------- known keys

namespace {

using KeySet = std::set<std::string>;

/// Every key the builder reads, per section. A key outside these sets is a typo or an option
/// that does not exist; it is rejected instead of being silently ignored.
const KeySet& sectionKeys(const std::string& section, const std::string& variant) {
    static const std::map<std::string, KeySet> keys = {
        {"", {"schema_version", "preset", "method", "problem", "z0", "oracle", "direction", "step", "stop",
              "output", "label", "data", "regularization"}},
        {"problem/ode", {"type", "M", "nP", "z_ref", "lambda", "lambda_target", "omega", "state_guess",
                         "adjoint_guess"}},
        {"problem/laplace", {"type", "M", "degree", "z_ref", "nu", "seed", "n_alpha", "alpha_range", "state_guess",
                             "adjoint_guess", "gmres_restart", "gmres_max_restarts", "gmres_reorth",
                             "precond_omega"}},
        {"oracle", {"type", "tau_R", "tau_psi", "gamma", "rho_R", "rho_psi", "floor_R", "floor_psi", "ceil_R",
                    "ceil_psi", "initial_tau_R", "initial_tau_psi", "max_state_tries", "max_adjoint_tries"}},
        {"gamma/fixed", {"type", "gamma1", "gamma2"}},
        {"gamma/scheduled", {"type", "gamma1", "gamma2", "schedule", "p"}},
        {"gamma/calibrated", {"type", "zeta_safety", "error_feedback", "feedback_target", "d_margin",
                              "first_probe_gap", "probe_growth", "loose_factor", "gamma_min", "gamma_max",
                              "max_change", "cost_split"}},
        {"gamma/certified", {"type", "zeta_safety", "cost_split", "max_inflation"}},
        {"direction", {"type", "curvature", "kappa", "powell_delta", "h0", "reset_after_fallbacks", "h8"}},
        {"h8", {"c1p", "c2p", "length", "test", "c3"}},
        // *_value: resolved values written back by build(), so a run's own config can be re-run
        {"step", {"type", "t", "b", "theta", "adapt", "lipschitz", "zeta", "theta_value", "adapt_value",
                  "zeta_value", "factor_value", "t_value", "check_admissible"}},
        {"stop", {"grad_tol", "max_iters", "max_time", "divergence_factor", "stop_if_not_certified", "discrepancy"}},
        {"data", {"noise", "seed", "tau", "delta_value"}},
        {"regularization", {"alpha", "operator", "prior", "alpha0", "factor", "max_steps", "continuation", "alpha_value"}},
        {"output", {"dir", "iterations", "every", "fields", "reference_gradient", "check_h12_every", "snapshots"}},
    };
    const std::string id = variant.empty() ? section : section + "/" + variant;
    if (section == "problem") {
        if (const ProblemType* t = findProblemType(variant)) {
            static std::map<std::string, KeySet> registered;
            auto& ks = registered[variant];
            if (ks.empty())
                for (const auto& [k, v] : t->defaults.items()) ks.insert(k);
            return ks;
        }
    }
    const auto it = keys.find(id);
    if (it == keys.end()) throw ConfigError("unknown " + section + " type '" + variant + "'");
    return it->second;
}

/// Optimal-string-alignment distance: Levenshtein plus transposition of adjacent characters
/// (the most common typo: "stpo" -> "stop").
std::size_t editDistance(const std::string& a, const std::string& b) {
    const std::size_t n = a.size(), m = b.size();
    std::vector<std::vector<std::size_t>> d(n + 1, std::vector<std::size_t>(m + 1));
    for (std::size_t i = 0; i <= n; ++i) d[i][0] = i;
    for (std::size_t j = 0; j <= m; ++j) d[0][j] = j;
    for (std::size_t i = 1; i <= n; ++i)
        for (std::size_t j = 1; j <= m; ++j) {
            d[i][j] = std::min({d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + (a[i - 1] == b[j - 1] ? 0 : 1)});
            if (i > 1 && j > 1 && a[i - 1] == b[j - 2] && a[i - 2] == b[j - 1])
                d[i][j] = std::min(d[i][j], d[i - 2][j - 2] + 1);
        }
    return d[n][m];
}

void checkObject(const json& obj, const std::string& path, const KeySet& allowed) {
    if (!obj.is_object()) return;
    for (const auto& [key, value] : obj.items()) {
        if (allowed.count(key)) continue;
        std::string best;
        std::size_t bestD = 3;  // suggest only close matches
        for (const auto& k : allowed) {
            const std::size_t dd = editDistance(key, k);
            if (dd < bestD) bestD = dd, best = k;
        }
        const std::string prefix = path.empty() ? std::string() : path + ".";
        std::string msg = std::format("unknown configuration key '{}{}'", prefix, key);
        if (!best.empty()) msg += std::format(" (did you mean '{}{}'?)", prefix, best);
        throw ConfigError(msg);
    }
}

std::string typeOf(const json& user, const json& defaults, const char* key) {
    if (user.is_object() && user.contains(key) && user[key].is_string()) return user[key].get<std::string>();
    return defaults.contains(key) && defaults[key].is_string() ? defaults[key].get<std::string>() : std::string();
}

}  // namespace

void checkKnownKeys(const json& u, const json& d) {
    checkObject(u, "", sectionKeys("", ""));
    auto sec = [&](const char* k) -> const json& {
        static const json empty = json::object();
        return u.contains(k) ? u[k] : empty;
    };
    checkObject(sec("problem"), "problem", sectionKeys("problem", typeOf(sec("problem"), d.at("problem"), "type")));
    checkObject(sec("oracle"), "oracle", sectionKeys("oracle", ""));
    if (sec("oracle").contains("gamma")) {
        const json& dg = d.at("oracle").contains("gamma") ? d["oracle"]["gamma"] : json::object();
        const json& ug = u["oracle"]["gamma"];
        checkObject(ug, "oracle.gamma", sectionKeys("gamma", typeOf(ug, dg, "type")));
    }
    checkObject(sec("direction"), "direction", sectionKeys("direction", ""));
    if (sec("direction").contains("h8")) checkObject(u["direction"]["h8"], "direction.h8", sectionKeys("h8", ""));
    checkObject(sec("step"), "step", sectionKeys("step", ""));
    checkObject(sec("stop"), "stop", sectionKeys("stop", ""));
    checkObject(sec("output"), "output", sectionKeys("output", ""));
    checkObject(sec("data"), "data", sectionKeys("data", ""));
    checkObject(sec("regularization"), "regularization", sectionKeys("regularization", ""));
}

json resolve(const json& user, const std::vector<std::string>& overrides) {
    json u = user;
    for (const auto& o : overrides) applyOverride(u, o);
    const std::string preset = u.value("preset", std::string("recommended"));
    const std::string method = u.value("method", std::string("ibfgs"));
    require(u.contains("problem") && u["problem"].contains("type"), "configuration needs problem.type");
    const std::string ptype = u["problem"]["type"].get<std::string>();
    json c = presetDefaults(preset, ptype, method);
    checkKnownKeys(u, c);
    // a gamma of another type replaces the preset's instead of merging with its keys
    if (u.contains("oracle") && u["oracle"].contains("gamma") && c["oracle"].contains("gamma") &&
        typeOf(u["oracle"]["gamma"], c["oracle"]["gamma"], "type") != c["oracle"]["gamma"].value("type", ""))
        c["oracle"]["gamma"] = json::object();
    c.merge_patch(u);
    return c;
}

}  // namespace simopt::app
