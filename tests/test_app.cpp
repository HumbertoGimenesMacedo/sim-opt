// Input layer: presets, overrides and the builder.
#include <catch2/catch_test_macros.hpp>

#include <cmath>

#include "simopt/app/config.hpp"
#include "simopt/app/runner.hpp"

using namespace simopt;
using namespace simopt::app;

TEST_CASE("Presets resolve and user values override them", "[app]") {
    json user = {{"preset", "thesis"}, {"method", "igd"}, {"problem", {{"type", "ode"}, {"M", 20}}}};
    const json c = resolve(user, {"oracle.gamma.gamma1=50", "stop.grad_tol=1e-4"});
    CHECK(c["problem"]["M"] == 20);
    CHECK(c["problem"]["nP"] == 12);
    CHECK(c["oracle"]["gamma"]["gamma1"] == 50);
    CHECK(c["oracle"]["gamma"]["gamma2"] == 3.0);
    CHECK(c["stop"]["grad_tol"] == 1e-4);
    CHECK(c["problem"]["state_guess"] == "boundary");
}

TEST_CASE("Thesis IBFGS gammas follow Sec. 7.1", "[app]") {
    CHECK(presetDefaults("thesis", "ode", "ibfgs")["oracle"]["gamma"]["gamma1"] == 1e-3);
    CHECK(presetDefaults("thesis", "laplace", "ibfgs")["oracle"]["gamma"]["gamma1"] == 1e-1);
    CHECK(presetDefaults("thesis", "ode", "gd")["oracle"]["tau_R"] == 1e-9);
}

TEST_CASE("Bad configuration is reported, not silently accepted", "[app]") {
    json user = {{"problem", {{"type", "ode"}}}, {"method", "newton"}};
    CHECK_THROWS_AS(resolve(user), ConfigError);
    json bad = resolve({{"problem", {{"type", "ode"}, {"M", 16}}}, {"method", "ibfgs"}});
    bad["direction"]["curvature"] = "magic";
    CHECK_THROWS_AS(build(bad), ConfigError);
}

TEST_CASE("A small run converges end to end", "[app][integration]") {
    json user = {{"preset", "recommended"},
                 {"method", "ibfgs"},
                 {"problem", {{"type", "ode"}, {"M", 16}}},
                 {"stop", {{"grad_tol", 1e-5}}},
                 {"output", {{"dir", ""}}}};
    const auto out = runExperiment(resolve(user), false);
    CHECK(out.summary.converged);
    CHECK(out.record["reference"]["grad_norm"].get<double>() < 3e-5);
}

TEST_CASE("Unknown configuration keys are rejected with a suggestion", "[app]") {
    auto msg = [](const json& user) {
        try {
            resolve(user);
        } catch (const ConfigError& e) {
            return std::string(e.what());
        }
        return std::string();
    };
    const json base = {{"method", "igd"}, {"problem", {{"type", "ode"}, {"M", 16}}}};
    json typo = base;
    typo["oracle"] = {{"gama", {{"type", "fixed"}}}};
    CHECK(msg(typo).find("oracle.gama") != std::string::npos);
    CHECK(msg(typo).find("did you mean 'oracle.gamma'") != std::string::npos);
    json top = base;
    top["stpo"] = json::object();
    CHECK(msg(top).find("'stop'") != std::string::npos);
    json lap = {{"problem", {{"type", "ode"}, {"gmres_restart", 4}}}};  // a Laplace key on the ODE
    CHECK(msg(lap).find("problem.gmres_restart") != std::string::npos);
    json cert = base;  // keys are checked against the gamma type actually selected
    cert["oracle"] = {{"gamma", {{"type", "certified"}, {"feedback_target", 0.5}}}};
    CHECK(msg(cert).find("oracle.gamma.feedback_target") != std::string::npos);
    cert["oracle"]["gamma"].erase("feedback_target");
    cert["oracle"]["gamma"]["zeta_safety"] = 0.2;
    CHECK(msg(cert).empty());
}

TEST_CASE("Every preset passes the key check, and a run's own config can be re-run", "[app]") {
    for (const char* preset : {"thesis", "recommended"})
        for (const char* prob : {"ode", "laplace"})
            for (const char* meth : {"gd", "igd", "ibfgs"}) {
                const json d = presetDefaults(preset, prob, meth);
                CHECK_NOTHROW(checkKnownKeys(d, d));
                json c = resolve({{"preset", preset}, {"method", meth}, {"problem", {{"type", prob}, {"M", 16}}}});
                const auto e = build(c);
                CHECK_NOTHROW(resolve(e.config));  // includes the *_value keys build() writes back
            }
}

TEST_CASE("Changing the gamma type replaces the preset's gamma block", "[app]") {
    const json c = resolve({{"preset", "thesis"},
                            {"method", "igd"},
                            {"problem", {{"type", "ode"}}},
                            {"oracle", {{"gamma", {{"type", "certified"}}}}}});
    CHECK(c["oracle"]["gamma"]["type"] == "certified");
    CHECK_FALSE(c["oracle"]["gamma"].contains("gamma1"));
}

TEST_CASE("Snapshots are log-spaced, include k = 0 and the last iterate", "[app]") {
    for (const char* prob : {"ode", "laplace"}) {
        json user = {{"preset", "recommended"},
                     {"method", "ibfgs"},
                     {"problem", {{"type", prob}, {"M", 16}}},
                     {"stop", {{"grad_tol", 1e-5}}},
                     {"output", {{"dir", ""}}}};
        const json c = resolve(user);
        Experiment e = build(c);
        SnapshotRecorder snaps(*e.problem, e.minimizer->oracle(), 10);
        e.minimizer->subscribe(snaps);
        const auto s = e.minimizer->run(e.z0).summary;
        const auto& v = snaps.snapshots();
        REQUIRE(v.size() >= 2);
        CHECK(v.front().k == 0);
        CHECK(v.back().k == s.iterations - 1);
        for (std::size_t i = 1; i < v.size(); ++i) CHECK(v[i].k > v[i - 1].k);
        // 10 per decade: about 10 log10(k_last) + 1 snapshots (rounding merges a few small k)
        const double expect = 10.0 * std::log10(static_cast<double>(v.back().k)) + 2.0;
        CHECK(static_cast<double>(v.size()) <= expect + 1.0);
        const auto L = snaps.layout();
        for (const auto& sn : v) CHECK(sn.u.size() == static_cast<std::size_t>(L.rows) * L.cols);
        CHECK(v.back().u == e.problem->stateField(e.minimizer->oracle().workspace()).values);
    }
}

TEST_CASE("The JSON layer only translates: the library gives the same run", "[app][api]") {
    for (const char* method : {"gd", "igd", "ibfgs"}) {
        json user = {{"preset", "recommended"},
                     {"method", method},
                     {"problem", {{"type", "laplace"}, {"M", 12}}},
                     {"stop", {{"grad_tol", 1e-5}}},
                     {"output", {{"dir", ""}, {"reference_gradient", false}}}};
        const json c = resolve(user);
        const auto viaApp = runExperiment(c, false).summary;
        const auto viaLib = minimize(buildProblem(c.at("problem")), c.at("z0").get<Vec>(), optionsFromJson(c)).summary;
        CHECK(viaLib.z == viaApp.z);
        CHECK(viaLib.iterations == viaApp.iterations);
        CHECK(viaLib.stateIters == viaApp.stateIters);
    }
}

TEST_CASE("configuration: noise, regularization and the discrepancy stop", "[inverse][app]") {
    using app::json;
    json base = {
        {"problem", {{"type", "ode"}}}, {"stop", {{"max_time", 60}}}, {"output", {{"reference_gradient", false}}}};
    // defaults leave the run unchanged
    const json c0 = app::resolve(base);
    CHECK(c0["data"]["noise"] == 0.0);
    CHECK(c0["regularization"]["alpha"] == 0.0);
    CHECK(c0["stop"]["discrepancy"] == false);
    auto e0 = app::build(c0);
    CHECK(e0.problem == e0.data);
    // a typo is caught
    CHECK_THROWS_AS(app::resolve(json::parse(R"({"problem":{"type":"ode"},"data":{"nosie":0.1}})")), ConfigError);
    // the discrepancy stop needs noisy data
    CHECK_THROWS_AS(app::build(app::resolve(base, {"stop.discrepancy=true"})), ConfigError);
    // noise, Tikhonov with alpha given, discrepancy stop
    const json c1 = app::resolve(base,
                                 {"data.noise=0.01", "regularization.alpha=0.01",
                                  "regularization.operator=first_difference", "stop.discrepancy=true"});
    auto e1 = app::build(c1);
    CHECK(e1.problem != e1.data);
    CHECK(e1.noise.delta > 0.0);
    CHECK(e1.config["data"]["delta_value"].get<double>() == e1.noise.delta);
    CHECK(e1.config["regularization"]["alpha_value"].get<double>() == 0.01);
    // alpha by the discrepancy principle: chosen by the runner
    auto e2 = app::build(app::resolve(base, {"data.noise=0.01", "regularization.alpha=discrepancy"}));
    CHECK(e2.alphaByDiscrepancy);
    CHECK(e2.minimizer == nullptr);
    CHECK_THROWS_AS(app::build(app::resolve(base, {"regularization.alpha=discrepancy"})), ConfigError);
}
