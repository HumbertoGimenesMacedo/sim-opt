// simopt command-line interface.
//
//   simopt run <config.json> [--set key.sub=value ...] [--out DIR] [--quiet]
//   simopt resolve <config.json> [--set ...]          print the fully resolved configuration
//   simopt check-gradient <config.json> [--set ...]   adjoint gradient vs finite differences at z0
//   simopt defaults <preset> <problem> <gd|igd|ibfgs>
//   simopt problems                                  list the problem types
//   simopt version
#include <cstdio>
#include <fstream>
#include <print>
#include <span>
#include <string>
#include <vector>

#include "simopt/app/runner.hpp"
#include "simopt/version.hpp"

namespace simopt::app {
void registerGallery();  // gallery.cpp
}

namespace {

using simopt::app::json;

int usage() {
    std::print(stderr,
               "usage:\n"
               "  simopt run <config.json> [--set key.sub=value ...] [--out DIR] [--quiet]\n"
               "  simopt resolve <config.json> [--set ...]\n"
               "  simopt check-gradient <config.json> [--set ...]\n"
               "  simopt defaults <thesis|recommended> <problem> <gd|igd|ibfgs>\n"
               "  simopt problems\n"
               "  simopt version\n"
               "A config file may be '-' to start from an empty document (then --set problem.type=... is required).\n"
               "Please cite: H. G. Macedo and L. F. Bueno, Comp. Appl. Math. 45, 413 (2026) (see CITATION.cff).\n");
    return 2;
}

json loadConfig(const std::string& path) {
    if (path == "-") return json::object();
    std::ifstream f(path);
    if (!f) throw simopt::ConfigError("cannot open configuration file '" + path + "'");
    return json::parse(f, nullptr, true, /*ignore_comments=*/true);
}

void printJson(const json& j) { std::println("{}", j.dump(2)); }

}  // namespace

int main(int argc, char** argv) {
    const std::span args(argv, static_cast<std::size_t>(argc));
    const std::vector<std::string> a(args.begin() + 1, args.end());
    if (a.empty()) return usage();
    try {
        simopt::app::registerGallery();
        const std::string& cmd = a[0];
        if (cmd == "version") {
            std::println("simopt {} ({})", SIMOPT_VERSION, SIMOPT_GIT_COMMIT);
            return 0;
        }
        if (cmd == "problems") {
            for (const auto& n : simopt::app::problemTypeNames()) std::println("{}", n);
            return 0;
        }
        if (cmd == "defaults") {
            if (a.size() != 4) return usage();
            printJson(simopt::app::presetDefaults(a[1], a[2], a[3]));
            return 0;
        }
        if (a.size() < 2) return usage();
        std::vector<std::string> overrides;
        bool quiet = false;
        for (std::size_t i = 2; i < a.size(); ++i) {
            if (a[i] == "--set" && i + 1 < a.size()) overrides.push_back(a[++i]);
            // the directory is passed as a JSON string, so backslashes and quotes survive
            else if (a[i] == "--out" && i + 1 < a.size())
                overrides.push_back("output.dir=" + json(a[++i]).dump());
            else if (a[i] == "--quiet")
                quiet = true;
            else {
                std::println(stderr, "unknown argument: {}", a[i]);
                return usage();
            }
        }
        const json cfg = simopt::app::resolve(loadConfig(a[1]), overrides);
        if (cmd == "resolve") {
            printJson(cfg);
            return 0;
        }
        if (cmd == "check-gradient") {
            printJson(simopt::app::checkGradient(cfg));
            return 0;
        }
        if (cmd == "run") {
            const auto r = simopt::app::runExperiment(cfg, !quiet);
            printJson(r.record["summary"]);
            return r.summary.converged ? 0 : 1;
        }
        return usage();
    } catch (const simopt::ConfigError& e) {
        std::println(stderr, "configuration error: {}", e.what());
        return 2;
    } catch (const std::exception& e) {
        std::println(stderr, "error: {}", e.what());
        return 3;
    }
}
