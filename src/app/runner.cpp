#include "simopt/app/runner.hpp"

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <format>
#include <fstream>
#include <iomanip>
#include <iterator>
#include <print>

#include "simopt/oracle/artea.hpp"
#include "simopt/oracle/calibrated_gamma.hpp"
#include "simopt/oracle/certified_gamma.hpp"
#include "simopt/tools.hpp"
#include "simopt/version.hpp"

namespace simopt::app {

namespace fs = std::filesystem;

// ------------------------------------------------------------------------------- recorder

bool IterationRecorder::keep(int k) const {
    if (every_ > 0) return k % every_ == 0;
    if (k < 1000) return true;
    long step = 1;
    for (long v = k; v >= 1000; v /= 10) step *= 10;
    return k % step == 0;  // stride 10^(d-2) in [10^d, 10^(d+1)): 900 rows per decade
}

void IterationRecorder::onIteration(const instrument::IterationEvent& e) {
    const bool last = e.step == 0.0;
    if (!last && !keep(e.k)) return;
    const auto& o = *e.oracle;
    const auto& s = o.stats;
    rows_.push_back({e.k, e.elapsed, e.objective, e.gradNorm, e.step, e.fallback, o.certified, s.stateSolves,
                     s.adjointSolves, s.stateIters, s.adjointIters, s.stateResidual, s.adjointResidual, s.tauR,
                     s.tauPsi, s.gamma1, s.gamma2});
    if (problem_ && checkEvery_ > 0 && (rows_.size() - 1) % static_cast<std::size_t>(checkEvery_) == 0) {
        const auto ref = oracle::referenceGradient(*problem_, *e.z);
        rows_.back().h12 = norm2(o.grad - ref.grad) / ref.gradNorm;
    }
}

// ------------------------------------------------------------------------------- snapshots

SnapshotRecorder::SnapshotRecorder(const problems::Problem& p, const oracle::GradientOracle& o, int perDecade)
    : p_(p), o_(o), perDecade_(perDecade) {
    require(perDecade >= 1, "output.snapshots must be >= 1 (snapshots per decade of iterations)");
}

void SnapshotRecorder::advance(int k) {
    while (next_ <= k) {  // log-spaced, distinct, increasing
        const double v = std::round(std::pow(10.0, static_cast<double>(j_++) / perDecade_));
        if (v > 2e9) {
            next_ = -1;  // past any reachable k
            return;
        }
        next_ = static_cast<int>(v);
    }
}

void SnapshotRecorder::onIteration(const instrument::IterationEvent& e) {
    const bool last = e.step == 0.0;
    if (e.k != next_ && !last) return;
    layout_ = p_.stateField(o_.workspace());
    snaps_.push_back({e.k, e.elapsed, e.objective, e.gradNorm, *e.z, layout_.values});
    layout_.values.clear();
    advance(e.k);
}

// ---------------------------------------------------------------------------------- output

json buildInfo() {
    json b;
    b["simopt_version"] = SIMOPT_VERSION;
    b["git_commit"] = SIMOPT_GIT_COMMIT;
    b["compiler"] = SIMOPT_COMPILER;
    b["build_type"] = SIMOPT_BUILD_TYPE;
    b["cxx_flags"] = SIMOPT_CXX_FLAGS;
    return b;
}

namespace {

json toJson(const std::vector<std::pair<std::string, std::string>>& kv) {
    json j;
    for (const auto& [k, v] : kv) {
        try {
            j[k] = json::parse(v);
        } catch (...) {
            j[k] = v;
        }
    }
    return j;
}

json summaryJson(const instrument::RunSummary& s) {
    json j = {{"stop_reason", instrument::toString(s.reason)},
              {"converged", s.converged},
              {"iterations", s.iterations},
              {"z", s.z},
              {"objective", s.objective},
              {"grad_norm", s.gradNorm},
              {"seconds", s.seconds},
              {"cpu_seconds", s.cpuSeconds},
              {"state_solves", s.stateSolves},
              {"adjoint_solves", s.adjointSolves},
              {"state_iters", s.stateIters},
              {"adjoint_iters", s.adjointIters},
              {"state_seconds", s.stateSeconds},
              {"adjoint_seconds", s.adjointSeconds},
              {"fallbacks", s.fallbacks},
              {"uncertified", s.uncertified},
              {"probe_gradients", s.probeGradients},
              {"probe_seconds", s.probeSeconds},
              {"step_initial", s.stepInitial},
              {"step_final", s.stepFinal},
              {"lipschitz_initial", s.lipschitzInitial},
              {"lipschitz_final", s.lipschitzFinal}};
    if (std::isfinite(s.dataResidual)) j["data_residual"] = s.dataResidual;  // discrepancy stop only
    return j;
}

/// CSV numbers: %.10g for the per-iteration tables, %.17g (round-trip) for data and fields.
void writeFile(const fs::path& file, const std::string& text) { std::ofstream(file) << text; }

void writeIterations(const fs::path& file, const std::vector<IterationRow>& rows) {
    std::string t =
        "k,elapsed,objective,grad_norm,step,fallback,certified,state_solves,adjoint_solves,"
        "state_iters,adjoint_iters,state_residual,adjoint_residual,tau_R,tau_psi,gamma1,gamma2,h12_ratio\n";
    auto o = std::back_inserter(t);
    for (const auto& r : rows)
        std::format_to(o,
                       "{},{:.10g},{:.10g},{:.10g},{:.10g},{:d},{:d},{},{},{},{},{:.10g},{:.10g},{:.10g},{:.10g},{:."
                       "10g},{:.10g},{:.10g}\n",
                       r.k, r.elapsed, r.objective, r.gradNorm, r.step, r.fallback, r.certified, r.stateSolves,
                       r.adjointSolves, r.stateIters, r.adjointIters, r.stateResidual, r.adjointResidual, r.tauR,
                       r.tauPsi, r.gamma1, r.gamma2, r.h12);
    writeFile(file, t);
}

void writeMeasurements(const fs::path& file, const problems::Measurements& m) {
    std::string t = m.y.empty() ? "index,x,target\n" : m.z.empty() ? "index,x,y,target\n" : "index,x,y,z,target\n";
    auto o = std::back_inserter(t);
    for (std::size_t i = 0; i < m.index.size(); ++i) {
        std::format_to(o, "{},{:.17g},", m.index[i], m.x[i]);
        if (!m.y.empty()) std::format_to(o, "{:.17g},", m.y[i]);
        if (!m.z.empty()) std::format_to(o, "{:.17g},", m.z[i]);
        std::format_to(o, "{:.17g}\n", m.target[i]);
    }
    writeFile(file, t);
}

/// one line per snapshot: k, elapsed, F, |g~|, z_0..z_{n-1}, then the field values
void writeSnapshots(const fs::path& file, const problems::Field& L, const std::vector<SnapshotRecorder::Snapshot>& ss) {
    std::string t;
    auto o = std::back_inserter(t);
    std::format_to(o,
                   "# rows={} cols={} nz={} column-major; line 2: node coordinates; then "
                   "k,elapsed,objective,grad_norm,z...,u...\n",
                   L.rows, L.cols, ss.front().z.size());
    for (std::size_t i = 0; i < L.x.size(); ++i) std::format_to(o, "{}{:.10g}", i ? "," : "", L.x[i]);
    t += '\n';
    for (const auto& sn : ss) {
        std::format_to(o, "{},{:.10g},{:.10g},{:.10g}", sn.k, sn.elapsed, sn.objective, sn.gradNorm);
        for (double v : sn.z) std::format_to(o, ",{:.10g}", v);
        for (double v : sn.u) std::format_to(o, ",{:.10g}", v);
        t += '\n';
    }
    writeFile(file, t);
}

void writeField(const fs::path& file, const problems::Field& fld) {
    std::string t;
    auto o = std::back_inserter(t);
    std::format_to(o, "# rows={} cols={} column-major; first line: node coordinates\n", fld.rows, fld.cols);
    for (std::size_t i = 0; i < fld.x.size(); ++i) std::format_to(o, "{}{:.17g}", i ? "," : "", fld.x[i]);
    t += '\n';
    for (int c = 0; c < fld.cols; ++c) {
        for (int rr = 0; rr < fld.rows; ++rr)
            std::format_to(o, "{}{:.17g}", rr ? "," : "", fld.values[static_cast<std::size_t>(c) * fld.rows + rr]);
        t += '\n';
    }
    writeFile(file, t);
}

}  // namespace

RunOutput runExperiment(const json& resolved, bool verbose, std::function<void()> interrupt) {
    clock::calibrate();  // before anything is timed
    const json& out = resolved.at("output");
    long every = 0;
    if (out.contains("every") && out["every"].is_number()) every = out["every"].get<long>();
    const bool recordIters = out.value("iterations", true);
    Experiment e = build(resolved, std::move(interrupt));
    json discrepancy;
    Vec start = e.z0;
    if (e.alphaByDiscrepancy) {  // Morozov: the largest alpha of the sequence that fits the data to tau delta
        const DiscrepancyOptions d = discrepancyFromJson(e.config, e.z0, e.noise.delta);
        Options options = optionsFromJson(e.config);
        options.stop.interrupt = e.interrupt;
        const DiscrepancyResult dr = discrepancyPrinciple(e.data, e.z0, d, options);
        json path = json::array();
        for (const auto& st : dr.path) {
            const auto& sm = st.result.summary;
            path.push_back({{"alpha", st.alpha},
                            {"data_residual", st.residual},
                            {"iterations", sm.iterations},
                            {"seconds", sm.seconds},
                            {"stop_reason", instrument::toString(sm.reason)},
                            {"z", sm.z}});
            if (verbose)
                std::println(stderr, "simopt: alpha = {:.4g}: |P u - d| = {:.4g} (target {:.4g}), {} iterations",
                             st.alpha, st.residual, dr.target, sm.iterations);
        }
        discrepancy = {{"tau", d.tau},      {"delta", d.delta},    {"target", dr.target},
                       {"found", dr.found}, {"chosen", dr.chosen}, {"path", path}};
        start = dr.step().start;
        finishBuild(e, dr.alpha());
    }
    Minimizer& m = *e.minimizer;
    IterationRecorder rec(every, e.problem.get(), out.value("check_h12_every", 0L));
    if (recordIters) m.subscribe(rec);
    std::unique_ptr<SnapshotRecorder> snaps;
    if (const int n = out.value("snapshots", 0); n > 0) {
        snaps = std::make_unique<SnapshotRecorder>(*e.problem, m.oracle(), n);
        m.subscribe(*snaps);
    }
    if (verbose)
        std::println(stderr, "simopt: {} on {} (M={}, preset {})", resolved["method"].get<std::string>(),
                     e.problem->name(), resolved["problem"].value("M", json()).dump(),
                     resolved["preset"].get<std::string>());
    RunOutput r;
    const Result res = m.run(start);
    r.summary = res.summary;
    const auto& s = r.summary;
    if (verbose) {
        for (const auto& w : res.warnings) std::println(stderr, "simopt: warning: {}", w);
        std::println(stderr, "simopt: {} after {} iterations, {:.4g} s, |g~| = {:.4g}, F = {:.4g}",
                     instrument::toString(s.reason), s.iterations, s.seconds, s.gradNorm, s.objective);
    }

    json& rec_ = r.record;
    rec_["schema_version"] = 1;
    rec_["config"] = e.config;
    rec_["problem"] = toJson(e.problem->describe());
    rec_["direction"] = res.direction;
    if (const auto* ctl = m.controller()) {
        rec_["tolerance_controller"] = ctl->describe();
        if (auto* cg = dynamic_cast<const oracle::CalibratedGamma*>(ctl))
            rec_["calibration"] = {{"D_R", cg->dR()},
                                   {"D_psi", cg->dPsi()},
                                   {"w_R", cg->weightR()},
                                   {"probes", cg->probes()},
                                   {"scale", cg->scale()}};
        if (auto* cc = dynamic_cast<const oracle::CertifiedGamma*>(ctl))
            rec_["certification"] = {{"D_R", cc->dR()},
                                     {"D_psi", cc->dPsi()},
                                     {"w_R", cc->weightR()},
                                     {"recomputations", cc->recomputations()},
                                     {"constants_seconds", cc->constantsSeconds()},
                                     {"gradient_bound_misses", cc->gradientBoundMisses()}};
    }
    if (auto* b = dynamic_cast<const optim::Bfgs*>(&m.optimizer().direction().inner()))
        rec_["bfgs"] = {{"updates", b->updates()}, {"skips", b->skips()}, {"resets", b->resets()}};
    rec_["summary"] = summaryJson(s);
    if (e.noise.level > 0.0)
        rec_["data"] = {{"noise", e.noise.level},
                        {"seed", e.noise.seed},
                        {"delta", e.noise.delta},
                        {"clean", e.noise.clean},
                        {"noisy", e.noise.noisy}};
    if (!discrepancy.is_null()) {
        rec_["discrepancy"] = discrepancy;
        rec_["z_start"] = start;
    }
    if ((e.noise.level > 0.0 || e.problem != e.data) && !s.z.empty() && allFinite(s.z))
        rec_["data_residual"] = dataResidual(*e.data, s.z);
    if (!res.warnings.empty()) rec_["warnings"] = res.warnings;
    if (out.value("reference_gradient", true) && !s.z.empty() && allFinite(s.z)) {
        const auto ref = oracle::referenceGradient(*e.problem, s.z);
        rec_["reference"] = {
            {"grad_norm", ref.gradNorm}, {"objective", ref.objective}, {"grad", ref.grad}, {"ok", ref.ok}};
        if (verbose) std::println(stderr, "simopt: reference |grad F(z*)| = {:.4g}", ref.gradNorm);
    }
    rec_["build"] = buildInfo();

    const std::string dir = out.value("dir", std::string());
    if (!dir.empty()) {
        fs::create_directories(dir);
        std::ofstream(fs::path(dir) / "run.json") << std::setw(2) << rec_ << '\n';
        if (recordIters) writeIterations(fs::path(dir) / "iterations.csv", rec.rows());
        writeMeasurements(fs::path(dir) / "measurements.csv", e.problem->measurements());
        if (snaps && !snaps->snapshots().empty() && !snaps->snapshots().front().u.empty())
            writeSnapshots(fs::path(dir) / "snapshots.csv", snaps->layout(), snaps->snapshots());
        if (out.value("fields", true)) {
            const auto fld = e.problem->stateField(m.oracle().workspace());
            if (!fld.values.empty()) writeField(fs::path(dir) / ("field_" + fld.name + ".csv"), fld);
        }
    }
    return r;
}

json checkGradient(const json& resolved, double tol) {
    const auto p = buildProblem(resolved.at("problem"));
    const Vec z0 = resolved.at("z0").get<Vec>();
    const GradientCheck c = simopt::checkGradient(*p, z0, tol);
    const TaylorTest t = simopt::taylorTest(*p, z0, {}, 1e-1, 12, tol);
    return {{"adjoint", c.adjoint},
            {"finite_difference", c.finiteDifference},
            {"relative_error", c.relativeError},
            {"exact_solver", p->providesExactSolve()},
            {"taylor",
             {{"direction", t.direction},
              {"slope", t.slope},
              {"eps", t.eps},
              {"r1", t.r1},
              {"r2", t.r2},
              {"order1", t.order1},
              {"order2", t.order2},
              {"order", t.order},
              {"passed", t.passed}}}};
}

}  // namespace simopt::app
