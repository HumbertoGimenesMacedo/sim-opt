// Builder: a resolved configuration -> problem + simopt::Options -> simopt::Minimizer. The JSON is
// only translated here; every rule that turns options into a run lives in the library (minimize.cpp).
#include "simopt/app/config.hpp"

#include <algorithm>
#include <cmath>

#include "simopt/problems/laplace2d.hpp"
#include "simopt/problems/second_order_ode.hpp"

namespace simopt::app {

namespace {

InitialGuess parseGuess(const std::string& s) {
    if (s == "zero") return InitialGuess::Zero;
    if (s == "boundary") return InitialGuess::BoundaryInterpolation;
    if (s == "previous") return InitialGuess::Previous;
    throw ConfigError("unknown initial guess '" + s + "' (zero | boundary | previous)");
}

template <class T>
T get(const json& j, const char* key) {
    if (!j.contains(key)) throw ConfigError(std::string("missing configuration key '") + key + "'");
    return j.at(key).get<T>();
}

}  // namespace

// -------------------------------------------------------------------------------- builder

std::shared_ptr<problems::Problem> buildProblem(const json& p) {
    const std::string type = get<std::string>(p, "type");
    if (type == "ode") {
        problems::SecondOrderOde::Options o;
        o.M = get<int>(p, "M");
        o.nP = get<int>(p, "nP");
        o.zRef = get<Vec>(p, "z_ref");
        o.lambda = get<double>(p, "lambda");
        o.lambdaTarget = get<double>(p, "lambda_target");
        const std::string om = get<std::string>(p, "omega");
        require(om == "thesis" || om == "legacy", "problem.omega must be 'thesis' or 'legacy'");
        o.omega = om == "thesis" ? problems::SecondOrderOde::OmegaFormula::Thesis
                                 : problems::SecondOrderOde::OmegaFormula::Legacy;
        o.stateGuess = parseGuess(get<std::string>(p, "state_guess"));
        o.adjointGuess = parseGuess(get<std::string>(p, "adjoint_guess"));
        return makeProblem(problems::SecondOrderOde(o));
    }
    if (type == "laplace") {
        problems::Laplace2D::Options o;
        o.M = get<int>(p, "M");
        o.degree = get<int>(p, "degree");
        o.zRef = get<Vec>(p, "z_ref");
        o.nu = get<int>(p, "nu");
        o.seed = get<std::uint64_t>(p, "seed");
        o.nAlpha = get<int>(p, "n_alpha");
        const std::string ar = get<std::string>(p, "alpha_range");
        require(ar == "thesis" || ar == "legacy", "problem.alpha_range must be 'thesis' or 'legacy'");
        o.alphaRange =
            ar == "thesis" ? problems::Laplace2D::AlphaRange::Thesis : problems::Laplace2D::AlphaRange::Legacy;
        o.stateGuess = parseGuess(get<std::string>(p, "state_guess"));
        o.adjointGuess = parseGuess(get<std::string>(p, "adjoint_guess"));
        const json& rs = p.at("gmres_restart");
        if (rs.is_string()) {
            require(rs.get<std::string>() == "legacy_adaptive", "gmres_restart: integer or 'legacy_adaptive'");
            o.restart.kind = linalg::GmresRestart::Kind::LegacyAdaptive;
        } else {
            o.restart.kind = linalg::GmresRestart::Kind::Fixed;
            o.restart.m = rs.get<int>();
            require(o.restart.m >= 1 && o.restart.m <= linalg::kMaxRestart, "gmres_restart must be in [1, 64]");
        }
        o.restart.maxRestarts = get<int>(p, "gmres_max_restarts");
        const std::string ro = p.value("gmres_reorth", std::string("always"));
        require(ro == "always" || ro == "selective", "gmres_reorth: always | selective");
        o.restart.reorth =
            ro == "always" ? linalg::GmresRestart::Reorth::Always : linalg::GmresRestart::Reorth::Selective;
        const json& po = p.at("precond_omega");
        if (po.is_string()) {
            const std::string s = po.get<std::string>();
            require(s == "line_sor" || s == "legacy_fit", "problem.precond_omega: number | line_sor | legacy_fit");
            o.precondRule = s == "line_sor" ? problems::Laplace2D::Options::PrecondOmega::LineSor
                                            : problems::Laplace2D::Options::PrecondOmega::LegacyFit;
        } else {
            o.precondOmega = po.get<double>();
            require(o.precondOmega > 0.0 && o.precondOmega < 2.0, "problem.precond_omega must be in (0, 2)");
        }
        return makeProblem(problems::Laplace2D(std::move(o)));
    }
    if (const ProblemType* t = findProblemType(type)) return t->make(p);
    throw ConfigError("unknown problem type '" + type + "'");
}

namespace {

GammaOptions parseGamma(const json& g) {
    GammaOptions o;
    const std::string type = get<std::string>(g, "type");
    if (type == "fixed") {
        o.kind = GammaOptions::Kind::Fixed;
        o.gamma1 = get<double>(g, "gamma1");
        o.gamma2 = get<double>(g, "gamma2");
    } else if (type == "scheduled") {
        o.kind = GammaOptions::Kind::Scheduled;
        o.gamma1 = get<double>(g, "gamma1");
        o.gamma2 = get<double>(g, "gamma2");
        const std::string kind = get<std::string>(g, "schedule");
        const double p = g.value("p", 0.5);
        if (kind == "power")
            o.schedule = [p](int k) { return std::pow(k + 1.0, -p); };
        else if (kind == "log")
            o.schedule = [](int k) { return 1.0 / std::log(std::exp(1.0) + k); };
        else if (kind == "loglog")
            o.schedule = [](int k) { return 1.0 / std::log(std::log(std::exp(std::exp(1.0)) + k)); };
        else
            throw ConfigError("gamma.schedule must be power | log | loglog");
        o.scheduleName = kind;
    } else if (type == "calibrated") {
        o.kind = GammaOptions::Kind::Calibrated;
        auto& c = o.calibrated;
        c = {};  // keys left out take the controller's own defaults, as before the library API
        c.safety = g.value("zeta_safety", c.safety);
        c.errorFeedback = g.value("error_feedback", c.errorFeedback);
        c.feedbackTarget = g.value("feedback_target", c.feedbackTarget);
        c.dMargin = g.value("d_margin", c.dMargin);
        c.firstProbeGap = g.value("first_probe_gap", c.firstProbeGap);
        c.probeGrowth = g.value("probe_growth", c.probeGrowth);
        c.looseFactor = g.value("loose_factor", c.looseFactor);
        c.gammaMin = g.value("gamma_min", c.gammaMin);
        c.gammaMax = g.value("gamma_max", c.gammaMax);
        c.maxChange = g.value("max_change", c.maxChange);
        c.costSplit = g.value("cost_split", c.costSplit);
    } else if (type == "certified") {
        o.kind = GammaOptions::Kind::Certified;
        auto& c = o.certified;
        c = {};
        c.safety = g.value("zeta_safety", c.safety);
        c.costSplit = g.value("cost_split", c.costSplit);
        c.maxInflation = g.value("max_inflation", c.maxInflation);
        require(c.maxInflation >= 0.0, "certified gamma: max_inflation must be >= 0");
    } else {
        throw ConfigError("unknown gamma type '" + type + "' (fixed | scheduled | calibrated | certified)");
    }
    return o;
}

optim::H8Params parseH8(const json& h) {
    optim::H8Params p;
    p.c1p = get<double>(h, "c1p");
    p.c2p = get<double>(h, "c2p");
    const std::string len = get<std::string>(h, "length");
    require(len == "normalize" || len == "clip", "h8.length must be normalize | clip");
    p.length = len == "normalize" ? optim::H8Params::Length::Normalize : optim::H8Params::Length::Clip;
    p.c3 = h.value("c3", 0.0);
    const std::string t = h.value("test", std::string("after"));
    require(t == "after" || t == "before", "h8.test must be after | before");
    p.test = t == "after" ? optim::H8Params::TestPoint::AfterLength : optim::H8Params::TestPoint::BeforeLength;
    return p;
}

double tolOr(const json& o, const char* key) {  // number | "initial" (NaN, resolved by ARTEA) | "none"
    if (!o.contains(key)) return oracle::kNaN;
    const json& v = o.at(key);
    if (v.is_string()) {
        const std::string t = v.get<std::string>();
        require(t == "initial" || t == "none", std::string("oracle.") + key + ": number | initial | none");
        return t == "none" ? 1e300 : oracle::kNaN;
    }
    return v.get<double>();
}

}  // namespace

Options optionsFromJson(const json& c) {
    Options opt;
    // ---- oracle ----
    const json& oc = c.at("oracle");
    const std::string otype = get<std::string>(oc, "type");
    if (otype == "fixed_tolerance") {
        opt.oracle.kind = OracleOptions::Kind::FixedTolerance;
        opt.oracle.tauR = get<double>(oc, "tau_R");
        opt.oracle.tauPsi = get<double>(oc, "tau_psi");
    } else if (otype == "direct") {
        opt.oracle.kind = OracleOptions::Kind::Direct;
    } else if (otype == "artea") {
        opt.oracle.kind = OracleOptions::Kind::Artea;
        oracle::ArteaParams& prm = opt.oracle.artea;
        prm.rhoR = get<double>(oc, "rho_R");
        prm.rhoPsi = get<double>(oc, "rho_psi");
        prm.floorR = get<double>(oc, "floor_R");
        prm.floorPsi = get<double>(oc, "floor_psi");
        prm.ceilR = tolOr(oc, "ceil_R");
        prm.ceilPsi = tolOr(oc, "ceil_psi");
        prm.initialTolR = tolOr(oc, "initial_tau_R");
        prm.initialTolPsi = tolOr(oc, "initial_tau_psi");
        prm.maxStateTries = get<int>(oc, "max_state_tries");
        prm.maxAdjointTries = get<int>(oc, "max_adjoint_tries");
        opt.oracle.gamma = parseGamma(oc.at("gamma"));
    } else {
        throw ConfigError("unknown oracle type '" + otype + "' (artea | fixed_tolerance | direct)");
    }

    // ---- direction ----
    const json& dc = c.at("direction");
    const std::string dtype = get<std::string>(dc, "type");
    if (dtype == "steepest_descent") {
        opt.direction.kind = DirectionOptions::Kind::SteepestDescent;
    } else if (dtype == "bfgs") {
        opt.direction.kind = DirectionOptions::Kind::Bfgs;
        optim::BfgsOptions& b = opt.direction.bfgs;
        const std::string cur = get<std::string>(dc, "curvature");
        if (cur == "skip_if_not_positive")
            b.curvature = optim::CurvaturePolicy::SkipIfNotPositive;
        else if (cur == "noise_aware_skip")
            b.curvature = optim::CurvaturePolicy::NoiseAwareSkip;
        else if (cur == "powell_damping")
            b.curvature = optim::CurvaturePolicy::PowellDamping;
        else if (cur == "legacy_heuristic")
            b.curvature = optim::CurvaturePolicy::LegacyHeuristic;
        else
            throw ConfigError(
                "direction.curvature: skip_if_not_positive | noise_aware_skip | powell_damping | legacy_heuristic");
        b.kappa = dc.value("kappa", b.kappa);
        b.powellDelta = dc.value("powell_delta", b.powellDelta);
        const std::string h0 = get<std::string>(dc, "h0");
        require(h0 == "identity" || h0 == "shanno_phua", "direction.h0: identity | shanno_phua");
        b.h0 = h0 == "identity" ? optim::InitialScaling::Identity : optim::InitialScaling::ShannoPhua;
        b.resetAfterFallbacks = get<int>(dc, "reset_after_fallbacks");
    } else {
        throw ConfigError("unknown direction type '" + dtype + "' (steepest_descent | bfgs)");
    }
    opt.direction.h8 = parseH8(dc.at("h8"));

    // ---- step ----
    const json& sc = c.at("step");
    const std::string stype = get<std::string>(sc, "type");
    require(stype == "constant" || stype == "diminishing" || stype == "theory",
            "step.type: constant | diminishing | theory");
    StepOptions& so = opt.step;
    so.kind = stype == "constant" ? StepOptions::Kind::Constant
        : stype == "diminishing"  ? StepOptions::Kind::Diminishing
                                  : StepOptions::Kind::Theory;
    so.b = sc.value("b", 1.0);
    if (so.kind == StepOptions::Kind::Theory) {
        if (sc.contains("zeta") && sc["zeta"].is_number()) so.zeta = sc["zeta"].get<double>();
        const json& th = sc.at("theta");
        if (th.is_string())
            require(th.get<std::string>() == "auto", "step.theta: number in (0, 1) or 'auto'");
        else
            so.theta = th.get<double>();
        const json ad = sc.value("adapt", json(true));
        if (ad.is_string())
            require(ad.get<std::string>() == "auto", "step.adapt: true | false | 'auto'");
        else
            so.adapt = ad.get<bool>();
        const json& L = sc.at("lipschitz");
        if (L.is_number())
            so.lipschitz = L.get<double>();
        else
            require(L.get<std::string>() == "hessian", "step.lipschitz: number | hessian");
    } else if (!sc.at("t").is_string()) {
        so.t = sc.at("t").get<double>();
    } else {
        require(sc["t"].get<std::string>() == "auto", "step.t: number or 'auto'");
    }
    so.checkAdmissible = sc.value("check_admissible", false);

    const json& st = c.at("stop");
    opt.stop.gradTol = get<double>(st, "grad_tol");
    opt.stop.maxIters = get<long>(st, "max_iters");
    opt.stop.maxSeconds = get<double>(st, "max_time");
    opt.stop.divergenceFactor = get<double>(st, "divergence_factor");
    opt.stop.stopIfNotCertified = get<bool>(st, "stop_if_not_certified");
    if (st.value("discrepancy", false)) {
        const json data = c.value("data", json::object());
        require(data.contains("delta_value") && data["delta_value"].get<double>() > 0.0,
                "stop.discrepancy needs noisy data (data.noise > 0)");
        opt.stop.discrepancy = data.value("tau", 1.1) * data["delta_value"].get<double>();
    }
    return opt;
}

problems::TikhonovOptions tikhonovFromJson(const json& c, const Vec& z0) {
    problems::TikhonovOptions t;
    const json r = c.value("regularization", json::object());
    if (r.contains("alpha_value"))
        t.alpha = r["alpha_value"].get<double>();
    else if (r.contains("alpha") && r["alpha"].is_number())
        t.alpha = r["alpha"].get<double>();
    require(t.alpha >= 0.0, "regularization.alpha must be >= 0");
    const std::string op = r.value("operator", std::string("identity"));
    require(op == "identity" || op == "first_difference", "regularization.operator: identity | first_difference");
    t.op = op == "identity" ? problems::TikhonovOptions::Operator::Identity
                            : problems::TikhonovOptions::Operator::FirstDifference;
    const json pr = r.value("prior", json("z0"));
    if (pr.is_array()) {
        t.prior = pr.get<Vec>();
        require(t.prior.size() == z0.size(), "regularization.prior has the wrong dimension");
    } else {
        const std::string s = pr.get<std::string>();
        require(s == "z0" || s == "zero", "regularization.prior: z0 | zero | [values]");
        if (s == "z0") t.prior = z0;
    }
    return t;
}

DiscrepancyOptions discrepancyFromJson(const json& c, const Vec& z0, double delta) {
    const json r = c.value("regularization", json::object());
    DiscrepancyOptions d;
    d.delta = delta;
    d.tau = c.at("data").value("tau", 1.1);
    d.alpha0 = r.value("alpha0", 1.0);
    d.factor = r.value("factor", 0.5);
    d.maxSteps = r.value("max_steps", 40);
    d.continuation = r.value("continuation", true);
    d.regularization = tikhonovFromJson(c, z0);
    return d;
}

void finishBuild(Experiment& e, double alpha) {
    problems::TikhonovOptions t = tikhonovFromJson(e.config, e.z0);
    t.alpha = alpha;
    if (alpha > 0.0) {
        e.problem = problems::tikhonov(e.data, t);
        e.config["regularization"]["alpha_value"] = alpha;
    } else {
        e.problem = e.data;
    }
    Options options = optionsFromJson(e.config);
    options.stop.interrupt = e.interrupt;
    e.minimizer = std::make_unique<Minimizer>(e.problem, std::move(options));
    e.alphaByDiscrepancy = false;
    // resolved values written back, so that a run's own configuration can be re-run
    const optim::StepRule& step = e.minimizer->step();
    if (step.kind == optim::StepRule::Kind::Theory) {
        e.config["step"]["theta_value"] = step.theta;
        e.config["step"]["adapt_value"] = step.adapt;
        e.config["step"]["zeta_value"] = step.zeta;
        e.config["step"]["factor_value"] = step.factor;
    } else {
        e.config["step"]["t_value"] = step.t;
    }
}

Experiment build(const json& c, std::function<void()> interrupt) {
    Experiment e;
    e.interrupt = std::move(interrupt);
    e.config = c;
    const auto prob = buildProblem(c.at("problem"));
    e.z0 = get<Vec>(c, "z0");
    require(e.z0.size() == prob->designDim(), "z0 has the wrong dimension for this problem");
    // noisy data: replaces the problem's data before anything else sees it
    const json data = c.value("data", json::object());
    if (const double level = data.value("noise", 0.0); level > 0.0) {
        e.noise = addNoise(*prob, level, data.value("seed", std::uint64_t{1}));
        e.config["data"]["delta_value"] = e.noise.delta;
    }
    e.data = prob;
    const json reg = c.value("regularization", json::object());
    const bool byDiscrepancy = reg.contains("alpha") && reg["alpha"].is_string() && !reg.contains("alpha_value");
    if (byDiscrepancy) {
        require(reg["alpha"].get<std::string>() == "discrepancy", "regularization.alpha: number | discrepancy");
        require(e.noise.delta > 0.0, "regularization.alpha = discrepancy needs noisy data (data.noise > 0)");
        e.alphaByDiscrepancy = true;
        e.problem = e.data;
        return e;  // the runner chooses alpha, then calls finishBuild
    }
    finishBuild(e, tikhonovFromJson(c, e.z0).alpha);
    return e;
}

}  // namespace simopt::app
