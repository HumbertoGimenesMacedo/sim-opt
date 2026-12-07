#include "simopt/oracle/artea.hpp"

#include <algorithm>
#include <cmath>
#include <format>

namespace simopt::oracle {

namespace {
/// Cost of a solve for the work-based error split: the solver's flop count, or its iteration
/// count when the solver does not report work (user problems may leave SolveReport::work at 0).
double workOf(const SolveReport& r) { return r.work > 0 ? r.work : static_cast<double>(r.iters); }
}  // namespace

// ---------------------------------------------------------------- tolerance controllers

FixedGamma::FixedGamma(double g1, double g2) : g1_(g1), g2_(g2) {
    require(g1 > 0 && g2 > 0, "fixed gamma: gamma1 and gamma2 must be > 0");
}

std::string FixedGamma::describe() const { return std::format("fixed({:g},{:g})", g1_, g2_); }

ScheduledGamma::ScheduledGamma(double g1, double g2, std::function<double(int)> phi, std::string label)
    : g1_(g1), g2_(g2), phi_(std::move(phi)), label_(std::move(label)) {
    require(g1 > 0 && g2 > 0, "scheduled gamma: gamma1 and gamma2 must be > 0");
}

ToleranceTargets ScheduledGamma::targets(const OracleRequest& req, ProbeContext&) {
    const double f = phi_(req.k);
    return {g1_ * f, g2_ * f, {}, {}};
}

// ---------------------------------------------------------------- reference gradient

ReferenceGradient referenceGradient(const problems::Problem& p, const Vec& z, double tol, bool allowDirect) {
    ReferenceGradient r;
    auto ws = p.makeWorkspace();
    if (allowDirect && p.providesExactSolve() && p.solveExact(z, *ws)) {
        p.reducedGradient(z, *ws, r.grad);
        r.gradNorm = norm2(r.grad);
        r.objective = p.objective(z, *ws);
        r.direct = true;
        r.ok = std::isfinite(r.gradNorm) && std::isfinite(r.objective);
        if (r.ok) return r;
        r = ReferenceGradient{};
        ws = p.makeWorkspace();
    }
    SolveControl ctl;
    ctl.tol = tol;
    const SolveReport s = p.solveState(z, ctl, *ws);
    const SolveReport a = p.solveAdjoint(z, ctl, *ws);
    r.ok = s.usable() && a.usable();
    p.reducedGradient(z, *ws, r.grad);
    r.gradNorm = norm2(r.grad);
    r.objective = p.objective(z, *ws);
    r.stateResidual = s.residual;
    r.adjointResidual = a.residual;
    return r;
}

// ---------------------------------------------------------------- ARTEA

ArteaOracle::ArteaOracle(const problems::Problem& p, std::unique_ptr<ToleranceController> ctl, ArteaParams prm)
    : problem_(p), ws_(p.makeWorkspace()), ctl_(std::move(ctl)), prm_(prm) {
    require(prm_.rhoR > 0 && prm_.rhoR < 1 && prm_.rhoPsi > 0 && prm_.rhoPsi < 1, "artea: rho must be in (0,1)");
    require(prm_.floorR > 0 && prm_.floorPsi > 0, "artea: floors must be > 0");
    require(prm_.maxStateTries >= 1 && prm_.maxAdjointTries >= 1, "artea: max tries must be >= 1");
}

GradientSample ArteaOracle::sample(const Vec& z, const ProbeRequest& r) {
    if (!probeWs_) probeWs_ = problem_.makeWorkspace();
    problems::Workspace& w = *probeWs_;
    if (r.resetState) problem_.resetWarmStart(w, problems::Equation::State);
    if (r.resetAdjoint) problem_.resetWarmStart(w, problems::Equation::Adjoint);
    GradientSample s;
    SolveControl c;
    c.maxIters = prm_.solverMaxIters;
    c.tol = r.tauR;
    const SolveReport rs = problem_.solveState(z, c, w);
    s.stateResidual = rs.residual;
    s.stateInitialResidual = rs.initialResidual;
    s.stateSeconds = rs.seconds;
    s.stateIters = rs.iters;
    s.ok = rs.usable();
    if (!r.skipAdjoint && s.ok) {
        c.tol = r.tauPsi;
        const SolveReport ra = problem_.solveAdjoint(z, c, w);
        s.ok = ra.usable();
        problem_.reducedGradient(z, w, s.grad);
        s.gradNorm = norm2(s.grad);
        s.adjointResidual = ra.residual;
        s.adjointInitialResidual = ra.initialResidual;
        s.adjointSeconds = ra.seconds;
        s.adjointIters = ra.iters;
        ++probeStats_.probeGradients;
    }
    probeStats_.probeSeconds += s.stateSeconds + s.adjointSeconds;
    return s;
}

void ArteaOracle::evaluateInto(const OracleRequest& req, OracleResult& out) {
    Stopwatch sw;
    probeStats_ = OracleStats{};
    const ToleranceTargets tg = ctl_->targets(req, *this);
    const double g1 = tg.gamma1, g2 = tg.gamma2;

    out.reset();
    OracleStats& st = out.stats;
    st.gamma1 = g1;
    st.gamma2 = g2;
    st.probeGradients = probeStats_.probeGradients;
    st.probeSeconds = probeStats_.probeSeconds;

    // ---- tau_{R,k}^{(0)}, tau_{psi,k}^{(0)} (lines 1-5, 9-13) with the Obs. 4.3 ceiling ----
    double tauR0, tauPsi0;
    if (req.k == 0 || !std::isfinite(req.prevGradNorm)) {
        tauR0 = tg.tauR0 ? *tg.tauR0 : (std::isfinite(prm_.initialTolR) ? prm_.initialTolR : g1);
        tauPsi0 = tg.tauPsi0 ? *tg.tauPsi0 : (std::isfinite(prm_.initialTolPsi) ? prm_.initialTolPsi : g2);
        if (!std::isfinite(ceilR_)) ceilR_ = std::isfinite(prm_.ceilR) ? prm_.ceilR : tauR0;
        if (!std::isfinite(ceilPsi_)) ceilPsi_ = std::isfinite(prm_.ceilPsi) ? prm_.ceilPsi : tauPsi0;
    } else {
        tauR0 = tg.tauR0 ? *tg.tauR0 : std::min(ceilR_, 0.5 * g1 * req.prevGradNorm);
        tauPsi0 = tg.tauPsi0 ? *tg.tauPsi0 : std::min(ceilPsi_, 0.5 * g2 * req.prevGradNorm);
    }
    tauR0 = std::max(prm_.floorR, tauR0);
    tauPsi0 = std::max(prm_.floorPsi, tauPsi0);

    SolveControl ctl;
    ctl.maxIters = prm_.solverMaxIters;
    double tauR = tauR0;
    bool stateAccepted = false, adjointAccepted = false;
    double g = kNaN;

    for (int i = 0;; ++i) {                                    // ---- state loop (lines 7-33)
        ctl.tol = tauR;
        const SolveReport rs = problem_.solveState(req.z, ctl, *ws_);
        ++st.stateSolves;
        st.stateIters += rs.iters;
        st.stateSeconds += rs.seconds;
        st.stateWork += workOf(rs);
        st.stateResidual = rs.residual;
        st.tauR = tauR;
        if (!rs.usable()) {
            out.ok = false;
            break;
        }

        double tauPsi = tauPsi0;                               // reset for every new state (line 9)
        adjointAccepted = false;
        for (int j = 0;; ++j) {                                // ---- adjoint loop (lines 15-26)
            ctl.tol = tauPsi;
            const SolveReport ra = problem_.solveAdjoint(req.z, ctl, *ws_);
            ++st.adjointSolves;
            st.adjointIters += ra.iters;
            st.adjointSeconds += ra.seconds;
            st.adjointWork += workOf(ra);
            st.adjointResidual = ra.residual;
            st.tauPsi = tauPsi;
            if (!ra.usable()) {
                out.ok = false;
                break;
            }
            problem_.reducedGradient(req.z, *ws_, out.grad);
            g = norm2(out.grad);
            if (ra.residual <= g2 * g) {
                adjointAccepted = true;
                break;
            }   // line 21
            const double next = std::max(prm_.floorPsi, prm_.rhoPsi * g2 * g);
            // Obs. 4.3: stop after maxAdjointTries, or when the floor makes a retry pointless
            if (j + 1 >= prm_.maxAdjointTries || (next >= tauPsi && ra.converged())) break;
            tauPsi = next;
        }
        if (!out.ok) break;
        if (rs.residual <= g1 * g) {
            stateAccepted = true;
            break;
        }          // line 28
        const double next = std::max(prm_.floorR, prm_.rhoR * g1 * g);
        if (i + 1 >= prm_.maxStateTries || (next >= tauR && rs.converged())) break;
        tauR = next;
    }
    out.gradNorm = g;
    out.certified = out.ok && stateAccepted && adjointAccepted;
    st.seconds = sw.seconds();
    ctl_->observe(out);
}

// ---------------------------------------------------------------- fixed tolerance

FixedToleranceOracle::FixedToleranceOracle(const problems::Problem& p, double tauR, double tauPsi, long maxIters)
    : problem_(p), ws_(p.makeWorkspace()), tauR_(tauR), tauPsi_(tauPsi), maxIters_(maxIters) {
    require(tauR > 0 && tauPsi > 0, "fixed tolerance oracle: tolerances must be > 0");
}

void FixedToleranceOracle::evaluateInto(const OracleRequest& req, OracleResult& out) {
    Stopwatch sw;
    out.reset();
    OracleStats& st = out.stats;
    SolveControl ctl;
    ctl.maxIters = maxIters_;
    ctl.tol = tauR_;
    const SolveReport rs = problem_.solveState(req.z, ctl, *ws_);
    ctl.tol = tauPsi_;
    const SolveReport ra = rs.usable() ? problem_.solveAdjoint(req.z, ctl, *ws_) : SolveReport{};
    st.stateSolves = 1;
    st.adjointSolves = rs.usable() ? 1 : 0;
    st.stateIters = rs.iters;
    st.adjointIters = ra.iters;
    st.stateSeconds = rs.seconds;
    st.adjointSeconds = ra.seconds;
    st.stateWork = workOf(rs);
    st.adjointWork = workOf(ra);
    st.stateResidual = rs.residual;
    st.adjointResidual = ra.residual;
    st.tauR = tauR_;
    st.tauPsi = tauPsi_;
    out.ok = rs.usable() && ra.usable();
    if (out.ok) {
        problem_.reducedGradient(req.z, *ws_, out.grad);
        out.gradNorm = norm2(out.grad);
    }
    out.certified = out.ok && rs.converged() && ra.converged();
    st.seconds = sw.seconds();
}

// ---------------------------------------------------------------- direct

DirectOracle::DirectOracle(const problems::Problem& p) : problem_(p), ws_(p.makeWorkspace()) {
    require(p.providesExactSolve(), "direct oracle: the problem '" + p.name() + "' has no direct solver (solveExact)");
}

void DirectOracle::evaluateInto(const OracleRequest& req, OracleResult& out) {
    Stopwatch sw;
    out.reset();
    OracleStats& st = out.stats;
    out.ok = problem_.solveExact(req.z, *ws_);
    st.stateSolves = st.adjointSolves = 1;
    if (out.ok) {
        problem_.reducedGradient(req.z, *ws_, out.grad);
        out.gradNorm = norm2(out.grad);
        out.ok = std::isfinite(out.gradNorm);
    }
    out.certified = out.ok;
    st.seconds = sw.seconds();
    st.stateSeconds = st.seconds;  // state and adjoint are not timed apart
}

}  // namespace simopt::oracle
