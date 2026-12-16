#include "simopt/oracle/calibrated_gamma.hpp"

#include <algorithm>
#include <cmath>
#include <format>

namespace simopt::oracle {

CalibratedGamma::CalibratedGamma(Options o) : o_(std::move(o)), gap_(o_.firstProbeGap) {
    require(o_.safety > 0 && o_.safety < 1, "calibrated gamma: zeta_safety must be in (0,1)");
    require(o_.dMargin >= 1, "calibrated gamma: d_margin must be >= 1");
    require(o_.feedbackTarget > 0 && o_.feedbackTarget <= 1, "calibrated gamma: feedback_target must be in (0,1]");
    require(o_.firstProbeGap >= 1 && o_.probeGrowth >= 1, "calibrated gamma: bad probe schedule");
    require(o_.looseFactor > 0 && o_.looseFactor < 1, "calibrated gamma: loose_factor must be in (0,1)");
    require(o_.costSplit == "measured" || o_.costSplit == "equal",
            "calibrated gamma: cost_split must be measured | equal");
}

void CalibratedGamma::runProbe(const OracleRequest& req, ProbeContext& probe) {
    const double fR = probe.floorR(), fP = probe.floorPsi();
    const double tight = 1.0;  // multiples of the floor
    auto decades = [](double from, double to) { return std::max(1e-3, std::log10(from / to)); };

    // 1) cold state: initial residual only (zero iterations), to place the loose tolerance
    ProbeRequest r0;
    r0.tauR = 1e300;
    r0.resetState = true;
    r0.skipAdjoint = true;
    const GradientSample s0 = probe.sample(req.z, r0);
    // a solver that does not report its initial residual was stopped before its first iteration by
    // the tolerance above, so its final residual is the initial one
    const double R0 = std::isfinite(s0.stateInitialResidual) ? s0.stateInitialResidual : s0.stateResidual;
    const double tauLooseR = std::pow(R0, 1.0 - o_.looseFactor) * std::pow(fR, o_.looseFactor);

    // 2) loose state (continued from the cold start), tight cold adjoint
    ProbeRequest r1;
    r1.tauR = std::max(tauLooseR, fR);
    r1.tauPsi = tight * fP;
    r1.resetAdjoint = true;
    const GradientSample sR = probe.sample(req.z, r1);
    double r0Psi = sR.adjointInitialResidual;
    if (!std::isfinite(r0Psi)) {  // not reported: a cold adjoint with zero iterations, as for the state
        ProbeRequest ra = r1;
        ra.tauPsi = 1e300;
        r0Psi = probe.sample(req.z, ra).adjointResidual;
        ra.tauPsi = r1.tauPsi;
        ra.resetAdjoint = false;
        probe.sample(req.z, ra);  // back to the tight adjoint
    }

    // 3) tight state (continued), tight adjoint (continued): reference gradient g*
    ProbeRequest r2;
    r2.tauR = tight * fR;
    r2.tauPsi = tight * fP;
    const GradientSample sStar = probe.sample(req.z, r2);

    // 4) loose cold adjoint at the tight state
    ProbeRequest r3;
    r3.tauR = tight * fR;
    r3.resetAdjoint = true;
    r3.tauPsi = std::max(std::pow(std::max(r0Psi, fP), 1.0 - o_.looseFactor) * std::pow(fP, o_.looseFactor), fP);
    const GradientSample sP = probe.sample(req.z, r3);
    if (!(s0.ok && sR.ok && sStar.ok && sP.ok)) return;

    gStar_ = sStar.gradNorm;
    gStarVec_ = sStar.grad;
    const double eR = norm2(sR.grad - sStar.grad), eP = norm2(sP.grad - sStar.grad);
    if (sR.stateResidual > 0 && std::isfinite(eR)) dR_ = std::max(dR_, eR / sR.stateResidual);
    if (sP.adjointResidual > 0 && std::isfinite(eP)) dPsi_ = std::max(dPsi_, eP / sP.adjointResidual);

    // cost per decade from the cold solves: state = steps 2+3, adjoint = step 4 (cold to loose)
    // plus step 2 (cold to tight)
    const double secR = sR.stateSeconds + sStar.stateSeconds;
    const double decR = decades(R0, sStar.stateResidual);
    const double secP = sR.adjointSeconds + sP.adjointSeconds;
    const double decP = decades(std::max(r0Psi, fP), sR.adjointResidual) +
        decades(std::max(std::isfinite(sP.adjointInitialResidual) ? sP.adjointInitialResidual : r0Psi, fP),
                sP.adjointResidual);
    const double aR = secR / decR, aP = secP / decP;
    // exponential average across probes (timings of tiny solves are noisy)
    secPerDecR_ = probes_ == 0 ? aR : 0.5 * (secPerDecR_ + aR);
    secPerDecPsi_ = probes_ == 0 ? aP : 0.5 * (secPerDecPsi_ + aP);
    if (o_.costSplit == "measured" && secPerDecR_ + secPerDecPsi_ > 0)
        wR_ = std::clamp(secPerDecR_ / (secPerDecR_ + secPerDecPsi_), 0.05, 0.95);
    else
        wR_ = 0.5;
    ++probes_;
}

ToleranceTargets CalibratedGamma::targets(const OracleRequest& req, ProbeContext& probe) {
    const bool probeNow = req.k >= nextProbe_;
    if (probeNow) {
        runProbe(req, probe);
        nextProbe_ = req.k + static_cast<long>(std::lround(gap_));
        gap_ *= o_.probeGrowth;
        zeta_ = o_.safety * req.zeta;
        setGammas(true);
        feedbackPending_ = o_.errorFeedback && !gStarVec_.empty();
    }
    ToleranceTargets t{g1_, g2_, {}, {}};
    if (req.k == 0 && std::isfinite(gStar_)) {  // no g~_{-1}: use the probe's reference gradient
        t.tauR0 = 0.5 * g1_ * gStar_;
        t.tauPsi0 = 0.5 * g2_ * gStar_;
    }
    return t;
}

void CalibratedGamma::setGammas(bool limitChange) {
    const double DR = std::max(o_.dMargin * scale_ * dR_, 1e-300);
    const double DP = std::max(o_.dMargin * scale_ * dPsi_, 1e-300);
    double n1 = std::clamp(zeta_ * wR_ / DR, o_.gammaMin, o_.gammaMax);
    double n2 = std::clamp(zeta_ * (1.0 - wR_) / DP, o_.gammaMin, o_.gammaMax);
    if (limitChange && std::isfinite(g1_)) {  // limited change per probe, to avoid oscillation
        n1 = std::clamp(n1, g1_ / o_.maxChange, g1_ * o_.maxChange);
        n2 = std::clamp(n2, g2_ / o_.maxChange, g2_ * o_.maxChange);
    }
    g1_ = n1;
    g2_ = n2;
}

void CalibratedGamma::observe(const OracleResult& r) {
    if (!feedbackPending_) return;
    feedbackPending_ = false;
    if (!r.ok || r.grad.size() != gStarVec_.size()) return;
    const double bound = o_.dMargin * scale_ * (dR_ * r.stats.stateResidual + dPsi_ * r.stats.adjointResidual);
    const double err = norm2(r.grad - gStarVec_);
    if (!(bound > 0) || !std::isfinite(err)) return;
    const double beta = err / bound / o_.feedbackTarget;
    const double f = beta > 1.0 ? beta : std::sqrt(beta);
    scale_ *= std::clamp(f, 1.0 / o_.maxChange, o_.maxChange);
    setGammas(false);
}

std::string CalibratedGamma::describe() const {
    return std::format("calibrated(safety={:g},margin={:g},split={},K={},r={:g},feedback={:d})", o_.safety, o_.dMargin,
                       o_.costSplit, o_.firstProbeGap, o_.probeGrowth, o_.errorFeedback);
}

}  // namespace simopt::oracle
