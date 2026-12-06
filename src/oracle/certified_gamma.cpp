#include "simopt/oracle/certified_gamma.hpp"

#include <algorithm>
#include <cmath>
#include <format>

namespace simopt::oracle {

CertifiedGamma::CertifiedGamma(const problems::Problem& p, Options o) : p_(p), o_(std::move(o)) {
    require(o_.safety > 0 && o_.safety < 1, "certified gamma: zeta_safety must be in (0,1)");
    require(o_.costSplit == "work" || o_.costSplit == "measured" || o_.costSplit == "equal",
            "certified gamma: cost_split must be work | measured | equal");
    require(p_.providesErrorConstants(),
            "certified gamma: the problem '" + p_.name() + "' does not provide error constants");
}

ToleranceTargets CertifiedGamma::targets(const OracleRequest& req, ProbeContext& probe) {
    // constants valid at req.z: the anchor's own (z-independent), the perturbation bounds around
    // the anchor while they inflate the anchor's constants by at most max_inflation, else new
    // constants at req.z (which becomes the anchor)
    std::optional<problems::ErrorConstants> cur;
    if (have_) {
        if (!c_.dependsOnZ) {
            cur = c_;
        } else if (c_.near) {
            cur = c_.near(req.z);
            const double f = 1.0 + o_.maxInflation;
            if (cur && (cur->state > f * c_.state || cur->adjoint > f * c_.adjoint ||
                        cur->quadratic > f * f * c_.quadratic))
                cur.reset();
        } else if (req.z == zc_) {
            cur = c_;
        }
    }
    if (!cur) {
        const Stopwatch sw;
        const auto c = p_.errorConstants(req.z);
        const double t = sw.seconds();
        constantsSeconds_ += t;
        probe.chargeOverhead(t);
        require(c.has_value() && c->state > 0 && c->adjoint > 0, "certified gamma: invalid error constants");
        c_ = *c;
        zc_ = req.z;
        have_ = true;
        ++recomputations_;
        cur = c_;
    }
    cur_ = *cur;
    cur_.near = nullptr;
    const double zeta = o_.safety * req.zeta;
    const double zh = zeta / (1.0 + zeta);
    double g1 = zh * wR_ / cur_.state, g2 = zh * (1.0 - wR_) / cur_.adjoint;
    if (cur_.quadratic > 0.0) {
        gBound_ = 2.0 * std::max(std::isfinite(req.prevGradNorm) ? req.prevGradNorm : 0.0,
                                 std::isfinite(cur_.gradNorm) ? cur_.gradNorm : 0.0);
        // s zh + s^2 Qc <= zh, Qc = q g1 (sGain g1 + g2) gBound
        const double Qc = cur_.quadratic * g1 * (cur_.stateGain * g1 + g2) * gBound_;
        if (Qc > 0.0) {
            const double s = (-zh + std::sqrt(zh * zh + 4.0 * Qc * zh)) / (2.0 * Qc);
            g1 *= s;
            g2 *= s;
        }
    }
    return {g1, g2, {}, {}};
}

void CertifiedGamma::observe(const OracleResult& r) {
    if (!r.ok) return;
    if (cur_.quadratic > 0.0 && r.gradNorm > gBound_) ++misses_;
    if (o_.costSplit == "equal") return;
    const bool work = o_.costSplit == "work";
    secR_ += work ? r.stats.stateWork : r.stats.stateSeconds;
    secPsi_ += work ? r.stats.adjointWork : r.stats.adjointSeconds;
    if (secR_ > 0 && secPsi_ > 0)
        wR_ = std::clamp(secR_ / (secR_ + secPsi_), 0.05, 0.95);
}

std::string CertifiedGamma::describe() const {
    return std::format("certified(safety={:g},split={},max_inflation={:g},D_R={:g},D_psi={:g})", o_.safety,
                       o_.costSplit, o_.maxInflation, c_.state, c_.adjoint);
}

}  // namespace simopt::oracle
