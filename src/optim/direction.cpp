#include "simopt/optim/direction.hpp"

#include <algorithm>
#include <cmath>
#include <format>
#include <limits>

namespace simopt::optim {

void SteepestDescent::propose(const IterState& it, Vec& s) {
    s.resize(it.grad.size());
    for (std::size_t i = 0; i < s.size(); ++i) s[i] = -it.grad[i];
}

// ---------------------------------------------------------------- BFGS

Bfgs::Bfgs(std::size_t n, BfgsOptions opt) : n_(n), opt_(opt), H_(Mat::identity(n)), Hy_(n) {
    require(n >= 1, "bfgs: dimension must be >= 1");
    require(opt_.kappa > 0 && opt_.eps > 0, "bfgs: kappa and eps must be > 0");
    require(opt_.powellDelta > 0 && opt_.powellDelta < 1, "bfgs: powell delta must be in (0,1)");
}

void Bfgs::propose(const IterState& it, Vec& s) {
    if (steepestNext_) {  // LegacyHeuristic after a skipped update
        steepestNext_ = false;
        usedSteepest_ = true;
        s.resize(n_);
        for (std::size_t i = 0; i < n_; ++i) s[i] = -it.grad[i];
        return;
    }
    H_.multiply(it.grad, s);
    for (double& v : s) v = -v;
}

void Bfgs::update(const Vec& s, const Vec& y) {
    // H+ = H - rho (H y s' + s y'H) + (rho^2 y'Hy + rho) s s'   (expanded form of (I-rho s y')H(I-rho y s') + rho s s')
    H_.multiply(y, Hy_);
    const double sy = dot(s, y);
    const double rho = 1.0 / sy;
    const double yHy = dot(y, Hy_);
    const double coef = rho * rho * yHy + rho;
    for (std::size_t i = 0; i < n_; ++i)
        for (std::size_t j = 0; j < n_; ++j) H_(i, j) += -rho * (Hy_[i] * s[j] + s[i] * Hy_[j]) + coef * s[i] * s[j];
    H_.symmetrize();
    ++updates_;
}

void Bfgs::observe(const Vec& s, const Vec& y, const PairInfo& info) {
    const double sy = dot(s, y);
    const double ns = norm2(s), ny = norm2(y);
    if (!(ns > 0) || !std::isfinite(sy)) {
        ++skips_;
        return;
    }

    if (opt_.h0 == InitialScaling::ShannoPhua && !scaled_ && sy > 0 && ny > 0) {
        const double gamma = sy / (ny * ny);
        H_ = Mat(n_, gamma);
        scaled_ = true;
    }
    switch (opt_.curvature) {
        case CurvaturePolicy::SkipIfNotPositive:
            if (sy > opt_.eps * ns * ny)
                update(s, y);
            else
                ++skips_;
            break;
        case CurvaturePolicy::NoiseAwareSkip: {
            // ||e_k|| <= zeta ||grad F|| <= zeta/(1-zeta) ||g~||, so the gradient error can change
            // s'y by at most ||s|| zeta/(1-zeta) (||g~_k|| + ||g~_{k+1}||): trust only pairs above it.
            const double z = std::clamp(info.zeta, 0.0, 0.999);
            const double noise = opt_.kappa * ns * z / (1.0 - z) * (info.gradNorm + info.prevGradNorm);
            if (sy > std::max(noise, opt_.eps * ns * ny))
                update(s, y);
            else
                ++skips_;
            break;
        }
        case CurvaturePolicy::PowellDamping: {
            // Dual (inverse) form: damp s, not y. Requires s~'y >= delta y'Hy.
            H_.multiply(y, Hy_);
            const double yHy = dot(y, Hy_);
            if (!(yHy > 0)) {
                ++skips_;
                break;
            }
            Vec st = s;
            if (sy < opt_.powellDelta * yHy) {
                const double theta = (1.0 - opt_.powellDelta) * yHy / (yHy - sy);
                for (std::size_t i = 0; i < n_; ++i) st[i] = theta * s[i] + (1.0 - theta) * Hy_[i];
            }
            if (dot(st, y) > opt_.eps * norm2(st) * ny)
                update(st, y);
            else
                ++skips_;
            break;
        }
        case CurvaturePolicy::LegacyHeuristic: {
            H_.multiply(y, Hy_);
            const double yHy = dot(y, Hy_);
            if (yHy <= 1e-16) {
                ++skips_;
                break;
            }  // keep H and its direction
            const double r = std::clamp(sy / yHy, 0.0, 1.0);
            const double fac = 0.2 + (0.85 - 0.2) * (1.0 - r) * (1.0 - r);
            Vec yt = y;
            double syt = sy;
            if (sy < fac * yHy) {
                const double den = yHy - sy;
                const double theta = den > 1e-12 ? (1.0 - fac) * yHy / den : 1.0;
                for (std::size_t i = 0; i < n_; ++i) yt[i] = theta * y[i] + (1.0 - theta) * Hy_[i];
                syt = dot(s, yt);
            }
            if (syt > opt_.eps * ns * norm2(yt)) {
                update(s, yt);
            } else {
                ++skips_;
                steepestNext_ = true;
                if (opt_.resetAfterFallbacks > 0 && ++consecutiveFallbacks_ >= opt_.resetAfterFallbacks) {
                    H_ = Mat::identity(n_);
                    consecutiveFallbacks_ = 0;
                    ++resets_;
                }
            }
            break;
        }
    }
}

void Bfgs::feedback(bool fallback) {
    if (opt_.curvature == CurvaturePolicy::LegacyHeuristic) {  // counts skips and fallbacks; resets at skips
        if (usedSteepest_)
            usedSteepest_ = false;
        else if (fallback)
            ++consecutiveFallbacks_;
        else
            consecutiveFallbacks_ = 0;
        return;
    }
    if (!fallback) {
        consecutiveFallbacks_ = 0;
        return;
    }
    if (opt_.resetAfterFallbacks > 0 && ++consecutiveFallbacks_ >= opt_.resetAfterFallbacks) {
        H_ = Mat::identity(n_);
        scaled_ = false;
        consecutiveFallbacks_ = 0;
        ++resets_;
    }
}

std::string Bfgs::describe() const {
    std::string curvature;
    switch (opt_.curvature) {
        case CurvaturePolicy::SkipIfNotPositive:
            curvature = "skip_if_not_positive";
            break;
        case CurvaturePolicy::NoiseAwareSkip:
            curvature = std::format("noise_aware_skip,kappa={:g}", opt_.kappa);
            break;
        case CurvaturePolicy::PowellDamping:
            curvature = std::format("powell_damping,delta={:g}", opt_.powellDelta);
            break;
        case CurvaturePolicy::LegacyHeuristic:
            curvature = "legacy_heuristic";
            break;
    }
    return std::format("bfgs(curvature={},h0={},reset={})", curvature,
                       opt_.h0 == InitialScaling::Identity ? "identity" : "shanno_phua", opt_.resetAfterFallbacks);
}

// ---------------------------------------------------------------- H.8 safeguard

H8Safeguard::H8Safeguard(std::unique_ptr<DirectionRule> inner, H8Params p) : inner_(std::move(inner)), p_(p) {
    require(p_.c1p > 0 && p_.c2p > 0 && p_.c1p <= p_.c2p, "h8: need 0 < c1' <= c2'");
    require(p_.c3 >= 0 && p_.c3 <= p_.c2p, "h8: need 0 <= c3 <= c2'");
}

void H8Safeguard::propose(const IterState& it, Vec& s) {
    inner_->propose(it, s);
    const double g = it.gradNorm;
    const double g2 = g * g;
    // (5.10a) up to rounding: -g~ itself meets it with equality when c1' = 1
    constexpr double kRound = 64 * std::numeric_limits<double>::epsilon();
    auto descentOk = [&](const Vec& d) { return -dot(it.grad, d) >= p_.c1p * g2 * (1.0 - kRound); };

    double ns = norm2(s);
    bool ok = std::isfinite(ns) && ns > 0.0 && allFinite(s);
    if (ok && p_.test == H8Params::TestPoint::BeforeLength) ok = descentOk(s);
    if (ok) {
        double scale = 1.0;
        if (p_.length == H8Params::Length::Normalize)
            scale = p_.c2p * g / ns;
        else if (ns > p_.c2p * g)
            scale = p_.c2p * g / ns;
        else if (ns < p_.c3 * g)
            scale = p_.c3 * g / ns;
        for (double& v : s) v *= scale;
        if (p_.test == H8Params::TestPoint::AfterLength) ok = descentOk(s);
    }
    if (!ok) {  // fall back to the IGD direction, which satisfies (5.10a)-(5.10b) with c1' = c2' = 1
        s.resize(it.grad.size());
        for (std::size_t i = 0; i < s.size(); ++i) s[i] = -it.grad[i];
        ++fallbacks_;
    }
    lastFallback_ = !ok;
    inner_->feedback(!ok);
}

std::string H8Safeguard::describe() const {
    return std::format("h8(c1p={:g},c2p={:g},length={},test={})[{}]", p_.c1p, p_.c2p,
                       p_.length == H8Params::Length::Normalize ? "normalize" : "clip",
                       p_.test == H8Params::TestPoint::AfterLength ? "after" : "before", inner_->describe());
}

}  // namespace simopt::optim
