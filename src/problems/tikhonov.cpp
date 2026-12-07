#include "simopt/problems/tikhonov.hpp"

#include <cmath>
#include <format>
#include <numbers>
#include <stdexcept>

namespace simopt::problems {

namespace {

// w = L^T L v
void normalOperator(TikhonovOptions::Operator op, const Vec& v, Vec& w) {
    const std::size_t n = v.size();
    w.assign(n, 0.0);
    if (op == TikhonovOptions::Operator::Identity) {
        w = v;
        return;
    }
    for (std::size_t i = 0; i + 1 < n; ++i) {  // (L v)_i = v_{i+1} - v_i, L^T adds it back
        const double d = v[i + 1] - v[i];
        w[i] -= d;
        w[i + 1] += d;
    }
}

void check(const Problem& p, const TikhonovOptions& o) {
    if (!(o.alpha >= 0.0) || !std::isfinite(o.alpha))
        throw std::invalid_argument("tikhonov: alpha must be finite and >= 0");
    if (!o.prior.empty() && o.prior.size() != p.designDim())
        throw std::invalid_argument("tikhonov: the prior has the wrong dimension");
}

}  // namespace

Tikhonov::Tikhonov(std::shared_ptr<Problem> inner, TikhonovOptions options)
    : inner_(inner), mut_(inner.get()), opt_(std::move(options)) {
    if (!inner_) throw std::invalid_argument("tikhonov: no problem");
    check(*inner_, opt_);
}

Tikhonov::Tikhonov(std::shared_ptr<const Problem> inner, TikhonovOptions options)
    : inner_(std::move(inner)), opt_(std::move(options)) {
    if (!inner_) throw std::invalid_argument("tikhonov: no problem");
    check(*inner_, opt_);
}

double Tikhonov::penalty(const Vec& z) const {
    if (opt_.alpha == 0.0) return 0.0;
    double s = 0.0;
    auto d = [&](std::size_t i) { return z[i] - (opt_.prior.empty() ? 0.0 : opt_.prior[i]); };
    if (opt_.op == TikhonovOptions::Operator::Identity) {
        for (std::size_t i = 0; i < z.size(); ++i) s += d(i) * d(i);
    } else {
        for (std::size_t i = 0; i + 1 < z.size(); ++i) {
            const double v = d(i + 1) - d(i);
            s += v * v;
        }
    }
    return opt_.alpha * s;
}

void Tikhonov::addPenaltyGradient(const Vec& z, Vec& out) const {
    if (opt_.alpha == 0.0) return;
    const std::size_t n = z.size();
    auto d = [&](std::size_t i) { return z[i] - (opt_.prior.empty() ? 0.0 : opt_.prior[i]); };
    const double a2 = 2.0 * opt_.alpha;
    if (opt_.op == TikhonovOptions::Operator::Identity) {
        for (std::size_t i = 0; i < n; ++i) out[i] += a2 * d(i);
    } else {
        for (std::size_t i = 0; i + 1 < n; ++i) {
            const double v = a2 * (d(i + 1) - d(i));
            out[i] -= v;
            out[i + 1] += v;
        }
    }
}

double Tikhonov::operatorNorm() const {
    const std::size_t n = designDim();
    if (opt_.op == TikhonovOptions::Operator::Identity || n < 2)
        return opt_.op == TikhonovOptions::Operator::Identity ? 1.0 : 0.0;
    // eigenvalues of the path-graph Laplacian: 2 - 2 cos(k pi / n), k = 0..n-1
    return 2.0 - 2.0 * std::cos(std::numbers::pi * static_cast<double>(n - 1) / static_cast<double>(n));
}

void Tikhonov::reducedGradient(const Vec& z, const Workspace& ws, Vec& grad) const {
    inner_->reducedGradient(z, ws, grad);
    addPenaltyGradient(z, grad);
}

double Tikhonov::objective(const Vec& z, const Workspace& ws) const { return inner_->objective(z, ws) + penalty(z); }

std::optional<ErrorConstants> Tikhonov::errorConstants(const Vec& z) const {
    auto c = inner_->errorConstants(z);
    if (!c || opt_.alpha == 0.0) return c;
    // ||grad F~_alpha|| <= ||grad F~|| + ||2 alpha L^T L (z - z_p)||: an upper bound is what the
    // second-order part of the bound needs. The error constants themselves are unchanged.
    const auto bound = [opt = opt_](ErrorConstants& k, const Vec& at) {
        if (!std::isfinite(k.gradNorm)) return;
        Vec v(at.size()), w;
        for (std::size_t i = 0; i < at.size(); ++i) v[i] = at[i] - (opt.prior.empty() ? 0.0 : opt.prior[i]);
        normalOperator(opt.op, v, w);
        double s = 0.0;
        for (double x : w) s += x * x;
        k.gradNorm += 2.0 * opt.alpha * std::sqrt(s);
    };
    bound(*c, z);
    if (c->near) {
        c->near = [inner = c->near, bound](const Vec& at) -> std::optional<ErrorConstants> {
            auto k = inner(at);
            if (k) bound(*k, at);
            return k;
        };
    }
    return c;
}

std::optional<double> Tikhonov::suggestedStep() const {
    const auto t = inner_->suggestedStep();
    if (!t || opt_.alpha == 0.0) return t;
    return 1.0 / (1.0 / *t + 2.0 * opt_.alpha * operatorNorm());  // L_alpha <= L + 2 alpha ||L^T L||
}

std::vector<std::pair<std::string, std::string>> Tikhonov::describe() const {
    auto d = inner_->describe();
    d.emplace_back("tikhonov_alpha", std::format("{:.10g}", opt_.alpha));
    d.emplace_back("tikhonov_operator",
                   opt_.op == TikhonovOptions::Operator::Identity ? "identity" : "first_difference");
    return d;
}

}  // namespace simopt::problems
