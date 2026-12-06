/// @file
/// Tikhonov regularization of any problem: the reduced objective
///
///     F~_alpha(z) = F~(z) + alpha ||L (z - z_p)||_2^2,
///     grad F~_alpha(z) = grad F~(z) + 2 alpha L^T L (z - z_p),
///
/// with L the identity or the first-difference matrix ((L v)_i = v_{i+1} - v_i) and z_p a prior.
/// The term depends on z only, not on the state y: the state and adjoint equations, their solvers
/// and the error of the computed gradient are those of the wrapped problem. So the error
/// constants of the gradient-error bound carry over unchanged and certified gamma keeps H.12 at
/// every iteration; only ||grad F~|| (which enters the second-order part of the bound) is
/// replaced by an upper bound for the regularized gradient.
#pragma once

#include <memory>
#include <string>

#include "simopt/problems/problem.hpp"

namespace simopt::problems {

struct TikhonovOptions {
    double alpha = 0.0;  ///< >= 0
    enum class Operator {
        Identity,        ///< L = I: ||z - z_p||^2
        FirstDifference  ///< (L v)_i = v_{i+1} - v_i: penalizes oscillation of z, not its level
    } op = Operator::Identity;
    Vec prior;           ///< z_p; empty: zero
};

/// A problem with the Tikhonov term added to its objective and gradient. Everything else (solves,
/// exact solves, warm starts, fields, measurements, data) is the wrapped problem's.
class Tikhonov final : public Problem {
public:
    /// A problem you can still change through the wrapper (setData forwards to it).
    Tikhonov(std::shared_ptr<Problem> inner, TikhonovOptions options);
    /// A read-only problem (setData returns false: change its data before wrapping it).
    Tikhonov(std::shared_ptr<const Problem> inner, TikhonovOptions options);

    const Problem& inner() const { return *inner_; }
    const TikhonovOptions& options() const { return opt_; }
    /// alpha ||L (z - z_p)||^2
    double penalty(const Vec& z) const;
    /// out += 2 alpha L^T L (z - z_p)
    void addPenaltyGradient(const Vec& z, Vec& out) const;
    /// ||L^T L||_2 (1 for the identity, < 4 for first differences)
    double operatorNorm() const;

    std::string name() const override { return inner_->name(); }
    std::size_t designDim() const override { return inner_->designDim(); }
    std::size_t stateDim() const override { return inner_->stateDim(); }
    std::unique_ptr<Workspace> makeWorkspace() const override { return inner_->makeWorkspace(); }
    SolveReport solveState(const Vec& z, const SolveControl& ctl, Workspace& ws) const override {
        return inner_->solveState(z, ctl, ws);
    }
    SolveReport solveAdjoint(const Vec& z, const SolveControl& ctl, Workspace& ws) const override {
        return inner_->solveAdjoint(z, ctl, ws);
    }
    void reducedGradient(const Vec& z, const Workspace& ws, Vec& grad) const override;
    double objective(const Vec& z, const Workspace& ws) const override;
    bool constantHessian() const override { return inner_->constantHessian(); }
    std::optional<ErrorConstants> errorConstants(const Vec& z) const override;
    bool providesErrorConstants() const override { return inner_->providesErrorConstants(); }
    bool solveExact(const Vec& z, Workspace& ws) const override { return inner_->solveExact(z, ws); }
    bool providesExactSolve() const override { return inner_->providesExactSolve(); }
    std::optional<double> suggestedStep() const override;
    void resetWarmStart(Workspace& ws, Equation eq) const override { inner_->resetWarmStart(ws, eq); }
    using Problem::resetWarmStart;
    Field stateField(const Workspace& ws) const override { return inner_->stateField(ws); }
    Measurements measurements() const override { return inner_->measurements(); }
    bool setData(const Vec& target) override { return mut_ != nullptr && mut_->setData(target); }
    void predictions(const Workspace& ws, Vec& out) const override { inner_->predictions(ws, out); }
    std::vector<std::pair<std::string, std::string>> describe() const override;

private:
    std::shared_ptr<const Problem> inner_;
    Problem* mut_ = nullptr;
    TikhonovOptions opt_;
};

/// Shorthand: std::make_shared<Tikhonov>(inner, options).
inline std::shared_ptr<Problem> tikhonov(std::shared_ptr<Problem> inner, TikhonovOptions options) {
    return std::make_shared<Tikhonov>(std::move(inner), std::move(options));
}
inline std::shared_ptr<Problem> tikhonov(std::shared_ptr<const Problem> inner, TikhonovOptions options) {
    return std::make_shared<Tikhonov>(std::move(inner), std::move(options));
}

}  // namespace simopt::problems
