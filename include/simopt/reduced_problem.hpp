/// @file
/// The contract a user problem satisfies to be solved by SimOpt, and the adapter that lets the
/// optimizer and the oracles (written once, against problems::Problem) work with it.
///
/// A reduced-space problem (thesis, Sec. 2.2) is a design vector z, a state u(z) defined by
/// R(z, u) = 0, an objective F(z) = f(z, u(z)) and its adjoint gradient. You write a plain type
/// with your own state equation, adjoint equation and solvers; no base class, no virtual
/// functions:
///
/// @code
/// struct MyProblem {
///     struct State { Vec u, psi; };                      // everything a solve mutates
///     std::size_t designDim() const;
///     State makeState() const;
///     SolveReport solveState(const Vec& z, const SolveControl& ctl, State& s) const;    // ||R|| < ctl.tol
///     SolveReport solveAdjoint(const Vec& z, const SolveControl& ctl, State& s) const;  // at s.u
///     double objective(const Vec& z, const State& s) const;
///     void gradient(const Vec& z, const State& s, Vec& g) const;  // grad_z f - (dR/dz)^T psi
/// };
/// auto result = simopt::minimize(MyProblem{...}, z0);
/// @endcode
///
/// The solvers must report the 2-norm of the final residual in SolveReport::residual and stop
/// once it is below ctl.tol: ARTEA controls the gradient error through these tolerances. Warm
/// starts are the problem's business (keep the last approximation in State).
///
/// Optional members, detected at compile time (each has a neutral default):
///
/// | member                                                  | used for                                         |
/// |---------------------------------------------------------|--------------------------------------------------|
/// | `std::string name() const`                              | run records                                      |
/// | `std::size_t stateDim() const`                          | run records                                      |
/// | `std::optional<ErrorConstants> errorConstants(const Vec&) const` | certified gamma (H.12 at every iteration) |
/// | `bool solveExact(const Vec&, State&) const`             | exact reference gradients by a direct solver (checks, H.12 measurements) |
/// | `bool constantHessian() const`                          | theory step: exact Lipschitz constant            |
/// | `void resetWarmStart(State&, Equation) const`           | cold starts of calibration probes (default: fresh State) |
/// | `Field stateField(const State&) const`                  | field output, animations                         |
/// | `Measurements measurements() const`                     | plots of the data, noisy data, the discrepancy principle |
/// | `bool setData(const Vec&)`                              | replace the data (noisy data, `simopt::addNoise`) |
/// | `void predictions(const State&, Vec&) const`            | the model at the measurements (data residual) without copying the field |
/// | `std::vector<std::pair<std::string,std::string>> describe() const` | run records                           |
/// | `double suggestedStep() const`                          | constant / diminishing step with t = auto        |
#pragma once

#include <concepts>
#include <memory>
#include <optional>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "simopt/problems/problem.hpp"

namespace simopt {

using problems::Equation;
using problems::ErrorConstants;
using problems::Field;
using problems::Measurements;

/// The required part of the contract (see the file documentation).
template <class P>
concept ReducedProblem = std::move_constructible<typename P::State> &&
    requires(const P& p, const Vec& z, const SolveControl& ctl, typename P::State& s, const typename P::State& cs,
             Vec& g) {
        { p.designDim() } -> std::convertible_to<std::size_t>;
        { p.makeState() } -> std::convertible_to<typename P::State>;
        { p.solveState(z, ctl, s) } -> std::same_as<SolveReport>;
        { p.solveAdjoint(z, ctl, s) } -> std::same_as<SolveReport>;
        { p.objective(z, cs) } -> std::convertible_to<double>;
        p.gradient(z, cs, g);
    };

/// Type erasure: a ReducedProblem seen through the problems::Problem interface the engine uses.
/// One virtual call per solve, as for a problem that implements the interface directly; the
/// user's member functions are called directly (and inlined where they are visible).
template <ReducedProblem P>
class ProblemAdapter final : public problems::Problem {
public:
    using State = typename P::State;

    /// `mutableP`: the same object, when the adapter owns it (makeProblem), for setData.
    explicit ProblemAdapter(std::shared_ptr<const P> p, P* mutableP = nullptr) : p_(std::move(p)), mut_(mutableP) {}

    const P& get() const { return *p_; }
    static State& state(problems::Workspace& w) { return static_cast<Box&>(w).s; }
    static const State& state(const problems::Workspace& w) { return static_cast<const Box&>(w).s; }

    std::string name() const override {
        if constexpr (requires(const P& q) {
                          { q.name() } -> std::convertible_to<std::string>;
                      })
            return p_->name();
        else
            return "custom";
    }
    std::size_t designDim() const override { return p_->designDim(); }
    std::size_t stateDim() const override {
        if constexpr (requires(const P& q) {
                          { q.stateDim() } -> std::convertible_to<std::size_t>;
                      })
            return p_->stateDim();
        else
            return 0;
    }
    std::unique_ptr<problems::Workspace> makeWorkspace() const override { return std::make_unique<Box>(*p_); }

    SolveReport solveState(const Vec& z, const SolveControl& ctl, problems::Workspace& w) const override {
        return p_->solveState(z, ctl, state(w));
    }
    SolveReport solveAdjoint(const Vec& z, const SolveControl& ctl, problems::Workspace& w) const override {
        return p_->solveAdjoint(z, ctl, state(w));
    }
    void reducedGradient(const Vec& z, const problems::Workspace& w, Vec& g) const override {
        p_->gradient(z, state(w), g);
    }
    double objective(const Vec& z, const problems::Workspace& w) const override { return p_->objective(z, state(w)); }

    bool constantHessian() const override {
        if constexpr (requires(const P& q) {
                          { q.constantHessian() } -> std::convertible_to<bool>;
                      })
            return p_->constantHessian();
        else
            return false;
    }
    std::optional<ErrorConstants> errorConstants(const Vec& z) const override {
        if constexpr (kHasConstants)
            return p_->errorConstants(z);
        else
            return std::nullopt;
    }
    bool providesErrorConstants() const override { return kHasConstants; }
    bool solveExact(const Vec& z, problems::Workspace& w) const override {
        if constexpr (kHasExact)
            return p_->solveExact(z, state(w));
        else
            return false;
    }
    bool providesExactSolve() const override { return kHasExact; }

    /// Without the member, the whole State is replaced by a fresh makeState() (both equations
    /// cold-start; the oracle always solves the state again after a reset).
    void resetWarmStart(problems::Workspace& w, Equation eq) const override {
        if constexpr (requires(const P& q, State& s) { q.resetWarmStart(s, Equation::State); })
            p_->resetWarmStart(state(w), eq);
        else if constexpr (std::is_move_assignable_v<State>)
            state(w) = p_->makeState();
    }
    using problems::Problem::resetWarmStart;

    Field stateField(const problems::Workspace& w) const override {
        if constexpr (requires(const P& q, const State& s) {
                          { q.stateField(s) } -> std::convertible_to<Field>;
                      })
            return p_->stateField(state(w));
        else
            return {};
    }
    Measurements measurements() const override {
        if constexpr (requires(const P& q) {
                          { q.measurements() } -> std::convertible_to<Measurements>;
                      })
            return p_->measurements();
        else
            return {};
    }
    /// Only for a problem the adapter owns (makeProblem): a view of your object (problemRef) does
    /// not change it; call your own setData there.
    bool setData(const Vec& target) override {
        if constexpr (requires(P& q, const Vec& d) {
                          { q.setData(d) } -> std::convertible_to<bool>;
                      })
            return mut_ != nullptr && mut_->setData(target);
        else
            return false;
    }
    void predictions(const problems::Workspace& w, Vec& out) const override {
        if constexpr (requires(const P& q, const State& s, Vec& o) { q.predictions(s, o); })
            p_->predictions(state(w), out);
        else
            problems::Problem::predictions(w, out);
    }
    std::vector<std::pair<std::string, std::string>> describe() const override {
        if constexpr (requires(const P& q) { q.describe(); })
            return p_->describe();
        else
            return {};
    }
    std::optional<double> suggestedStep() const override {
        if constexpr (requires(const P& q) {
                          { q.suggestedStep() } -> std::convertible_to<double>;
                      })
            return p_->suggestedStep();
        else
            return std::nullopt;
    }

private:
    static constexpr bool kHasConstants = requires(const P& q, const Vec& z) {
        { q.errorConstants(z) } -> std::convertible_to<std::optional<ErrorConstants>>;
    };
    static constexpr bool kHasExact = requires(const P& q, const Vec& z, State& s) {
        { q.solveExact(z, s) } -> std::convertible_to<bool>;
    };
    struct Box final : problems::Workspace {
        explicit Box(const P& p) : s(p.makeState()) {}
        State s;
    };
    std::shared_ptr<const P> p_;
    P* mut_ = nullptr;
};

/// The engine's view of a problem, owning a copy (or the moved value) of it. Non-const, so that
/// its data can be replaced (Problem::setData, simopt::addNoise) before a run.
template <ReducedProblem P>
std::shared_ptr<problems::Problem> makeProblem(P problem) {
    auto owned = std::make_shared<P>(std::move(problem));
    P* raw = owned.get();
    return std::make_shared<ProblemAdapter<P>>(std::shared_ptr<const P>(std::move(owned)), raw);
}

/// The engine's view of a problem owned elsewhere (it must outlive every use of the view).
template <ReducedProblem P>
std::shared_ptr<const problems::Problem> problemRef(const P& problem) {
    return std::make_shared<const ProblemAdapter<P>>(std::shared_ptr<const P>(&problem, [](const P*) {}));
}

/// A problem that already implements problems::Problem, owned elsewhere.
inline std::shared_ptr<const problems::Problem> problemRef(const problems::Problem& problem) {
    return {&problem, [](const problems::Problem*) {}};
}

}  // namespace simopt
