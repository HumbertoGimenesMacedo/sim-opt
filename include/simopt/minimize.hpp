/// @file
/// The public entry point: minimize a reduced-space problem with IGDM-D and an inexact oracle.
///
/// @code
/// simopt::Options opt = simopt::Options::ibfgs();   // or ::igd(), ::gd()
/// opt.stop.gradTol = 1e-8;
/// auto r = simopt::minimize(problem, z0, opt, [](const simopt::IterationEvent& e) {
///     std::println("{} {}", e.k, e.gradNorm);
///     return true;                                  // false ends the run at this iterate
/// });
/// @endcode
///
/// Every choice of the thesis is an option: the oracle (ARTEA, Alg. 7, or fixed tolerances),
/// how ARTEA picks gamma (certified from the problem's error constants, calibrated, fixed,
/// scheduled or your own controller), the direction (steepest descent, BFGS or your own rule,
/// always under the H.8 safeguard) and the step (constant, diminishing, or the H.13 step of
/// Thm. 6.4). Values left at "auto" (NaN / nullopt) are derived as in the recommended preset.
#pragma once

#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "simopt/instrument/events.hpp"
#include "simopt/optim/igdmd.hpp"
#include "simopt/oracle/artea.hpp"
#include "simopt/oracle/calibrated_gamma.hpp"
#include "simopt/oracle/certified_gamma.hpp"
#include "simopt/reduced_problem.hpp"

namespace simopt {

using instrument::IterationEvent;
using instrument::RunSummary;
using instrument::StopReason;

/// How ARTEA chooses gamma_1, gamma_2 (eq. 4.2).
struct GammaOptions {
    enum class Kind {
        Auto,        ///< Certified if the problem provides error constants, else Calibrated
        Certified,   ///< from the exact constants of the gradient-error bound: H.12 at every iterate
        Calibrated,  ///< constants measured by probe gradients during the run
        Fixed,       ///< (gamma1, gamma2), as in the thesis experiments
        Scheduled,   ///< gamma_i * schedule(k), schedule(k) -> 0 (Obs. 4.1)
        Custom       ///< your own oracle::ToleranceController (see `custom`)
    } kind = Kind::Auto;
    /// zeta = safety * c1'/c2' (H.12). 0.2 is a generic choice (the thesis problems use tuned
    /// values, 0.1-0.5, in the recommended preset): a smaller zeta asks for tighter solves but
    /// admits longer steps (Thm. 6.4).
    oracle::CertifiedGamma::Options certified{.safety = 0.2};
    oracle::CalibratedGamma::Options calibrated{.safety = 0.2};
    double gamma1 = 0.1, gamma2 = 0.1;      ///< Fixed and Scheduled
    std::function<double(int)> schedule;    ///< Scheduled
    std::string scheduleName = "custom";
    std::function<std::unique_ptr<oracle::ToleranceController>(const problems::Problem&)> custom;
};

struct OracleOptions {
    enum class Kind {
        Artea,          ///< adaptive tolerances (Alg. 7): the inexact methods IGD / IBFGS
        FixedTolerance, ///< tau_R, tau_psi fixed: the "exact" gradient of the GD baseline
        Direct          ///< exact gradient by the problem's direct solver (Problem::solveExact) at every iterate
    } kind = Kind::Artea;
    oracle::ArteaParams artea{};
    GammaOptions gamma{};
    double tauR = 1e-9, tauPsi = 1e-9;      ///< FixedTolerance
};

struct DirectionOptions {
    enum class Kind {
        SteepestDescent,  ///< s = -g~ (eq. 7.1)
        Bfgs,             ///< inverse BFGS (eq. 7.2)
        Custom            ///< your own optim::DirectionRule (see `custom`)
    } kind = Kind::Bfgs;
    optim::BfgsOptions bfgs{};
    /// H.8 constants. nullopt: c1' = c2' = 1 for steepest descent, c1' = 0.8, c2' = 1 otherwise.
    std::optional<optim::H8Params> h8;
    /// Custom: called with the design dimension. Its proposals pass through the H.8 safeguard.
    std::function<std::unique_ptr<optim::DirectionRule>(std::size_t)> custom;
};

struct StepOptions {
    enum class Kind {
        Constant,     ///< t_k = t
        Diminishing,  ///< t_k = t / (k + b)  (Sec. 6.2.2)
        Theory        ///< t_k = theta * factor / L_k  (H.13 with the constants of Thm. 6.4)
    } kind = Kind::Theory;
    double t = kNaN;     ///< Constant / Diminishing. NaN: the problem's suggestedStep()
    double b = 1.0;      ///< Diminishing
    // ---- Theory ----
    double theta = kNaN;            ///< NaN: 0.99 if the Hessian is constant, else 0.9
    std::optional<bool> adapt;      ///< re-estimate L on a geometric schedule; nullopt: if L is not exact
    double zeta = kNaN;             ///< H.12 constant; NaN: the oracle's (0 for fixed tolerances)
    double lipschitz = 0.0;         ///< L of grad F; <= 0: estimated (Hessian spectrum at z0)
    long firstReestimate = 100;
    std::function<double(const Vec&)> lipschitzAt;  ///< custom estimator of L at z
    /// Constant step: compare t with the H.13 bound at z0 before the run (costs one Hessian
    /// estimate, 2n tight gradients) and report a violation in Result::warnings.
    bool checkAdmissible = false;
    static constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
};

struct Options {
    OracleOptions oracle{};
    DirectionOptions direction{};
    StepOptions step{};
    optim::StoppingRule stop{};

    /// Exact gradients (tight fixed tolerances), steepest descent, theory step: the GD baseline.
    static Options gd();
    /// ARTEA + steepest descent (IGD).
    static Options igd();
    /// ARTEA + BFGS (IBFGS); the default.
    static Options ibfgs() { return {}; }
};

struct Result {
    RunSummary summary;               ///< z, F, ||g~||, stop reason, solver statistics
    std::string oracle, gamma, direction;  ///< descriptions of what was used
    std::vector<std::string> warnings;
    const Vec& z() const { return summary.z; }
    bool converged() const { return summary.converged; }
};

/// Called at published iterates; return false to stop the run there (StopReason::UserRequested).
using IterationCallback = std::function<bool(const IterationEvent&)>;

/// The object graph of one run (oracle, tolerance controller, direction, step), built once from
/// a problem and Options. Use it instead of minimize() to attach event sinks or to inspect what
/// was resolved (e.g. the theory step's L and factor) before or after running.
class Minimizer {
public:
    Minimizer(std::shared_ptr<const problems::Problem> problem, Options options);
    template <ReducedProblem P>
    Minimizer(const P& problem, Options options) : Minimizer(problemRef(problem), std::move(options)) {}
    Minimizer(const problems::Problem& problem, Options options)
        : Minimizer(problemRef(problem), std::move(options)) {}
    Minimizer(const Minimizer&) = delete;
    Minimizer& operator=(const Minimizer&) = delete;
    ~Minimizer();

    /// Sinks receive the iteration events (they must outlive run()).
    void subscribe(instrument::EventSink& sink) { bus_.subscribe(sink); }
    /// Calls `cb` every `every` iterations (and at the last iterate).
    void onIteration(IterationCallback cb, int every = 1);

    /// Runs IGDM-D from z0. A Minimizer runs once (its oracle and direction keep their state).
    Result run(const Vec& z0);

    const problems::Problem& problem() const { return *problem_; }
    const oracle::GradientOracle& oracle() const { return *oracle_; }
    /// The ARTEA tolerance controller, or nullptr for the fixed-tolerance oracle.
    const oracle::ToleranceController* controller() const;
    const optim::Igdmd& optimizer() const { return *optimizer_; }
    const Options& options() const { return opt_; }
    /// The step rule as resolved (t, theta, adapt, zeta, factor); L is set by run().
    const optim::StepRule& step() const { return optimizer_->step(); }

private:
    std::shared_ptr<const problems::Problem> problem_;
    Options opt_;
    instrument::EventBus bus_;
    std::unique_ptr<oracle::GradientOracle> oracle_;
    std::unique_ptr<optim::Igdmd> optimizer_;
    std::vector<std::unique_ptr<instrument::EventSink>> owned_;
    bool ran_ = false;
};

Result minimize(std::shared_ptr<const problems::Problem> problem, const Vec& z0, const Options& options = {},
                IterationCallback callback = {});

template <ReducedProblem P>
Result minimize(const P& problem, const Vec& z0, const Options& options = {}, IterationCallback callback = {}) {
    return minimize(problemRef(problem), z0, options, std::move(callback));
}

inline Result minimize(const problems::Problem& problem, const Vec& z0, const Options& options = {},
                       IterationCallback callback = {}) {
    return minimize(problemRef(problem), z0, options, std::move(callback));
}

}  // namespace simopt
