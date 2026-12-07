/// @file
/// Instrumentation: algorithms publish events; sinks (Observer) decide what to record.
/// No algorithm performs I/O.
#pragma once

#include <string>
#include <vector>

#include "simopt/core/types.hpp"
#include "simopt/oracle/oracle.hpp"

namespace simopt::instrument {

struct IterationEvent {
    int k = 0;
    const Vec* z = nullptr;
    double objective = oracle::kNaN;
    double gradNorm = oracle::kNaN;
    double step = 0.0;           ///< t_k used to leave z_k (0 at the last iterate)
    bool fallback = false;       ///< direction replaced by -g~ by the H.8 safeguard
    double elapsed = 0.0;        ///< wall-clock seconds since the start of the run
    const oracle::OracleResult* oracle = nullptr;
};

enum class StopReason {
    Converged,
    MaxIterations,
    MaxTime,
    Diverged,
    SolverFailure,
    NotCertified,
    UserRequested,
    Discrepancy
};

inline const char* toString(StopReason r) {
    switch (r) {
        case StopReason::Converged:
            return "converged";
        case StopReason::MaxIterations:
            return "max_iterations";
        case StopReason::MaxTime:
            return "max_time";
        case StopReason::Diverged:
            return "diverged";
        case StopReason::SolverFailure:
            return "solver_failure";
        case StopReason::NotCertified:
            return "not_certified";
        case StopReason::UserRequested:
            return "user_requested";
        case StopReason::Discrepancy:
            return "discrepancy";
    }
    return "?";
}

struct RunSummary {
    StopReason reason = StopReason::MaxIterations;
    bool converged = false;      ///< stopped by the gradient tolerance or by the discrepancy principle
    int iterations = 0;          ///< number of oracle calls (k + 1 at stop)
    Vec z;
    double objective = oracle::kNaN;
    double gradNorm = oracle::kNaN;
    double seconds = 0.0;        ///< wall time of the optimization loop
    double cpuSeconds = 0.0;
    long stateSolves = 0, adjointSolves = 0, stateIters = 0, adjointIters = 0;
    long fallbacks = 0, uncertified = 0, probeGradients = 0;
    double stateSeconds = 0.0, adjointSeconds = 0.0, probeSeconds = 0.0;
    double stepInitial = oracle::kNaN, stepFinal = oracle::kNaN;
    double lipschitzInitial = 0.0, lipschitzFinal = 0.0;  ///< theory step only
    /// ||P u(z) - d||_2 at the last iterate (state of the last oracle call); NaN unless the
    /// discrepancy stop is on (StoppingRule::discrepancy > 0)
    double dataResidual = oracle::kNaN;
};

class EventSink {
public:
    virtual ~EventSink() = default;
    /// Whether onIteration should be called for iterate k (the publisher skips building the
    /// event, F(z_k) included, when no sink wants it). The last iterate is always published.
    virtual bool wantsIteration(int /*k*/) const { return true; }
    virtual void onIteration(const IterationEvent&) {}
    virtual void onFinish(const RunSummary&) {}
    /// Asked after each published iteration: true ends the run at that iterate
    /// (StopReason::UserRequested), before the step is taken.
    virtual bool stopRequested() const { return false; }
};

class EventBus {
public:
    void subscribe(EventSink& s) { sinks_.push_back(&s); }
    bool empty() const { return sinks_.empty(); }
    bool wantsIteration(int k) const {
        for (auto* s : sinks_)
            if (s->wantsIteration(k)) return true;
        return false;
    }
    void publish(const IterationEvent& e) const {
        for (auto* s : sinks_) s->onIteration(e);
    }
    bool stopRequested() const {
        for (auto* s : sinks_)
            if (s->stopRequested()) return true;
        return false;
    }
    void publish(const RunSummary& r) const {
        for (auto* s : sinks_) s->onFinish(r);
    }

private:
    std::vector<EventSink*> sinks_;
};

}  // namespace simopt::instrument
