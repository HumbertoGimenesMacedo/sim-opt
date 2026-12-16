#include "simopt/optim/igdmd.hpp"

#include <cmath>

#include "simopt/core/cpu_time.hpp"
#include "simopt/core/solve.hpp"

namespace simopt::optim {

double admissibleStepFactor(double c1p, double c2p, double zeta) {
    require(c1p > 0 && c2p >= c1p, "step: need 0 < c1' <= c2'");
    require(zeta >= 0 && zeta < c1p / c2p, "step: H.12 needs 0 <= zeta < c1'/c2'");
    const double c1 = (c1p - zeta * c2p) / ((1.0 + zeta) * (1.0 + zeta));
    const double c2 = c2p / (1.0 - zeta);
    return 2.0 * c1 / (c2 * c2);
}

void StepRule::update(int k, const Vec& z) {
    if (kind != Kind::Theory) return;
    if (k == 0) {
        if (!(lipschitz > 0)) {
            require(static_cast<bool>(lipschitzAt), "igdmd: theory step needs L or a way to estimate it");
            lipschitz = lipschitzAt(z);
            ++lipschitzEstimates;
        }
        require(lipschitz > 0 && std::isfinite(lipschitz), "igdmd: Lipschitz estimate must be > 0");
        lipschitzInitial = lipschitz;
        next_ = firstReestimate;
        return;
    }
    if (!adapt || !lipschitzAt || k != next_) return;
    next_ *= 4;
    const double l = lipschitzAt(z);
    ++lipschitzEstimates;
    if (std::isfinite(l) && l > lipschitz) {
        lipschitz = l;
        ++lipschitzIncreases;
    }
}

using instrument::IterationEvent;
using instrument::RunSummary;
using instrument::StopReason;

Igdmd::Igdmd(oracle::GradientOracle& oracle, std::unique_ptr<H8Safeguard> direction, StepRule step, StoppingRule stop,
             const instrument::EventBus* bus)
    : oracle_(oracle), dir_(std::move(direction)), step_(std::move(step)), stop_(std::move(stop)), bus_(bus) {
    require(dir_ != nullptr, "igdmd: direction rule required");
    require(step_.kind == StepRule::Kind::Theory || step_.t > 0, "igdmd: step size must be > 0");
    require(step_.kind != StepRule::Kind::Theory || (step_.theta > 0 && step_.factor > 0),
            "igdmd: theory step needs theta > 0 and an admissible factor");
    require(stop_.gradTol > 0, "igdmd: gradient tolerance must be > 0");
    require(stop_.discrepancy >= 0, "igdmd: the discrepancy level must be >= 0");
    if (stop_.discrepancy > 0) {
        target_ = oracle_.problem().measurements().target;
        require(!target_.empty(), "igdmd: the discrepancy stop needs a problem with measurements");
    }
}

double Igdmd::dataResidual() {
    oracle_.problem().predictions(oracle_.workspace(), pred_);
    require(pred_.size() == target_.size(), "igdmd: predictions and measurements differ in size");
    double s = 0.0;
    for (std::size_t i = 0; i < pred_.size(); ++i) s += (pred_[i] - target_[i]) * (pred_[i] - target_[i]);
    return std::sqrt(s);
}

RunSummary Igdmd::run(const Vec& z0) {
    require(z0.size() == oracle_.problem().designDim(), "igdmd: z0 has the wrong dimension");
    const Stopwatch sw;
    const double cpu0 = cpuSeconds();
    const double zeta = dir_->maxZeta();
    const bool publish = bus_ != nullptr && !bus_->empty();

    Vec z = z0, zOld, gOld, s, sStep(z0.size()), y(z0.size());
    oracle::OracleResult o;  // reused: its gradient buffer is not reallocated each iteration
    double gPrev = oracle::kNaN, g0 = oracle::kNaN;
    double polled = 0.0;  // when stop_.interrupt was last called
    RunSummary sum;
    step_.update(0, z0);
    sum.stepInitial = step_(0);
    auto finish = [&](int k, double g) {
        sum.converged = sum.reason == StopReason::Converged || sum.reason == StopReason::Discrepancy;
        sum.iterations = k + 1;
        sum.z = z;
        sum.objective = oracle_.objective(z);
        sum.gradNorm = g;
        sum.seconds = sw.seconds();
        sum.cpuSeconds = cpuSeconds() - cpu0;
        sum.fallbacks = dir_->fallbacks();
        sum.stepFinal = step_(k);
        sum.lipschitzInitial = step_.lipschitzInitial;
        sum.lipschitzFinal = step_.lipschitz;
        if (publish) bus_->publish(sum);
        return sum;
    };

    for (int k = 0;; ++k) {
        oracle_.evaluateInto({z, k, gPrev, zeta}, o);
        const oracle::OracleStats& st = o.stats;
        sum.stateSolves += st.stateSolves;
        sum.adjointSolves += st.adjointSolves;
        sum.stateIters += st.stateIters;
        sum.adjointIters += st.adjointIters;
        sum.stateSeconds += st.stateSeconds;
        sum.adjointSeconds += st.adjointSeconds;
        sum.probeGradients += st.probeGradients;
        sum.probeSeconds += st.probeSeconds;
        if (!o.certified) ++sum.uncertified;
        const double g = o.gradNorm;
        if (k == 0) g0 = g;
        const double elapsed = sw.seconds();
        if (stop_.interrupt && elapsed - polled >= StoppingRule::kInterruptSeconds) {
            polled = elapsed;
            stop_.interrupt();
        }

        // ---- stopping rules ----
        bool stop = true;
        if (o.ok && stop_.discrepancy > 0) sum.dataResidual = dataResidual();
        if (!o.ok)
            sum.reason = StopReason::SolverFailure;
        else if (stop_.discrepancy > 0 && sum.dataResidual <= stop_.discrepancy)
            sum.reason = StopReason::Discrepancy;
        else if (g < stop_.gradTol)
            sum.reason = StopReason::Converged;
        else if (!std::isfinite(g) || (k > 0 && g > stop_.divergenceFactor * g0))
            sum.reason = StopReason::Diverged;
        else if (stop_.stopIfNotCertified && !o.certified)
            sum.reason = StopReason::NotCertified;
        else if (k + 1 >= stop_.maxIters)
            sum.reason = StopReason::MaxIterations;
        else if (elapsed > stop_.maxSeconds)
            sum.reason = StopReason::MaxTime;
        else
            stop = false;

        if (stop) {
            if (publish) {
                IterationEvent ev;
                ev.k = k;
                ev.z = &z;
                ev.objective = oracle_.objective(z);
                ev.gradNorm = g;
                ev.elapsed = elapsed;
                ev.oracle = &o;
                bus_->publish(ev);
            }
            return finish(k, g);
        }

        // ---- (s, y) pair of the step actually taken, then the new direction (H.8 enforced) ----
        if (k > 0) {
            for (std::size_t i = 0; i < z.size(); ++i) {
                sStep[i] = z[i] - zOld[i];
                y[i] = o.grad[i] - gOld[i];
            }
            dir_->observe(sStep, y, {g, gPrev, zeta});
            step_.update(k, z);
        }
        dir_->propose({k, z, o.grad, g}, s);
        const double t = step_(k);

        if (publish && bus_->wantsIteration(k)) {
            IterationEvent ev;
            ev.k = k;
            ev.z = &z;
            ev.objective = oracle_.objective(z);
            ev.gradNorm = g;
            ev.step = t;
            ev.fallback = dir_->lastWasFallback();
            ev.elapsed = elapsed;
            ev.oracle = &o;
            bus_->publish(ev);
            if (bus_->stopRequested()) {  // a sink (e.g. a user callback) ends the run at z_k
                sum.reason = StopReason::UserRequested;
                return finish(k, g);
            }
        }
        zOld = z;
        gOld = o.grad;
        gPrev = g;
        axpy(t, s, z);
    }
}

}  // namespace simopt::optim
