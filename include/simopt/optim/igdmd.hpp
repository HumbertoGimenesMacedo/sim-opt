/// @file
/// IGDM-D (thesis, Ch. 6): z_{k+1} = z_k + t_k s_k, with s_k from a direction rule that satisfies
/// H.8 and g~_k from an oracle that satisfies H.12. Written once for every problem and direction.
#pragma once

#include <functional>
#include <memory>

#include "simopt/instrument/events.hpp"
#include "simopt/optim/direction.hpp"
#include "simopt/oracle/oracle.hpp"

namespace simopt::optim {

/// Admissible-step constant of H.13: with H.8 (c1', c2') and H.12 (zeta < c1'/c2'), Thm. 6.4 gives
/// c1 = (c1' - zeta c2') / (1 + zeta)^2 and c2 = c2' / (1 - zeta), and Lemma 6.5 / H.13 require
/// t_k <= (2 c1 - gamma) / (c2^2 L). Returns 2 c1 / c2^2 (the bound times L, with gamma -> 0).
double admissibleStepFactor(double c1p, double c2p, double zeta);

/// Step sizes.
///  Constant     t_k = t                      (H.13 with a user-chosen t)
///  Diminishing  t_k = t / (k + b)            (Sec. 6.2.2)
///  Theory       t_k = theta * factor / L_k   (H.13 with the constants of Thm. 6.4): L_0 is the
///               spectral radius of the Hessian at z_0; with `adapt`, the Hessian is estimated
///               again at k = first, 4 first, 16 first, ... and L_k is the largest radius seen.
///               t_k is therefore non-increasing and bounded below, as H.13 requires. (Secant
///               estimates from inexact gradients are not used: dividing the gradient error by
///               a shrinking step makes them unstable.)
struct StepRule {
    enum class Kind { Constant, Diminishing, Theory } kind = Kind::Constant;
    double t = 0.1;
    double b = 1.0;
    // Theory
    double theta = 0.9, factor = 0.0, lipschitz = 0.0, zeta = 0.0;
    bool adapt = true;
    long firstReestimate = 100;
    std::function<double(const Vec&)> lipschitzAt;  ///< at z_0 (if lipschitz <= 0) and when adapting
    double lipschitzInitial = 0.0;
    long lipschitzIncreases = 0, lipschitzEstimates = 0;

    double operator()(int k) const {
        switch (kind) {
            case Kind::Constant:
                return t;
            case Kind::Diminishing:
                return t / (k + b);
            case Kind::Theory:
                return theta * factor / lipschitz;
        }
        return t;
    }
    /// called at the start of iteration k; re-estimates L on the geometric schedule
    void update(int k, const Vec& z);

private:
    long next_ = 0;
};

struct StoppingRule {
    double gradTol = 1e-6;         ///< stop when ||g~_k|| < gradTol (Sec. 7.1, eps = 1e-6)
    long maxIters = 100'000'000;
    double maxSeconds = 1e30;
    double divergenceFactor = 1e2; ///< diverged if ||g~_k|| > factor ||g~_0|| (original code)
    bool stopIfNotCertified = false;
    /// Discrepancy principle (Morozov), early stopping as a regularization for noisy data: > 0
    /// stops at the first iterate with ||P u(z_k) - d||_2 <= discrepancy, where d is the data,
    /// P u the model at the measurements (Problem::predictions) and discrepancy = tau delta for a
    /// noise of norm delta, tau > 1. u(z_k) is the state of the oracle call at z_k. 0: off.
    double discrepancy = 0.0;
    /// Called during a run at most every kInterruptSeconds; it abandons the run by throwing (the
    /// Python module checks for Ctrl-C here). It travels with the options, so the runs inside
    /// discrepancyPrinciple() can be interrupted too. It never changes the iterates.
    std::function<void()> interrupt;
    static constexpr double kInterruptSeconds = 0.1;
};

class Igdmd {
public:
    Igdmd(oracle::GradientOracle& oracle, std::unique_ptr<H8Safeguard> direction, StepRule step, StoppingRule stop,
          const instrument::EventBus* bus = nullptr);
    instrument::RunSummary run(const Vec& z0);
    const H8Safeguard& direction() const { return *dir_; }
    const StepRule& step() const { return step_; }

private:
    oracle::GradientOracle& oracle_;
    std::unique_ptr<H8Safeguard> dir_;
    StepRule step_;
    StoppingRule stop_;
    const instrument::EventBus* bus_;
    Vec target_, pred_;  // data and model at the measurements (discrepancy stop)
    double dataResidual();
};

}  // namespace simopt::optim
