/// @file
/// ARTEA (thesis, Alg. 7 with Obs. 4.2-4.3) and the fixed-tolerance oracle of the GD baseline.
#pragma once

#include <memory>

#include "simopt/oracle/tolerance.hpp"

namespace simopt::oracle {

struct ArteaParams {
    double rhoR = 0.5, rhoPsi = 0.1;           ///< reduction factors (Sec. 7.1)
    double floorR = 1e-9, floorPsi = 1e-9;     ///< Obs. 4.3 floor, applied to solver tolerances only
    /// Obs. 4.3 ceiling on tau_{.,k}^{(0)}. NaN: equal to the k = 0 tolerance (as the original code).
    double ceilR = kNaN, ceilPsi = kNaN;
    /// tau^{(0)} at k = 0. NaN: gamma_1 / gamma_2 (Sec. 7.1).
    double initialTolR = kNaN, initialTolPsi = kNaN;
    int maxStateTries = 20, maxAdjointTries = 20;  ///< Obs. 4.3 safeguard
    long solverMaxIters = 10'000'000;
};

class ArteaOracle final : public GradientOracle, private ProbeContext {
public:
    ArteaOracle(const problems::Problem& p, std::unique_ptr<ToleranceController> ctl, ArteaParams prm);
    void evaluateInto(const OracleRequest& req, OracleResult& out) override;
    double objective(const Vec& z) const override { return problem_.objective(z, *ws_); }
    std::string name() const override { return "artea"; }
    const problems::Problem& problem() const override { return problem_; }
    const problems::Workspace& workspace() const override { return *ws_; }
    const ToleranceController& controller() const { return *ctl_; }

private:
    GradientSample sample(const Vec& z, const ProbeRequest& r) override;
    double floorR() const override { return prm_.floorR; }
    double floorPsi() const override { return prm_.floorPsi; }
    void chargeOverhead(double seconds) override { probeStats_.probeSeconds += seconds; }

    const problems::Problem& problem_;
    std::unique_ptr<problems::Workspace> ws_;
    std::unique_ptr<problems::Workspace> probeWs_;  ///< created on first use
    std::unique_ptr<ToleranceController> ctl_;
    ArteaParams prm_;
    double ceilR_ = kNaN, ceilPsi_ = kNaN;
    OracleStats probeStats_;
};

/// GD baseline (Sec. 7.1): tau_R = tau_psi fixed (1e-9), same solvers and initial guesses.
class FixedToleranceOracle final : public GradientOracle {
public:
    FixedToleranceOracle(const problems::Problem& p, double tauR, double tauPsi, long maxIters = 10'000'000);
    void evaluateInto(const OracleRequest& req, OracleResult& out) override;
    double objective(const Vec& z) const override { return problem_.objective(z, *ws_); }
    std::string name() const override { return "fixed_tolerance"; }
    const problems::Problem& problem() const override { return problem_; }
    const problems::Workspace& workspace() const override { return *ws_; }

private:
    const problems::Problem& problem_;
    std::unique_ptr<problems::Workspace> ws_;
    double tauR_, tauPsi_;
    long maxIters_;
};

/// The exact gradient at every request by the problem's direct solver (Problem::solveExact): the
/// baseline "exact gradients computed the cheap way" for problems small or structured enough to be
/// factorized. Not ok where solveExact fails.
class DirectOracle final : public GradientOracle {
public:
    explicit DirectOracle(const problems::Problem& p);
    void evaluateInto(const OracleRequest& req, OracleResult& out) override;
    double objective(const Vec& z) const override { return problem_.objective(z, *ws_); }
    std::string name() const override { return "direct"; }
    const problems::Problem& problem() const override { return problem_; }
    const problems::Workspace& workspace() const override { return *ws_; }

private:
    const problems::Problem& problem_;
    std::unique_ptr<problems::Workspace> ws_;
};

}  // namespace simopt::oracle
