/// @file
/// Contracts between the oracle layer and the solvers (value objects).
#pragma once

#include <chrono>
#include <cstdint>
#include <limits>
#include <string>

namespace simopt {

/// Starting point of an iterative solve. It never changes the method, only the iteration count.
enum class InitialGuess {
    Zero,                   ///< interior set to zero (pseudocode of the thesis, Alg. 1 and 2)
    BoundaryInterpolation,  ///< linear interpolation of the Dirichlet data (ODE state only)
    Previous                ///< continue from the last approximation of the same equation
};

inline const char* toString(InitialGuess g) {
    switch (g) {
        case InitialGuess::Zero:
            return "zero";
        case InitialGuess::BoundaryInterpolation:
            return "boundary";
        case InitialGuess::Previous:
            return "previous";
    }
    return "?";
}

struct SolveControl {
    double tol = 1e-9;                 ///< stop when ||residual||_2 < tol
    long maxIters = 10'000'000;        ///< hard cap per call
};

enum class SolveStatus : std::uint8_t { Converged, MaxIterations, Stagnated, Diverged };

inline const char* toString(SolveStatus s) {
    switch (s) {
        case SolveStatus::Converged:
            return "converged";
        case SolveStatus::MaxIterations:
            return "max_iterations";
        case SolveStatus::Stagnated:
            return "stagnated";
        case SolveStatus::Diverged:
            return "diverged";
    }
    return "?";
}

struct SolveReport {
    double residual = std::numeric_limits<double>::quiet_NaN();  ///< final ||residual||_2 (thesis definition)
    double initialResidual = std::numeric_limits<double>::quiet_NaN();
    long iters = 0;                                              ///< solver iterations (sweeps / matvecs)
    SolveStatus status = SolveStatus::Converged;
    double seconds = 0.0;
    /// floating-point operations spent (a deterministic cost model of the solver, counted by the
    /// kernel): the certified controller splits the error budget by work, not by wall-clock time.
    /// A solver that leaves it at 0 is charged its iteration count instead.
    double work = 0.0;

    bool converged() const { return status == SolveStatus::Converged; }
    bool usable() const { return status != SolveStatus::Diverged; }
};

/// Monotonic clock for the solver statistics. On x86 with an invariant TSC it reads the time-stamp
/// counter (~8 ns, against ~26 ns for steady_clock on Windows): a warm-started ODE iteration lasts
/// ~1 us and takes seven readings. Ticks are converted with a period calibrated once against
/// steady_clock (calibrateClock(), called before a run is timed; otherwise on first use).
/// Elsewhere it falls back to steady_clock.
namespace clock {
std::uint64_t ticks();
double secondsPerTick();
/// Calibrates the tick period now (about 10 ms), so that it does not happen inside a timed region.
void calibrate();
}  // namespace clock

class Stopwatch {
public:
    Stopwatch() : t0_(clock::ticks()) {}
    double seconds() const { return static_cast<double>(clock::ticks() - t0_) * clock::secondsPerTick(); }
    void reset() { t0_ = clock::ticks(); }

private:
    std::uint64_t t0_;
};

}  // namespace simopt
