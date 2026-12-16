/// @file
/// The reduced-space problem of the thesis (Sec. 2.2): R(z, u) = 0, F(z) = f(z, u(z)).
///
/// This is the engine's (type-erased) interface. User problems normally satisfy the
/// simopt::ReducedProblem concept instead (reduced_problem.hpp) and are adapted to it.
///
/// A Problem is immutable and reentrant: all mutable state (u, psi, buffers, warm starts) lives in
/// a Workspace created by the problem itself (Factory Method). Several workspaces (threads, or a
/// separate one for reference gradients) can share one Problem.
#pragma once

#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "simopt/core/solve.hpp"
#include "simopt/core/types.hpp"

namespace simopt::problems {

enum class Equation { State, Adjoint };

class Workspace {
public:
    virtual ~Workspace() = default;
};

/// Grid field for output (fields are written by the app layer, never by algorithms).
struct Field {
    std::string name;
    int rows = 0, cols = 0;   ///< cols = 1 for 1-D fields; column-major
    std::vector<double> x;    ///< 1-D node coordinates (per axis)
    Vec values;
};

/// Reference data used by the objective (for plots and checks).
struct Measurements {
    std::vector<int> index;   ///< linear index into the state vector
    std::vector<double> x, y; ///< physical coordinates (y empty in 1-D)
    Vec target;               ///< u*_i
    std::vector<double> z;    ///< third coordinate (3-D problems only)
};

/// Constants of the gradient-error bound of Sec. 4.1,
///   ||g~ - grad F(z)|| <= state ||R|| + adjoint ||r_psi||,
/// valid for ANY state residual R and adjoint residual r_psi (norms as reported by the solvers).
/// With them ARTEA's choice gamma_1 = zeta^ w / state, gamma_2 = zeta^ (1 - w) / adjoint makes
/// H.12 hold at every certified iteration.
struct ErrorConstants {
    double state = 0.0, adjoint = 0.0;
    bool dependsOnZ = true;  ///< false: the same constants hold for every z
    /// Second-order term for problems whose gradient is bilinear in (u, psi):
    ///   + quadratic * ||R|| * (stateGain ||R|| + ||r_psi||)   (0 for linear problems).
    double quadratic = 0.0, stateGain = 0.0;
    double gradNorm = std::numeric_limits<double>::quiet_NaN();  ///< ||grad F(z)|| if computed
    /// For z-dependent constants: rigorous upper bounds of the same constants at another z,
    /// derived from the quantities at the anchor (perturbation bounds, O(1) work), or nullopt
    /// where the bounds no longer hold. Empty: the constants must be recomputed at every new z.
    std::function<std::optional<ErrorConstants>(const Vec&)> near;
};

class Problem {
public:
    virtual ~Problem() = default;

    virtual std::string name() const = 0;
    virtual std::size_t designDim() const = 0;
    virtual std::size_t stateDim() const = 0;
    virtual std::unique_ptr<Workspace> makeWorkspace() const = 0;

    /// Solves R(z, u) = 0 until ||R||_2 < ctl.tol (residual as defined in the thesis).
    virtual SolveReport solveState(const Vec& z, const SolveControl& ctl, Workspace& ws) const = 0;
    /// Solves the adjoint equation at the state currently held by `ws`.
    virtual SolveReport solveAdjoint(const Vec& z, const SolveControl& ctl, Workspace& ws) const = 0;
    /// Reduced gradient grad_z F - (dR/dz)^T psi with the current (u, psi) of `ws`.
    virtual void reducedGradient(const Vec& z, const Workspace& ws, Vec& grad) const = 0;
    /// F(z) evaluated with the current state of `ws` (no solve).
    virtual double objective(const Vec& z, const Workspace& ws) const = 0;
    /// True when the reduced objective is quadratic in z (state linear in z, least-squares
    /// misfit), so its Hessian is constant and a Lipschitz constant estimated at one point is
    /// exact everywhere (used by the theory step rule).
    virtual bool constantHessian() const { return false; }
    /// Exact constants of the gradient-error bound at z, if the problem can compute them.
    virtual std::optional<ErrorConstants> errorConstants(const Vec& /*z*/) const { return std::nullopt; }
    virtual bool providesErrorConstants() const { return false; }
    /// State and adjoint at z by a direct method (a factorization), to rounding level, written into
    /// `ws` so that reducedGradient and objective give the exact gradient and F(z). Used for
    /// reference gradients (checks, H.12 measurements, Taylor tests); never inside a run. False if
    /// the problem has no direct solver (the reference then uses its iterative solvers at a tight
    /// tolerance).
    virtual bool solveExact(const Vec& /*z*/, Workspace& /*ws*/) const { return false; }
    virtual bool providesExactSolve() const { return false; }
    /// A constant step size known to work for this problem (used when the step is "auto").
    virtual std::optional<double> suggestedStep() const { return std::nullopt; }

    /// Forget the warm start of one equation (its next solve starts from zero).
    virtual void resetWarmStart(Workspace& ws, Equation eq) const = 0;
    void resetWarmStart(Workspace& ws) const {
        resetWarmStart(ws, Equation::State);
        resetWarmStart(ws, Equation::Adjoint);
    }

    virtual Field stateField(const Workspace& ws) const = 0;
    virtual Measurements measurements() const = 0;
    /// Replaces the measured data (same order and size as measurements().target), e.g. by noisy
    /// data. false: the problem does not support it (the default) or the size is wrong.
    virtual bool setData(const Vec& /*target*/) { return false; }
    /// The model's values at the measurements for the state in `ws`, in the order of
    /// measurements(): the data residual is predictions - measurements().target. The default reads
    /// them from stateField() at measurements().index; problems override it to avoid the copy.
    virtual void predictions(const Workspace& ws, Vec& out) const {
        const Field f = stateField(ws);
        const Measurements m = measurements();
        out.resize(m.index.size());
        for (std::size_t i = 0; i < m.index.size(); ++i) out[i] = f.values[static_cast<std::size_t>(m.index[i])];
    }
    /// Parameters for the run record (key, value as text).
    virtual std::vector<std::pair<std::string, std::string>> describe() const = 0;
};

}  // namespace simopt::problems
