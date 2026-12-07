"""SimOpt: inexact first-order methods for PDE/ODE-constrained optimization (ARTEA + IGDM-D).

The C++ library through nanobind. Vectors are NumPy float64 arrays (any 1-D sequence of numbers
is accepted). The optimization runs in C++ without the GIL.

Built-in problems (the thesis problems and the gallery)::

    import simopt
    p = simopt.problem("conductivity")             # parameters as keywords: N=..., z_true=[...]
    r = simopt.minimize(p, simopt.default_z0("conductivity"))
    print(r.stop, r.iterations, r.z)

Options mirror simopt::Options::

    opt = simopt.Options.igd()                     # or Options() (IBFGS), Options.gd()
    opt.stop.grad_tol = 1e-8
    opt.oracle.gamma.kind = simopt.GammaKind.Certified

A problem written in Python is any object with these methods (see PythonProblem)::

    design_dim() -> int
    make_state() -> object                         # whatever the solves mutate (warm starts)
    solve_state(z, tol, state) -> residual         # or (residual, iterations), or SolveReport;
    solve_adjoint(z, tol, state) -> residual       #   iterate until ||residual||_2 < tol
    objective(z, state) -> float                   # F(z, y) at the state held by `state`
    gradient(z, state) -> array                    # grad_z F - (dR/dz)^T psi

Command-line configurations run as `simopt run` does: simopt.run({"problem": {"type": "beam"}}).
"""
from __future__ import annotations

from ._simopt import (  # noqa: F401
    __version__,
    ArteaParams,
    BfgsOptions,
    CalibratedGammaOptions,
    CertifiedGammaOptions,
    CurvatureEstimate,
    CurvaturePolicy,
    DirectionKind,
    DirectionOptions,
    DiscrepancyResult,
    DiscrepancyStep,
    GammaKind,
    GammaOptions,
    GradientCheck,
    H8Params,
    InitialScaling,
    Iterate,
    NoisyData,
    Options,
    OracleKind,
    OracleOptions,
    Problem,
    ReferenceGradient,
    Result,
    SolveReport,
    SolveStatus,
    StepBound,
    StepKind,
    StepOptions,
    StoppingRule,
    TaylorTest,
    add_noise,
    admissible_step,
    check_gradient,
    data_residual,
    default_z0,
    discrepancy_principle,
    estimate_curvature,
    minimize,
    problem,
    problem_defaults,
    problem_types,
    reference_gradient,
    resolve,
    run,
    taylor_test,
    tikhonov,
    wrap,
)


class PythonProblem:
    """Optional base class of a problem written in Python: documents the protocol.

    Subclassing is not required; any object with the required methods works. The optional
    methods below are used when present (delete the ones you do not implement, since their
    presence is what SimOpt checks).
    """

    # ---- required ----
    def design_dim(self) -> int:
        raise NotImplementedError

    def make_state(self):
        """A fresh state: the arrays the solves fill (u, psi, ...); also their warm starts."""
        return None

    def solve_state(self, z, tol, state):
        """Solve R(z, y) = 0 into `state` until ||R||_2 < tol; return the final residual norm
        (or (residual, iterations), or a SolveReport)."""
        raise NotImplementedError

    def solve_adjoint(self, z, tol, state):
        """Solve the adjoint equation at the state held by `state`; same return value."""
        raise NotImplementedError

    def objective(self, z, state) -> float:
        raise NotImplementedError

    def gradient(self, z, state):
        """The reduced gradient grad_z F - (dR/dz)^T psi with the (y, psi) held by `state`."""
        raise NotImplementedError

    # ---- optional (uncomment in a subclass) ----
    # def name(self) -> str
    # def state_dim(self) -> int
    # def error_constants(self, z) -> dict | None   {"state", "adjoint"[, "depends_on_z",
    #                                                "quadratic", "state_gain"]}: certified gamma
    # def solve_exact(self, z, state) -> bool       direct solve (reference gradients, checks)
    # def constant_hessian(self) -> bool
    # def reset_warm_start(self, state, equation)   equation: "state" | "adjoint"
    # def measurements(self) -> dict | array        {"target"[, "index", "x", "y"]}
    # def set_data(self, d) -> bool                 noisy data (simopt.add_noise)
    # def predictions(self, state) -> array         the model at the measurements
    # def state_field(self, state) -> array
    # def describe(self) -> dict
    # def suggested_step(self) -> float
