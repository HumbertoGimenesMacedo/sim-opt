"""SimOpt: inexact first-order methods for PDE/ODE-constrained optimization (ARTEA + IGDM-D).

The C++ library through nanobind. Vectors are NumPy float64 arrays (any 1-D sequence of numbers
is accepted). The optimization runs in C++ without the GIL.

Built-in problems (the thesis problems and the gallery)::

    import simopt
    p = simopt.problem("conductivity")             # parameters as keywords: N=..., z_true=[...]
    r = simopt.minimize(p, simopt.default_z0("conductivity"))
    print(r.stop, r.iterations, r.z)

Without options, a built-in problem runs with its recommended ones (recommended_options(name), the
values `simopt run` uses) and a problem of your own with Options(). Options mirror simopt::Options::

    opt = simopt.Options("igd", grad_tol=1e-8)     # or "ibfgs" (the default), "gd"
    opt.oracle.gamma.kind = simopt.GammaKind.Certified
    opt.direction.custom = lambda k, z, g: -g / L  # any direction; H.8 is enforced on it
    r = simopt.minimize(p, z0, opt, history=True)  # r.history["grad_norm"], ...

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

import copyreg as _copyreg
import enum as _enum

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
    H8Length,
    H8Params,
    H8Test,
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
    recommended_options,
    reference_gradient,
    resolve,
    run,
    taylor_test,
    tikhonov,
    wrap,
)


__all__ = [
    "__version__",
    "add_noise",
    "admissible_step",
    "ArteaParams",
    "BfgsOptions",
    "CalibratedGammaOptions",
    "CertifiedGammaOptions",
    "check_gradient",
    "CurvatureEstimate",
    "CurvaturePolicy",
    "data_residual",
    "default_z0",
    "DirectionKind",
    "DirectionOptions",
    "discrepancy_principle",
    "DiscrepancyResult",
    "DiscrepancyStep",
    "estimate_curvature",
    "GammaKind",
    "GammaOptions",
    "GradientCheck",
    "H8Length",
    "H8Params",
    "H8Test",
    "InitialScaling",
    "Iterate",
    "minimize",
    "NoisyData",
    "Options",
    "OracleKind",
    "OracleOptions",
    "Problem",
    "problem",
    "problem_defaults",
    "problem_types",
    "PythonProblem",
    "recommended_options",
    "reference_gradient",
    "ReferenceGradient",
    "resolve",
    "Result",
    "run",
    "SolveReport",
    "SolveStatus",
    "StepBound",
    "StepKind",
    "StepOptions",
    "StoppingRule",
    "taylor_test",
    "TaylorTest",
    "tikhonov",
    "wrap",
]


# ---- the option classes: readable, comparable and picklable (they are plain settings) ----
_OPTION_TYPES = (ArteaParams, BfgsOptions, CalibratedGammaOptions, CertifiedGammaOptions, DirectionOptions,
                 GammaOptions, H8Params, OracleOptions, Options, StepOptions, StoppingRule)


def _fields(cls):
    return [n for n, v in vars(cls).items() if isinstance(v, property)]


def _state(o):
    """The settings of an option object, with `kind` last: setting a custom rule changes it."""
    return {n: getattr(o, n) for n in sorted(_fields(type(o)), key=lambda n: (n == "kind", n))}


def _restore(cls, state):
    o = cls()
    for name, value in state.items():
        if value is not None:
            setattr(o, name, value)
    return o


def _repr(o, default=None):
    """Only what differs from the defaults, so that a printed Options is short."""
    default = type(o)() if default is None else default
    parts = []
    for name in _fields(type(o)):
        value, base = getattr(o, name), getattr(default, name)
        if isinstance(value, _OPTION_TYPES):
            text = _repr(value, base)
            if base is None or not text.endswith("()"):
                parts.append(f"{name}={text}")
        elif not (value == base or value != value and base != base):  # NaN: "automatic"
            parts.append(f"{name}={value.name if isinstance(value, _enum.Enum) else repr(value)}")
    return f"{type(o).__name__}({', '.join(parts)})"


for _cls in _OPTION_TYPES:
    _copyreg.pickle(_cls, lambda o: (_restore, (type(o), _state(o))))
    _cls.__repr__ = lambda o: _repr(o)
del _cls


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
