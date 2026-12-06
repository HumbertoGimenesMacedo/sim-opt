# Tutorial: your own problem {#tutorial}

[TOC]

SimOpt solves **reduced-space** problems (thesis, Sec. 2.2): a design vector
\f$\mathbf{z}\in\mathbb{R}^n\f$, a state \f$\mathbf{u}(\mathbf{z})\f$ defined by a discretized
equation \f$R(\mathbf{z},\mathbf{u}) = 0\f$, and an objective
\f$F(\mathbf{z}) = f(\mathbf{z}, \mathbf{u}(\mathbf{z}))\f$. Its gradient comes from the adjoint
equation,
\f[
  \Big(\frac{\partial R}{\partial \mathbf{u}}\Big)^{\!T} \boldsymbol\psi = \frac{\partial f}{\partial \mathbf{u}},
  \qquad
  \nabla F(\mathbf{z}) = \frac{\partial f}{\partial \mathbf{z}} - \Big(\frac{\partial R}{\partial \mathbf{z}}\Big)^{\!T} \boldsymbol\psi .
\f]
You bring the equations and the iterative solvers; SimOpt brings the oracle that decides how
accurately to solve them at each iteration (ARTEA), the descent method (IGDM-D) and the theory
that makes the combination converge.

## 1. Write the problem

A problem is a plain C++ type that satisfies the simopt::ReducedProblem concept: no base class,
no virtual functions. It owns the immutable data (mesh, measurements, coefficients); everything a
solve changes lives in a nested `State`, which SimOpt creates through `makeState()` and never looks
inside.

| Member | Contract |
|---|---|
| `struct State` | approximations of \f$\mathbf{u}\f$ and \f$\boldsymbol\psi\f$ (the warm starts of the next solves), work buffers |
| `std::size_t designDim() const` | \f$n\f$ |
| `State makeState() const` | a fresh state |
| `SolveReport solveState(z, ctl, State&) const` | iterate on \f$R(\mathbf{z},\mathbf{u}) = 0\f$ until \f$\|R\|_2 <\f$ `ctl.tol`; report the final residual |
| `SolveReport solveAdjoint(z, ctl, State&) const` | the same for the adjoint, at the state held by `State` |
| `double objective(z, const State&) const` | \f$f(\mathbf{z},\mathbf{u})\f$ with the current state (no solve) |
| `void gradient(z, const State&, Vec& g) const` | the reduced gradient with the current \f$(\mathbf{u},\boldsymbol\psi)\f$ |

The residuals are the heart of the method: ARTEA certifies the gradient through them, so the
solvers must stop on \f$\|R\|_2\f$ (not on a relative change) and report it in
simopt::SolveReport::residual. Fill simopt::SolveReport::work with a flop count if you can (the
certified controller splits the error budget by cost; otherwise the iteration count is used).

The example below finds the heat source of a rod from 12 temperature samples, with SOR as the
solver (`examples/rod.hpp`):

\include rod.hpp

### Optional members

Detected at compile time; leave out what you do not have.

| Member | What it enables |
|---|---|
| `std::optional<ErrorConstants> errorConstants(const Vec& z) const` | **certified** tolerances: H.12 at every iteration (see below) |
| `bool constantHessian() const` | quadratic \f$F\f$: the Lipschitz constant estimated once is exact (theory step with \f$\theta = 0.99\f$, no re-estimates) |
| `void resetWarmStart(State&, Equation) const` | cold start of one equation (default: a fresh `State`) |
| `Field stateField(const State&) const` | field output and animations (command-line program) |
| `Measurements measurements() const` | plots of the data |
| `double suggestedStep() const` | the constant step used when `StepOptions::t` is left at "auto" |
| `std::string name() const`, `std::size_t stateDim() const`, `describe()` | run records |

**Error constants.** If you can bound the gradient error by the residuals,
\f$\|\overline{\nabla}\widetilde F(\mathbf{z}) - \nabla F(\mathbf{z})\|_2 \le D_R\|R\|_2 + D_\psi\|r_\psi\|_2\f$,
return \f$(D_R, D_\psi)\f$ in simopt::ErrorConstants. For a linear state equation
\f$A\mathbf{u} = B\mathbf{z}\f$ with a least-squares misfit the error is linear in the residuals
and the constants are norms of fixed matrices (`tests/toy_problem.hpp` computes them for a
small problem; simopt::problems::Laplace2D does it with a sine transform). Without them, SimOpt
calibrates the constants from probe gradients during the run (simopt::oracle::CalibratedGamma).

## 2. Check the adjoint

A wrong adjoint is the usual bug. Compare it with central differences once, at any point:

\snippet quickstart.cpp check

`relativeError` should be around \f$10^{-7}\f$ or below (simopt::checkGradient). The same header
offers simopt::referenceGradient (tight tolerances), simopt::estimateCurvature (the Hessian
spectrum: \f$L\f$ and the condition number) and simopt::admissibleStep (the H.13 bound on a
constant step).

## 3. Minimize

\snippet quickstart.cpp minimize

simopt::minimize builds the oracle, the tolerance controller, the direction and the step rule
from simopt::Options, runs IGDM-D and returns a simopt::Result with the final iterate, the stop
reason and the solver statistics. Use simopt::Minimizer instead to attach event sinks or to read
what was resolved (for example the theory step's \f$L\f$ and factor) before the run.

The callback is called at every iteration (simopt::Minimizer::onIteration takes a stride);
returning `false` ends the run at that iterate with simopt::StopReason::UserRequested.

## 4. Options

Every choice of the thesis is an option. Values left at NaN / `nullopt` are derived as in the
recommended preset.

| Family | Choices | Notes |
|---|---|---|
| Method presets | simopt::Options::gd(), simopt::Options::igd(), simopt::Options::ibfgs() (default) | exact gradients + steepest descent; ARTEA + steepest descent; ARTEA + BFGS |
| Oracle | `Artea` (Alg. 7), `FixedTolerance` | ARTEA parameters in simopt::oracle::ArteaParams (\f$\rho\f$, floors, ceilings) |
| \f$\gamma\f$ | `Auto`, `Certified`, `Calibrated`, `Fixed`, `Scheduled`, `Custom` | `Auto`: certified if the problem gives error constants, else calibrated; \f$\zeta = \text{safety}\cdot c_1'/c_2'\f$ |
| Direction | `SteepestDescent`, `Bfgs`, `Custom` | always under simopt::optim::H8Safeguard: any rule keeps the theory |
| Step | `Theory` (default), `Constant`, `Diminishing` | Theory: \f$t = \theta\,\text{factor}/L_k\f$ (H.13, Thm. 6.4); Diminishing: \f$t/(k+b)\f$ (Sec. 6.2.2) |
| Stop | simopt::optim::StoppingRule | \f$\|\widetilde{\mathbf{g}}_k\| <\f$ `gradTol`, iterations, time, divergence |

`examples/options_tour.cpp` runs the rod problem with all of them, including a user-defined
heavy-ball direction:

\snippet options_tour.cpp custom_direction

\snippet options_tour.cpp use_custom_direction

and a constant step checked against H.13 (`StepOptions::checkAdmissible` reports a step above the
bound in simopt::Result::warnings).

## 5. Use SimOpt from CMake

Installed package:

```cmake
find_package(SimOpt 3 REQUIRED)
target_link_libraries(my_program PRIVATE SimOpt::core)
```

or straight from GitHub:

```cmake
include(FetchContent)
FetchContent_Declare(SimOpt GIT_REPOSITORY https://github.com/HumbertoGimenesMacedo/sim-opt.git GIT_TAG v3.0.0)
FetchContent_MakeAvailable(SimOpt)
target_link_libraries(my_program PRIVATE SimOpt::core)
```

SimOpt needs C++23 (GCC 14, Clang 18, MSVC 19.37 or later) and has no other dependency.

## 6. The thesis problems are examples too

simopt::problems::SecondOrderOde and simopt::problems::Laplace2D are ReducedProblem types written
against the same contract, with exact error constants, warm starts and the solvers of the thesis
(SOR with the relaxation of eq. 2.48; AF1 + Thomas and preconditioned GMRES). The command-line
program and its JSON presets are a thin layer over simopt::minimize.
