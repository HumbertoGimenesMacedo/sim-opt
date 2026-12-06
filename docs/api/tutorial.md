# Tutorial: your own problem {#tutorial}

[TOC]

SimOpt solves **reduced-space** problems (thesis, Sec. 2.2): a design vector
\f$\mathbf{z}\in\mathbb{R}^n\f$, a state \f$\mathbf{u}(\mathbf{z})\f$ defined by a discretized
equation \f$\mathbf{R}(\mathbf{z},\mathbf{y}) = \mathbf{0}\f$, linear in the state variable \f$\mathbf{y}\f$ and solved by
\f$\mathbf{y} = \mathbf{u}(\mathbf{z})\f$, and the reduced objective \f$\widetilde{F}(\mathbf{z}) = F(\mathbf{z}, \mathbf{u}(\mathbf{z}))\f$. Its gradient comes from the adjoint
\f$\boldsymbol{\psi}(\mathbf{z})\f$,
\f[
  \left(\left.\frac{\partial \mathbf{R}}{\partial \mathbf{y}}\right\vert_{(\mathbf{z},\,\mathbf{u}(\mathbf{z}))}\right)^{\!\top} \boldsymbol{\psi}(\mathbf{z})
  = \nabla_{\mathbf{y}} F\big(\mathbf{z}, \mathbf{u}(\mathbf{z})\big),
  \qquad
  \nabla\widetilde{F}(\mathbf{z}) = \nabla_{\mathbf{z}} F\big(\mathbf{z}, \mathbf{u}(\mathbf{z})\big)
  - \left(\left.\frac{\partial \mathbf{R}}{\partial \mathbf{z}}\right\vert_{(\mathbf{z},\,\mathbf{u}(\mathbf{z}))}\right)^{\!\top} \boldsymbol{\psi}(\mathbf{z}) .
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
| `SolveReport solveState(z, ctl, State&) const` | iterate on \f$\mathbf{R}(\mathbf{z},\mathbf{y}) = \mathbf{0}\f$ until \f$\|\mathbf{R}\|_2 <\f$ `ctl.tol`; report the final residual |
| `SolveReport solveAdjoint(z, ctl, State&) const` | the same for the adjoint, at the state held by `State` |
| `double objective(z, const State&) const` | \f$F(\mathbf{z},\widetilde{\mathbf{u}})\f$ with the current approximation \f$\widetilde{\mathbf{u}}\f$ of the state (no solve) |
| `void gradient(z, const State&, Vec& g) const` | the reduced gradient with the current \f$(\mathbf{u},\boldsymbol\psi)\f$ |

The residuals are the heart of the method: ARTEA certifies the gradient through them, so the
solvers must stop on \f$\|\mathbf{R}\|_2\f$ (not on a relative change) and report it in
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
| `bool solveExact(const Vec& z, State& s) const` | a direct solver for the state and the adjoint: exact reference gradients (checks, H.12 measurements, Taylor test) and the `Direct` oracle |
| `bool constantHessian() const` | quadratic \f$\widetilde{F}\f$: the Lipschitz constant estimated once is exact (theory step with \f$\theta = 0.99\f$, no re-estimates) |
| `void resetWarmStart(State&, Equation) const` | cold start of one equation (default: a fresh `State`) |
| `Field stateField(const State&) const` | field output and animations (command-line program) |
| `Measurements measurements() const` | plots of the data |
| `double suggestedStep() const` | the constant step used when `StepOptions::t` is left at "auto" |
| `std::string name() const`, `std::size_t stateDim() const`, `describe()` | run records |

**Error constants.** If you can bound the gradient error by the residuals,
\f$\|\overline{\nabla}\widetilde F(\mathbf{z}) - \nabla\widetilde{F}(\mathbf{z})\|_2 \le D_R\|\mathbf{R}\|_2 + D_\psi\|\mathbf{r}_{\boldsymbol\psi}\|_2\f$,
return \f$(D_R, D_\psi)\f$ in simopt::ErrorConstants. For a state equation
\f$\mathbf{A}\,\mathbf{u}(\mathbf{z}) = \mathbf{B}\,\mathbf{z}\f$ with a least-squares misfit the error is linear in the residuals
and the constants are norms of fixed matrices (`tests/toy_problem.hpp` computes them for a
small problem; simopt::problems::Laplace2D does it with a sine transform). Without them, SimOpt
calibrates the constants from probe gradients during the run (simopt::oracle::CalibratedGamma).
When the design enters the operator, \f$\mathbf{A}(\mathbf{z})\,\mathbf{u}(\mathbf{z}) = \mathbf{b}(\mathbf{z})\f$, the gradient is
bilinear in \f$(\mathbf{u}, \boldsymbol\psi)\f$ and the bound gains a second-order term
\f$q\,\|\mathbf{R}\|_2\,(s\,\|\mathbf{R}\|_2 + \|\mathbf{r}_{\boldsymbol\psi}\|_2)\f$ (`quadratic`, `stateGain`); the gallery's
`conductivity`, `reaction` and `ode_experiments` derive it (see their headers).

## 2. Check the adjoint

A wrong adjoint is the usual bug. Check it once, at any point, against central differences and
by the Taylor test:

\snippet quickstart.cpp check

`relativeError` should be around \f$10^{-7}\f$ or below (simopt::checkGradient). The Taylor test
(simopt::taylorTest) halves \f$\varepsilon\f$ along a direction \f$\mathbf{v}\f$ and reports the observed
order of the remainder
\f[
  r_2(\varepsilon) = \big|\widetilde{F}(\mathbf{z} + \varepsilon\mathbf{v}) - \widetilde{F}(\mathbf{z}) - \varepsilon\,\nabla\widetilde{F}(\mathbf{z})^{\top}\mathbf{v}\big| ,
\f]
which is 2 if and only if the adjoint gradient is the derivative of \f$\widetilde{F}\f$ (a wrong gradient gives
order 1), down to the rounding level of \f$\widetilde{F}\f$. Both checks solve exactly when the problem has
`solveExact`. The same header offers simopt::referenceGradient (the exact gradient: direct solver,
or tight tolerances), simopt::estimateCurvature (the Hessian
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
| Oracle | `Artea` (Alg. 7), `FixedTolerance`, `Direct` | ARTEA parameters in simopt::oracle::ArteaParams (\f$\rho\f$, floors, ceilings); `FixedTolerance`: the exact gradient of the thesis (iterative solves at \f$\tau_R = \tau_\psi\f$); `Direct`: the exact gradient by the problem's `solveExact` |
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

## 5. Noisy data and regularization

Measured data carry noise: \f$\mathbf{d}^\delta = \mathbf{d} + \mathbf{e}\f$ with
\f$\|\mathbf{e}\|_2 = \delta\f$. The minimizer of \f$\widetilde{F}\f$ then fits the noise as well, and
on an ill-posed problem its error grows far beyond \f$\delta\f$. SimOpt provides the two classical
remedies. Both are driven by the discrepancy principle (Morozov):
\f[
  \left\|\mathbf{P}\,\mathbf{u}(\mathbf{z}) - \mathbf{d}^\delta\right\|_2 \le \tau\,\delta, \qquad \tau > 1,
\f]
where \f$\mathbf{P}\f$ takes the state to the measurements.

- **Early stopping**: `opt.stop.discrepancy = tau * delta` ends the run at the first iterate that
  satisfies the inequality (simopt::StopReason::Discrepancy).
- **Tikhonov**: simopt::problems::tikhonov wraps any problem as
  \f[
    \widetilde{F}_\alpha(\mathbf{z}) = \widetilde{F}(\mathbf{z}) + \alpha \left\|\mathbf{L}(\mathbf{z} - \mathbf{z}_p)\right\|_2^2,
    \qquad
    \nabla\widetilde{F}_\alpha(\mathbf{z}) = \nabla\widetilde{F}(\mathbf{z}) + 2\alpha\,\mathbf{L}^\top\mathbf{L}(\mathbf{z} - \mathbf{z}_p),
  \f]
  with \f$\mathbf{L} = \mathbf{I}\f$ or the first-difference matrix \f$\mathbf{D}\f$. The added term
  depends on \f$\mathbf{z}\f$ only, not on the state \f$\mathbf{y}\f$, so the state and adjoint
  equations and the error of the computed gradient are unchanged. The error constants carry over,
  and certified γ keeps H.12 at every iteration.
- **Choosing α**: simopt::discrepancyPrinciple minimizes \f$\widetilde{F}_\alpha\f$ for
  \f$\alpha = \alpha_0, \alpha_0 q, \alpha_0 q^2, \dots\f$, each run starting from the previous
  minimizer. It returns the first α whose minimizer satisfies the inequality, which is the largest
  such α in the sequence.

The data hooks are two optional members of your problem:
- `bool setData(const Vec&)` replaces the data, which simopt::addNoise uses to add Gaussian noise
  with a fixed seed;
- `void predictions(const State&, Vec&) const` gives \f$\mathbf{P}\,\mathbf{u}\f$. Without it, SimOpt
  reads \f$\mathbf{P}\,\mathbf{u}\f$ from `stateField` at `measurements().index`.

@code
auto problem = simopt::makeProblem(MyProblem{...});
const simopt::NoisyData noise = simopt::addNoise(*problem, 0.01, /*seed*/ 1);   // sigma = 1 %

simopt::Options early;                                   // early stopping
early.stop.discrepancy = 1.1 * noise.delta;
auto r1 = simopt::minimize(problem, z0, early);

simopt::DiscrepancyOptions d;                            // Tikhonov, alpha by Morozov
d.delta = noise.delta;
d.regularization.op = simopt::problems::TikhonovOptions::Operator::FirstDifference;
d.regularization.prior = z0;
auto r2 = simopt::discrepancyPrinciple(problem, z0, d);  // r2.alpha(), r2.z(), r2.path
@endcode

From the command line, the same choices are configuration keys:
- `data.noise` and `data.seed`;
- `regularization.alpha`, a number or `"discrepancy"`, with `operator`, `prior`, `alpha0`, `factor`;
- `stop.discrepancy`;
- \f$\tau\f$ is `data.tau`.

## 6. Use SimOpt from CMake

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

## 7. The thesis problems are examples too

simopt::problems::SecondOrderOde and simopt::problems::Laplace2D are ReducedProblem types written
against the same contract, with exact error constants, warm starts and the solvers of the thesis
(SOR with the relaxation of eq. 2.48; AF1 + Thomas and preconditioned GMRES). The command-line
program and its JSON presets are a thin layer over simopt::minimize.
