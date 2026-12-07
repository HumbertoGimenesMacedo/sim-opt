<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/media/banner_dark.png">
    <img src="docs/media/banner_light.png" alt="SimOpt: optimization constrained by differential equations, with gradients that are never exact, and provably good enough" width="100%">
  </picture>
</p>

<p align="center">
<a href="https://github.com/HumbertoGimenesMacedo/sim-opt/actions/workflows/ci.yml"><img src="https://github.com/HumbertoGimenesMacedo/sim-opt/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
<a href="https://github.com/HumbertoGimenesMacedo/sim-opt/releases/latest"><img src="https://img.shields.io/github/v/release/HumbertoGimenesMacedo/sim-opt?color=E69F00" alt="Release"></a>
<a href="https://humbertogimenesmacedo.github.io/sim-opt/"><img src="https://img.shields.io/badge/docs-API%20reference-56B4E9.svg" alt="API docs"></a>
<a href="https://doi.org/10.1007/s40314-026-03794-2"><img src="https://img.shields.io/badge/DOI-10.1007%2Fs40314--026--03794--2-CC79A7.svg" alt="Article"></a>
<a href="CMakeLists.txt"><img src="https://img.shields.io/badge/C%2B%2B-23-009E73.svg" alt="C++23"></a>
<a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-0072B2.svg" alt="License: MIT"></a>
</p>

<p align="center">
<a href="#quick-start"><b>Quick start</b></a> ·
<a href="#use-simopt-on-your-own-problem"><b>Your own problem</b></a> ·
<a href="#gallery"><b>Gallery</b></a> ·
<a href="#how-it-works"><b>How it works</b></a> ·
<a href="#results"><b>Results</b></a> ·
<a href="https://humbertogimenesmacedo.github.io/sim-opt/"><b>API docs</b></a> ·
<a href="#citing-simopt"><b>Citing</b></a>
</p>

<p align="center">
  <a href="docs/media/gallery/plume.mp4"><img src="docs/media/gallery/plume.gif" alt="IBFGS finding the emission rates of six pollution sources in a wind field: the computed concentration settles onto the measurements" width="100%"></a>
  <br>
  <sub><b>Finding the sources of a pollution plume.</b> Six emission rates of an advection–diffusion model,
  recovered from 64 concentration samples to 10⁻⁹. The concentration (surface) settles onto the
  measurements (orange) while SimOpt decides, at every iteration, how accurately GMRES must solve the
  state and adjoint equations. <a href="docs/media/gallery/plume.mp4">1080p video</a> · <a href="#gallery">the other problems in the gallery</a></sub>
</p>

SimOpt fits the parameters of a model governed by differential equations to measurements, with
**gradients that are never exact**. Every state and adjoint equation is solved only as accurately
as the current iterate needs, and the descent method is built to tolerate exactly that error. You
bring the equations and your own solvers; SimOpt decides the tolerances and does the optimization.

> [!NOTE]
> SimOpt implements the methods of the doctoral thesis *Métodos inexatos de primeira ordem com
> direções gerais em otimização restrita por equações diferenciais* (TD008/2026, ITA/UNIFESP).
> Its central results are published, open access, as H. G. Macedo and L. F. Bueno,
> [*An inexact first-order descent method with general directions: theory and applications to
> DE-constrained optimization*](https://doi.org/10.1007/s40314-026-03794-2),
> Comp. Appl. Math. **45**, 413 (2026).

## At a glance

<table>
<tr>
<td width="33%" valign="top">

### 29×
**faster than the thesis settings**, with the same methods, solvers and stopping test
([validation](#validation)).

</td>
<td width="33%" valign="top">

### 100 %
**of the iterations meet H.12** with the certified tolerance controller, which uses the exact
constants of the error bound ([H.12](#h12-at-every-iteration)).

</td>
<td width="33%" valign="top">

### 0.7 µs
**per ODE iteration.** No allocation in the iteration loop, the reduced gradient in O(M), and
cache-blocked kernels.

</td>
</tr>
<tr>
<td valign="top">

### 24 / 24
**runs reproduced bit for bit.** Each run records its resolved configuration, build and exact
final gradient.

</td>
<td valign="top">

### 8 problems
**with tests and videos**: the two problems of the thesis and a [gallery](#gallery) of six more
inverse problems.

</td>
<td valign="top">

### 1 call
**`simopt::minimize`** on a plain type with your equations. No base class, no framework to
inherit ([how](#use-simopt-on-your-own-problem)).

</td>
</tr>
</table>

## Quick start

**Download and run.** Executables for Linux and Windows, with no installation and no dependencies,
are attached to every [release](https://github.com/HumbertoGimenesMacedo/sim-opt/releases/latest).
The `…-v3` builds are faster on Intel Haswell, AMD Zen and newer processors (AVX2, FMA).

```bash
bin/simopt run configs/recommended/ode_ibfgs.json --out runs/ode
bin/simopt problems          # every problem it knows
```

**Build from source.** You need a C++23 compiler (GCC ≥ 14, Clang ≥ 18, MinGW-w64 GCC ≥ 14),
CMake ≥ 3.21 and Ninja. nlohmann_json and Catch2 are fetched if they are not installed.
`--preset x86-64-v3` or `--preset native` runs 1.2–1.5× faster than the portable build
([measurements](docs/PARAMETERS.md#e10--implementation-choices-that-leave-the-method-unchanged)).

```bash
cmake --preset release
cmake --build --preset release
ctest --preset release       # unit, contract and theory tests
build/release/simopt run configs/recommended/ode_ibfgs.json --out runs/ode
```

A configuration names a preset and overrides only what it needs. Unknown keys are rejected with a
suggestion.

```json
{
  "preset": "recommended",
  "method": "ibfgs",
  "problem": { "type": "laplace", "M": 64 },
  "output":  { "dir": "runs/laplace_ibfgs_M64", "snapshots": 40 }
}
```

```bash
simopt run cfg.json --set problem.M=48 --out runs/m48   # override any value
simopt resolve cfg.json                                 # fully resolved configuration
simopt check-gradient cfg.json                          # adjoint vs finite differences and Taylor test
simopt defaults thesis ode ibfgs                        # preset defaults
```

Each run directory holds `run.json` (resolved configuration, summary, exact final gradient,
build), `iterations.csv`, `measurements.csv`, `field_u.csv` and, with `output.snapshots`,
`snapshots.csv`.

<details>
<summary><b>Figures and animations</b> (Python)</summary>

```bash
pip install -e python
simopt-analysis summary runs/*
simopt-analysis plot runs/* --out figures/        # LaTeX-typeset PDF + PNG
simopt-analysis animate runs/laplace_ibfgs_M64    # MP4 (1080p) + GIF, needs ffmpeg

python experiments/validate.py                    # thesis vs recommended, 24 runs
python experiments/gallery.py --videos            # every figure and video of this page
python experiments/problem_gallery.py             # the gallery runs and videos
```

See [`python/README.md`](python/README.md).

</details>

## Use SimOpt on your own problem

SimOpt is also a C++ library. Your problem is a plain type with your state and adjoint equations
and your own solvers. Any solver works (SOR, CG, GMRES, a direct factorization), as long as it
stops when its residual is below the tolerance that SimOpt asks for.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/media/workflow_dark.png">
    <img src="docs/media/workflow_light.png" alt="Three steps: write your equations, check the adjoint, call simopt::minimize; SimOpt runs ARTEA, the certified tolerance controller and IGDM-D" width="100%">
  </picture>
</p>

The example below is complete and runs as it is ([`examples/rod.hpp`](examples/rod.hpp),
[`examples/quickstart.cpp`](examples/quickstart.cpp)). It finds the heat source of a rod from 12
temperature samples:

```math
-\frac{\partial^2 u}{\partial x^2}(x; \mathbf{z}) = \sum_{j=1}^{4} z_j \sin(j\pi x)\ \text{ in } (0,1),\quad u(0; \mathbf{z}) = u(1; \mathbf{z}) = 0,\qquad
\widetilde{F}(\mathbf{z}) = \sum_{i=1}^{12} \bigl(u(x_i; \mathbf{z}) - d_i\bigr)^2 .
```

Discretized by central differences on $`M`$ interior nodes, the state $`\mathbf{u}(\mathbf{z}) \in \mathbb{R}^M`$
solves $`\mathbf{A}\,\mathbf{u}(\mathbf{z}) = \mathbf{b}(\mathbf{z})`$ with $`\mathbf{A} = h^{-2}\,\mathrm{tridiag}(-1, 2, -1)`$,
and the adjoint $`\boldsymbol{\psi}(\mathbf{z})`$ solves $`\mathbf{A}^{\top} \boldsymbol{\psi}(\mathbf{z}) = \nabla_{\mathbf{y}} F\bigl(\mathbf{z}, \mathbf{u}(\mathbf{z})\bigr)`$.

### 1 · Write your problem

<details open>
<summary>Six members make a <code>simopt::ReducedProblem</code> (checked at compile time)</summary>

```cpp
#include <simopt/reduced_problem.hpp>

class HeatSource {
public:
    struct State { simopt::Vec u, psi; };   // what a solve changes; also the next warm start

    std::size_t designDim() const { return n_; }
    State makeState() const { return {simopt::Vec(M_, 0.0), simopt::Vec(M_, 0.0)}; }

    // A u = Phi z, until ||A u - Phi z|| < ctl.tol: the tolerance SimOpt chose for this iterate
    simopt::SolveReport solveState(const simopt::Vec& z, const simopt::SolveControl& ctl, State& s) const {
        simopt::Vec b(M_, 0.0);
        for (std::size_t j = 0; j < n_; ++j)
            for (int i = 0; i < M_; ++i) b[i] += z[j] * phi_[j][i];
        return sor(b, ctl, s.u);                  // your solver, your stopping test
    }
    // A^T psi = dF/du = 2 (u_i - d_i) at the sensors
    simopt::SolveReport solveAdjoint(const simopt::Vec&, const simopt::SolveControl& ctl, State& s) const {
        simopt::Vec b(M_, 0.0);
        for (std::size_t k = 0; k < sensors_.size(); ++k) b[sensors_[k]] = 2.0 * (s.u[sensors_[k]] - data_[k]);
        return sor(b, ctl, s.psi);
    }
    double objective(const simopt::Vec&, const State& s) const {
        double f = 0.0;
        for (std::size_t k = 0; k < sensors_.size(); ++k) f += std::pow(s.u[sensors_[k]] - data_[k], 2);
        return f;
    }
    // reduced gradient: grad F = -(dR/dz)^T psi = Phi^T psi
    void gradient(const simopt::Vec&, const State& s, simopt::Vec& g) const {
        g.assign(n_, 0.0);
        for (std::size_t j = 0; j < n_; ++j) g[j] = simopt::dot(phi_[j], s.psi);
    }
    // ... constructor (grid, sensors, synthetic data) and the SOR solver: see examples/rod.hpp
};
```

</details>

### 2 · Check the adjoint

A wrong adjoint is the most common bug. Check it once, at any point, two ways:

```cpp
const simopt::Vec z = {0.3, 0.2, -0.1, 0.5};
const auto check = simopt::checkGradient(problem, z);   // central differences of F
std::println("adjoint vs finite differences: relative error {:.2e}", check.relativeError);
const auto taylor = simopt::taylorTest(problem, z);     // remainder along a direction v
std::println("Taylor test: order {:.3f} ({})", taylor.order, taylor.passed ? "passed" : "FAILED");
```

The Taylor test halves $`\varepsilon`$ and watches the remainder
$`\bigl|\widetilde{F}(\mathbf{z} + \varepsilon\mathbf{v}) - \widetilde{F}(\mathbf{z}) - \varepsilon\,\nabla\widetilde{F}(\mathbf{z})^{\top}\mathbf{v}\bigr|`$:
it decreases as $`\varepsilon^2`$ (order 2) if and only if the adjoint gradient is the derivative of $`\widetilde{F}`$;
a wrong gradient gives order 1. Both checks use exact solves when the problem has a direct solver
(`bool solveExact(const Vec& z, State& s) const`).

### 3 · Minimize

```cpp
#include <simopt/minimize.hpp>

simopt::Options opt;          // IBFGS + ARTEA; or simopt::Options::igd(), ::gd()
opt.stop.gradTol = 1e-8;
const auto r = simopt::minimize(problem, z0, opt, [](const simopt::IterationEvent& e) {
    if (e.k % 1000 == 0) std::println("k = {:4d}   F = {:.3e}   |g~| = {:.3e}", e.k, e.objective, e.gradNorm);
    return true;              // return false to stop the run here
});
```

```text
adjoint vs finite differences: relative error 3.72e-08
  k =    0   F = 6.698e-02   |g~| = 1.292e-01
  k = 1000   F = 1.219e-06   |g~| = 3.862e-05
  k = 2000   F = 6.241e-09   |g~| = 2.799e-06
  k = 3000   F = 3.194e-11   |g~| = 1.952e-07
  k = 4000   F = 1.633e-13   |g~| = 1.441e-08

converged after 4136 iterations (4141 state and 4145 adjoint solves, 0.067 s)
  z[0] = +1.000000   (true +1.000000)
  z[1] = -0.500000   (true -0.500000)
  z[2] = +0.250002   (true +0.250000)
  z[3] = +0.799983   (true +0.800000)
```

### Link it

```cmake
find_package(SimOpt 3 REQUIRED)            # after installing SimOpt, or FetchContent_Declare(...)
target_link_libraries(my_app PRIVATE SimOpt::core)
```

### Make it yours

Every choice of the thesis is an option, and the optional members of your problem unlock more:

| You want | Write |
|---|---|
| steepest descent with ARTEA (IGD), or exact gradients (GD) | `simopt::Options::igd()`, `simopt::Options::gd()` |
| H.12 certified at every iteration | add `std::optional<simopt::ErrorConstants> errorConstants(const Vec& z) const` |
| the exact step of H.13 for a quadratic $`\widetilde{F}`$ | add `bool constantHessian() const { return true; }` |
| exact reference gradients (checks, H.12 measurements, the `direct` oracle) | add `bool solveExact(const Vec& z, State& s) const` (a direct solver) |
| a constant or diminishing step | `opt.step.kind = simopt::StepOptions::Kind::Constant;` and `opt.step.t` |
| fixed, scheduled or your own tolerance control | `opt.oracle.gamma.kind = simopt::GammaOptions::Kind::Fixed` (or `Scheduled`, `Custom`) |
| your own direction (kept safe by the H.8 safeguard) | `opt.direction.kind = simopt::DirectionOptions::Kind::Custom` and `opt.direction.custom` |
| noisy data | `simopt::addNoise(*problem, 0.01)` (your problem adds `bool setData(const Vec&)`) |
| Tikhonov regularization $`\alpha\left\|\mathbf{L}(\mathbf{z} - \mathbf{z}_p)\right\|_2^2`$ | `simopt::problems::tikhonov(problem, {.alpha = 1e-3})` (certified γ still holds) |
| early stopping or α by the discrepancy principle | `opt.stop.discrepancy = 1.1 * noise.delta`, `simopt::discrepancyPrinciple(problem, z0, {.delta = noise.delta})` |
| videos like the ones on this page | add `stateField(s)` and `measurements()`, register the type with `simopt::app::registerProblem` ([as the gallery does](apps/simopt/gallery.cpp)) and run it with `output.snapshots` |

The [tutorial](https://humbertogimenesmacedo.github.io/sim-opt/tutorial.html) builds the example
step by step, and [`examples/options_tour.cpp`](examples/options_tour.cpp) runs every option.

### From Python

The same engine is a Python module (nanobind; not on PyPI). `pip install .` at the root of the
repository builds it (a C++23 compiler is needed); vectors are NumPy arrays, and the run itself
happens in C++ without the GIL.

```python
import simopt

p = simopt.problem("conductivity")                      # the thesis and gallery problems by name
r = simopt.minimize(p, simopt.default_z0("conductivity"))
print(r.stop, r.iterations, r.z)

opt = simopt.Options.igd()                              # every option of simopt::Options
opt.stop.grad_tol = 1e-8
simopt.minimize(p, r.z, opt, callback=lambda it: print(it.k, it.grad_norm), every=1000)
simopt.run({"problem": {"type": "beam"}})              # a configuration, as `simopt run` does
```

A problem can also be written in Python: any object with `design_dim()`, `make_state()`,
`solve_state(z, tol, state)`, `solve_adjoint(z, tol, state)`, `objective(z, state)` and
`gradient(z, state)`, where the solves iterate until the residual 2-norm is below `tol`. Optional
methods add the same features as in C++: `error_constants(z)` for certified γ, `solve_exact`,
`measurements` / `set_data` / `predictions` for noisy data, and others.
[`examples/python/heat_source_rod.py`](examples/python/heat_source_rod.py) is complete. It finds
the source of a diffusion-reaction rod, $`\mathbf{A}\,\mathbf{u}(\mathbf{z}) = \mathbf{B}\,\mathbf{z}`$,
with conjugate gradients written in NumPy, and reaches $`\mathbf{z}_{\mathrm{true}}`$ in 542
iterations (0.15 s) with certified γ. The checks (`check_gradient`, `taylor_test`), `add_noise`,
`tikhonov` and `discrepancy_principle` take either kind of problem.

## Gallery

Six inverse problems written against the same contract
([`examples/gallery`](examples/gallery), [details](https://humbertogimenesmacedo.github.io/sim-opt/gallery.html)).
Each one has its own solver and adjoint, data generated from known parameters, and a test that
the run ends within 10⁻⁶ of them. All state equations are linear in the state. Each design sits
where the state depends on it as simply as the physics allows, and is kept small and well seen by
the sensors, so the objective is well conditioned and its minimizer unique.

<table>
<tr>
<td width="50%" valign="top">

**Beam** · damage detection<br>
<a href="docs/media/gallery/beam.mp4"><img src="docs/media/gallery/beam.gif" alt="IBFGS recovering the flexibility of a damaged beam" width="100%"></a>
<sub>Flexibility 1/EI of 6 segments of an Euler–Bernoulli beam from 15 deflections.</sub><br>
`SOR` `certified γ` `quadratic F̃` `error 3·10⁻⁷`

</td>
<td width="50%" valign="top">

**Heat source** · locating a source in a plate<br>
<a href="docs/media/gallery/heat_source.mp4"><img src="docs/media/gallery/heat_source.gif" alt="IBFGS locating a heat source in a plate" width="100%"></a>
<sub>Power, position and width of a Gaussian source from 81 temperatures (2-D Poisson).</sub><br>
`SOR 2-D` `certified γ` `error 2·10⁻⁹`

</td>
</tr>
<tr>
<td valign="top">

**Plume** · pollution sources in a wind field<br>
<a href="docs/media/gallery/plume.mp4"><img src="docs/media/gallery/plume.gif" alt="IBFGS finding the pollution sources of a plume" width="100%"></a>
<sub>Emission rates of 6 candidate sources, advection–diffusion with upwind differences.</sub><br>
`GMRES` `certified γ` `quadratic F̃` `error 1·10⁻⁹`

</td>
<td valign="top">

**Conductivity** · k(x) of a bar<br>
<a href="docs/media/gallery/conductivity.mp4"><img src="docs/media/gallery/conductivity.gif" alt="IBFGS recovering the conductivity of a bar" width="100%"></a>
<sub>log k on 5 hats from 20 temperatures, with a heat flux at one end.</sub><br>
`PCG` `certified γ` `error 2·10⁻⁷`

</td>
</tr>
<tr>
<td valign="top">

**Reaction** · reaction rate of a medium<br>
<a href="docs/media/gallery/reaction.mp4"><img src="docs/media/gallery/reaction.gif" alt="IBFGS recovering the reaction rate of a medium" width="100%"></a>
<sub>log c(x) on 7 hats of a reaction–diffusion equation from 20 concentrations.</sub><br>
`SOR` `certified γ` `error 7·10⁻⁸`

</td>
<td valign="top">

**The thesis ODE, identifiable** · three experiments<br>
<a href="docs/media/gallery/ode_experiments.mp4"><img src="docs/media/gallery/ode_experiments.gif" alt="IBFGS recovering the operator and the source of the thesis ODE" width="100%"></a>
<sub>u″ + a u′ + b u = c₀P₀ + c₁P₁ + c₂P₂ (shifted Legendre polynomials). From one solution it is not identifiable (cond 3.5·10¹¹); with three experiments, cond 4·10².</sub><br>
`SOR` `certified γ` `error 6·10⁻⁷`

</td>
</tr>
</table>

<sub>Click an animation for its 1080p MP4. Errors are max |z − z<sub>true</sub>| at the end of the run.</sub>

```sh
simopt problems                              # ode, laplace and the six above
simopt run configs/gallery/plume.json
python experiments/problem_gallery.py        # all six runs, with videos
```

## The thesis problems

<table>
<tr>
<td width="50%" valign="top">

**ODE** · parameter identification (Sec. 2.2)<br>
<a href="docs/media/ode_ibfgs.mp4"><img src="docs/media/ode_ibfgs.gif" alt="IBFGS fitting the solution of a boundary-value problem to 12 measurements" width="100%"></a>
<sub>The 8 coefficients and boundary values of a 1-D boundary-value problem from 12 measurements.</sub><br>
`SOR` `certified γ`

</td>
<td width="50%" valign="top">

**Laplace** · boundary control (Sec. 2.3)<br>
<a href="docs/media/laplace_ibfgs.mp4"><img src="docs/media/laplace_ibfgs.gif" alt="IBFGS steering the solution of the Laplace equation through the measured nodes" width="100%"></a>
<sub>A boundary control of the 2-D Laplace equation from interior measurements.</sub><br>
`AF1/ADI` `GMRES` `certified γ`

</td>
</tr>
</table>

```math
\begin{aligned}
&\textbf{ODE:}\quad \min_{\mathbf{z} \in \mathbb{R}^8} \sum_{i \in I} \bigl(u(x_i; \mathbf{z}) - u^*_i\bigr)^2 + \lambda\,(z_0 - 1)^2
\ \text{ s.t. } z_0 u'' + z_1 u' + z_2 u = z_3 + z_4 x + z_5 x^2,\ u(0) = z_6,\ u(1) = z_7,\\
&\textbf{Laplace:}\quad \min_{\mathbf{z} \in \mathbb{R}^3} \sum_{i \in I} \bigl(u(x_i, y_i; \mathbf{z}) - u^*_i\bigr)^2
\ \text{ s.t. } \Delta u = 0 \text{ in } (0,1)^2,\ u(1, y) = z_0 + z_1 y + z_2 y^2,\ u = 0 \text{ elsewhere.}
\end{aligned}
```

ODE: tridiagonal systems solved by SOR with the optimal relaxation factor. Laplace: AF1/ADI with
Thomas sweeps for the state, GMRES preconditioned by block SOR for the adjoint.

## How it works

```mermaid
flowchart TB
    A["<b>IGDM-D</b><br/>IGD or IBFGS direction, step of H.13"]
    B["<b>ARTEA oracle</b><br/>Alg. 7"]
    C["<b>Certified γ</b><br/>exact constants D_R, D_ψ"]
    D["<b>State solver</b><br/>SOR (ODE) · AF1/ADI (Laplace)"]
    E["<b>Adjoint solver</b><br/>SOR (ODE) · GMRES (Laplace)"]
    A -- "iterate 𝐳ₖ" --> B
    C -- "γ₁, γ₂" --> B
    B -- "tolerance τ_R" --> D
    B -- "tolerance τ_ψ" --> E
    D -- "state 𝐮̃ₖ, residual 𝐑ₖ" --> B
    E -- "adjoint 𝛙̃ₖ, residual 𝐫_ψ,ₖ" --> B
    B -- "gradient with H.12 certified" --> A
```

**The problem.** The state equation $`\mathbf{R}(\mathbf{z}, \mathbf{y}) = \mathbf{0}`$ is linear in the
state variable $`\mathbf{y}`$; its solution is the state $`\mathbf{u}(\mathbf{z})`$, and the reduced objective is
$`\widetilde{F}(\mathbf{z}) = F\bigl(\mathbf{z}, \mathbf{u}(\mathbf{z})\bigr)`$. With the adjoint $`\boldsymbol{\psi}(\mathbf{z})`$,

```math
\left(\left.\frac{\partial \mathbf{R}}{\partial \mathbf{y}}\right\vert_{(\mathbf{z},\,\mathbf{u}(\mathbf{z}))}\right)^{\!\top} \boldsymbol{\psi}(\mathbf{z})
= \nabla_{\mathbf{y}} F\bigl(\mathbf{z}, \mathbf{u}(\mathbf{z})\bigr),
\qquad
\nabla\widetilde{F}(\mathbf{z}) = \nabla_{\mathbf{z}} F\bigl(\mathbf{z}, \mathbf{u}(\mathbf{z})\bigr)
- \left(\left.\frac{\partial \mathbf{R}}{\partial \mathbf{z}}\right\vert_{(\mathbf{z},\,\mathbf{u}(\mathbf{z}))}\right)^{\!\top} \boldsymbol{\psi}(\mathbf{z}) .
```

**1. The oracle.** At iterate $`\mathbf{z}_k`$, ARTEA (Alg. 7) computes approximations $`\widetilde{\mathbf{u}}_k`$
and $`\widetilde{\boldsymbol{\psi}}_k`$ with the residuals

```math
\mathbf{R}_k = \mathbf{R}\bigl(\mathbf{z}_k, \widetilde{\mathbf{u}}_k\bigr),
\qquad
\mathbf{r}_{\boldsymbol{\psi},k} = \left(\left.\frac{\partial \mathbf{R}}{\partial \mathbf{y}}\right\vert_{(\mathbf{z}_k,\,\widetilde{\mathbf{u}}_k)}\right)^{\!\top} \widetilde{\boldsymbol{\psi}}_k
- \nabla_{\mathbf{y}} F\bigl(\mathbf{z}_k, \widetilde{\mathbf{u}}_k\bigr),
```

forms the inexact gradient $`\overline{\nabla}\widetilde{F}(\mathbf{z}_k)`$ by the formula of $`\nabla\widetilde{F}`$ with
$`(\widetilde{\mathbf{u}}_k, \widetilde{\boldsymbol{\psi}}_k)`$ in place of $`\bigl(\mathbf{u}(\mathbf{z}_k), \boldsymbol{\psi}(\mathbf{z}_k)\bigr)`$, and
tightens the solver tolerances only until

```math
\left\|\mathbf{R}_k\right\|_2 \le \gamma_{1,k} \left\|\overline{\nabla}\widetilde{F}(\mathbf{z}_k)\right\|_2,
\qquad
\left\|\mathbf{r}_{\boldsymbol{\psi},k}\right\|_2 \le \gamma_{2,k} \left\|\overline{\nabla}\widetilde{F}(\mathbf{z}_k)\right\|_2 .
```

**2. The certificate.** The problems provide constants $`D_R`$ and $`D_\psi`$ with

```math
\left\|\overline{\nabla}\widetilde{F}(\mathbf{z}_k) - \nabla\widetilde{F}(\mathbf{z}_k)\right\|_2 \le D_R \left\|\mathbf{R}_k\right\|_2 + D_\psi \left\|\mathbf{r}_{\boldsymbol{\psi},k}\right\|_2
```

for any residuals: exact for the problems whose design enters only the right-hand side (Laplace,
beam, heat source, plume), rigorous perturbation bounds between anchors for the thesis ODE. When
the design enters the operator (the ODE, conductivity, reaction), the gradient is bilinear in
$`(\widetilde{\mathbf{u}}_k, \widetilde{\boldsymbol{\psi}}_k)`$ and the bound has a second-order term
$`q\,\left\|\mathbf{R}_k\right\|_2 \bigl(s\,\left\|\mathbf{R}_k\right\|_2 + \left\|\mathbf{r}_{\boldsymbol{\psi},k}\right\|_2\bigr)`$, which the
controller absorbs by scaling $`\gamma_{1,k}, \gamma_{2,k}`$ below. The certified controller then sets

```math
\gamma_{1,k} = \frac{\hat\zeta\, w}{D_R}, \qquad \gamma_{2,k} = \frac{\hat\zeta\,(1 - w)}{D_\psi},
\qquad \hat\zeta = \frac{\zeta}{1 + \zeta},
```

which gives H.12, $`\left\|\overline{\nabla}\widetilde{F}(\mathbf{z}_k) - \nabla\widetilde{F}(\mathbf{z}_k)\right\|_2 \le \zeta \left\|\nabla\widetilde{F}(\mathbf{z}_k)\right\|_2`$,
at every certified iteration. The split $`w`$ only minimizes the solver work.

**3. The descent.** IGDM-D (Ch. 6) accepts any direction that satisfies the angle and length
conditions H.8,
$`c_1' \left\|\overline{\nabla}\widetilde{F}(\mathbf{z}_k)\right\|_2^2 \le -\overline{\nabla}\widetilde{F}(\mathbf{z}_k)^{\top} \mathbf{s}_k`$ and
$`\left\|\mathbf{s}_k\right\|_2 \le c_2' \left\|\overline{\nabla}\widetilde{F}(\mathbf{z}_k)\right\|_2`$:
steepest descent for IGD, BFGS for IBFGS, with a safeguard that enforces H.8. The step of H.13 is
$`\mathbf{z}_{k+1} = \mathbf{z}_k + t\,\mathbf{s}_k`$ with $`t = \theta \cdot 2c_1/(c_2^2 L)`$ and
$`c_1, c_2`$ from Thm. 6.4.

## Results

### Validation

The `thesis` preset reproduces the settings of the thesis (Sec. 7.1). The `recommended` preset
keeps every method and sets the free parameters to the values chosen by the studies. Both stop at
$`\left\|\overline{\nabla}\widetilde{F}(\mathbf{z}_k)\right\|_2 \le 10^{-6}`$, and every run
records the exact gradient norm at its final point.

<p align="center">
<img src="docs/figures/speedup.png" alt="Wall time to convergence, thesis vs recommended, 12 cases" width="88%">
</p>

<details>
<summary><b>Timings for the 12 cases</b></summary>

| Problem | M | Method | thesis (s) | recommended (s) | speed-up |
|---|---:|---|---:|---:|---:|
| ODE | 32 | GD | 10.2 | 3.57 | 2.8× |
| ODE | 32 | IGD | 5.37 | 1.21 | 4.4× |
| ODE | 32 | IBFGS | 2.67 | 1.09 | 2.5× |
| ODE | 64 | GD | 92.5 | 20.5 | 4.5× |
| ODE | 64 | IGD | 48.6 | 6.96 | 7.0× |
| ODE | 64 | IBFGS | 115 | 3.94 | **29×** |
| Laplace | 32 | GD | 4.35 | 2.23 | 2.0× |
| Laplace | 32 | IGD | 0.631 | 0.536 | 1.2× |
| Laplace | 32 | IBFGS | 0.210 | 0.088 | 2.4× |
| Laplace | 64 | GD | 55.5 | 27.4 | 2.0× |
| Laplace | 64 | IGD | 5.93 | 6.12 | 0.97× (noise) |
| Laplace | 64 | IBFGS | 1.15 | 0.778 | 1.5× |

<sub>Intel i5-11400H, GCC 16, release build, one core. The thesis IGD settings stop with an exact
gradient norm up to 2.1× above the tolerance; the recommended runs reach it.</sub>

<p align="center">
<img src="docs/figures/convergence_M64.png" alt="Gradient norm vs wall time, M = 64, every problem and method" width="100%">
</p>

</details>

### H.12 at every iteration

Each panel plots the H.12 ratio at every iteration,
$`\left\|\overline{\nabla}\widetilde{F}(\mathbf{z}_k) - \nabla\widetilde{F}(\mathbf{z}_k)\right\|_2 \big/ \bigl(\zeta \left\|\nabla\widetilde{F}(\mathbf{z}_k)\right\|_2\bigr)`$.
The exact gradient $`\nabla\widetilde{F}(\mathbf{z}_k)`$ comes from the problem's direct solver
(LU or the sine transform), whose correctness the Taylor test checks.

- **Calibrated γ** (probes plus error feedback) meets H.12 on average but not at every iteration.
  - Thesis problems: it violates H.12 in up to 4 % of the iterations, by up to 38×.
  - Gallery: up to 29 % of the iterations (beam).
- **Certified γ** never violates H.12, on all eight problems.

<p align="center">
<img src="docs/figures/h12.png" alt="H.12 ratio at every iteration, calibrated vs certified gamma, thesis problems" width="100%">
<img src="docs/figures/h12_gallery.png" alt="H.12 ratio at every iteration, calibrated vs certified gamma, the six gallery problems" width="100%">
</p>

<details>
<summary><b>Inside a run</b>: tolerances, residuals, cost and the optimized state</summary>

<table>
<tr>
<td width="50%"><img src="docs/figures/artea_ode_ibfgs_M32.png" alt="ARTEA tolerances, residuals and gammas, ODE IBFGS"></td>
<td width="50%"><img src="docs/figures/cost_M64.png" alt="Share of the wall time per component, M = 64"><br><br>
<img src="docs/figures/solution_laplace.png" alt="Optimized Laplace state with the measured nodes"></td>
</tr>
<tr>
<td><sub>Requested tolerances, attained residuals and the certified γ along an IBFGS run.</sub></td>
<td><sub>Where the time goes, and the optimized Laplace state with each measured node filled with its measured value.</sub></td>
</tr>
</table>

</details>

### Exact gradients by a direct solver

The thesis compares the inexact methods with exact gradients obtained from the same iterative
solvers at a fixed tight tolerance, the situation of a problem too large to factorize. When the
state matrix *can* be factorized, the exact gradient
$`\nabla\widetilde{F}(\mathbf{z}_k)`$ costs one direct state solve and one direct adjoint solve per
iterate. [E11](experiments/e11_exact_vs_inexact.py) runs the same direction and stopping rule with
three oracles: ARTEA with certified γ, the thesis's fixed-tolerance exact gradient, and the
problem's direct solver (`oracle.type = "direct"`). Because the theory step depends on ζ, each exact
oracle also runs with the inexact run's steps.

<p align="center">
<img src="docs/figures/e11_times.png" alt="Wall time to convergence: inexact, exact by iterative solvers, exact by a direct solver" width="88%">
</p>

- **Against the thesis baseline**, the inexact method wins in all 14 cases, by 2.2× to 121×. One
  run of that baseline (heat source) hits the 600 s limit.
- **Against a direct solver**, the exact gradient is faster in 12 of 14 cases:
  - 3–35× on the gallery;
  - 2.6–3.4× on Laplace;
  - 1.2–2.6× on the thesis ODE with GD.
- **The inexact method stays ahead only on the thesis ODE with BFGS**, by 1.9× (M = 32) and 1.2×
  (M = 64). On this badly conditioned objective a direct solve per iterate costs about as much as
  a warm-started inexact one. With an exact gradient, BFGS also takes 1.6–5.2× more iterations.

These problems have at most 4·10³ unknowns. They are 1-D tridiagonal systems, banded 2-D systems
whose factors are kept when the matrix does not depend on z, and the fast sine transform for
Laplace. At that size a direct iterate takes from microseconds (1-D) to a millisecond (2-D), so the inexact method pays off where
factorizing is out of reach: large 3-D or matrix-free operators. Details are in
[PARAMETERS.md](docs/PARAMETERS.md#e11--exact-gradients-by-a-direct-solver).

### Noisy data and regularization

Real data carry noise. [E12](experiments/e12_noisy_data.py) adds Gaussian noise of relative level
σ to the data, $`\mathbf{d}^\delta = \mathbf{d} + \sigma\max_i|d_i|\,\boldsymbol{\varepsilon}`$, with
$`\delta = \|\mathbf{d}^\delta - \mathbf{d}\|_2`$, and compares four ways to solve (IBFGS, certified γ):

- **no regularization**: minimize the misfit down to the gradient tolerance;
- **early stopping**: stop at the first iterate with
  $`\|\mathbf{P}\mathbf{u}(\mathbf{z}_k) - \mathbf{d}^\delta\|_2 \le \tau\delta`$, τ = 1.1 (the discrepancy principle);
- **Tikhonov**: minimize
  $`\widetilde{F}_\alpha(\mathbf{z}) = \widetilde{F}(\mathbf{z}) + \alpha\|\mathbf{L}(\mathbf{z} - \mathbf{z}_p)\|_2^2`$
  with $`\mathbf{L} = \mathbf{I}`$ or first differences $`\mathbf{L} = \mathbf{D}`$, and α chosen by
  Morozov: the largest of α₀, α₀/2, α₀/4, … whose minimizer satisfies the same inequality.

The penalty does not depend on the state, so the error constants are unchanged and certified γ
still guarantees H.12.

<p align="center">
<img src="docs/figures/noisy_data.png" alt="Error vs noise level for four strategies; data residual and error along the Tikhonov alpha path" width="100%">
</p>

On an ill-posed problem, the conductivity of a bar with log k on 9 hat nodes, the unregularized
error grows like σ times a large amplification factor: 54 % at σ = 1 % and 348 % at σ = 5 %
(median of 10 noise samples). Regularization holds it at 21–26 % and 39–44 %. Early stopping is
nearly as accurate and takes 27–828 iterations, against about 8·10⁴ for the unregularized fit.
Below σ ≈ 0.25 % the noise is too small to matter, and the regularized solutions are worse,
because the penalty pulls z toward the prior. Morozov's α (0.0078 at σ = 1 %) lands within a factor
of 2–4 of the α with the smallest error. The six gallery problems as designed are small and
identifiable, and at σ = 1 % regularization pays off clearly only on the 5-node conductivity
(error 42 % → 11–17 %). On beam it changes the error by under 5 %. On plume and reaction,
$`\mathbf{L} = \mathbf{I}`$ lowers it by up to 22 % and $`\mathbf{L} = \mathbf{D}`$ raises it 1.5–2.7×. On the
heat source and the ODE with 3 experiments it makes the error 2–8× larger. Details are in
[PARAMETERS.md](docs/PARAMETERS.md#e12--noisy-data-and-regularization).

<details>
<summary><b>Parameter studies</b>: how the <code>recommended</code> values were chosen</summary>

<p align="center">
<img src="docs/figures/study_e09d_igd.png" alt="Wall time vs zeta safety for IGD" width="100%">
<img src="docs/figures/study_e09d_ibfgs.png" alt="Wall time vs zeta safety and c1' for IBFGS" width="100%">
</p>

Seventeen studies (initial guesses, GMRES restart and preconditioner, ζ, c₁′, curvature policy,
H₀ scaling, step fraction θ, tolerance ceiling, cost split, certified γ, kernels and builds) are
scripted in [`experiments/`](experiments) and documented, with their tables, in
[`docs/PARAMETERS.md`](docs/PARAMETERS.md).

</details>

## Documentation

| Where | What |
|---|---|
| [API reference](https://humbertogimenesmacedo.github.io/sim-opt/) | the C++ library: every class and header, generated by Doxygen |
| [Tutorial](https://humbertogimenesmacedo.github.io/sim-opt/tutorial.html) | your own problem, step by step |
| [Gallery](https://humbertogimenesmacedo.github.io/sim-opt/gallery.html) | the six gallery problems: equations, design choices, conditioning |
| [`docs/PARAMETERS.md`](docs/PARAMETERS.md) | every parameter, its default and the study behind it |
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | design notes, written with the thesis ([Portuguese original](docs/ARCHITECTURE.pt.md)) |
| [`python/README.md`](python/README.md) | the `simopt-analysis` package: readers, figures, animations, sweeps |
| [`python/simopt`](python/simopt/__init__.py) | the Python module: API and the protocol of a problem written in Python |
| [`CHANGELOG.md`](CHANGELOG.md) | what changed between versions |
| [`CONTRIBUTING.md`](CONTRIBUTING.md) | building, testing and proposing changes |

The code is organized in strict layers, each depending only on the ones below. Algorithms publish
events and never do I/O.

| Layer | Contents |
|---|---|
| `core` | vectors, solver control and reports, TSC clock |
| `linalg` | prefactored Toeplitz Thomas (single, batched, accumulate), SOR in correction form, matrix-free restarted GMRES with CGS2 |
| `problems` | `SecondOrderOde`, `Laplace2D`: state, adjoint, reduced gradient, error constants |
| `oracle` | `ArteaOracle` with fixed, scheduled, calibrated and certified γ; `FixedToleranceOracle` (GD of the thesis); `DirectOracle` (exact gradient by the problem's direct solver) |
| `optim` | `Igdmd` with constant, diminishing or H.13 steps; steepest descent, BFGS, the H.8 safeguard |
| `app` | JSON presets with validation, the `simopt` command line, versioned run directories |
| `python/simopt` | the Python module (nanobind): the library, the problems and the configuration layer |
| `python/simopt_analysis` | readers, LaTeX figures, animations, sweeps |

The code written during the thesis is kept for reference in [`legacy/`](legacy).

## Contributing and support

Questions, bug reports and suggestions are welcome as
[issues](https://github.com/HumbertoGimenesMacedo/sim-opt/issues/new/choose); see
[`CONTRIBUTING.md`](CONTRIBUTING.md) before opening a pull request. Please report security
problems privately, as described in [`SECURITY.md`](SECURITY.md).

## Citing SimOpt

If SimOpt is useful in your work, please cite the article that defines the methods. GitHub's
**Cite this repository** button (from [`CITATION.cff`](CITATION.cff)) gives the same reference.

```bibtex
@article{MacedoBueno2026,
  author  = {Macedo, Humberto Gimenes and Bueno, Lu{\'\i}s Felipe},
  title   = {An inexact first-order descent method with general directions: theory and
             applications to {DE}-constrained optimization},
  journal = {Computational and Applied Mathematics},
  volume  = {45},
  number  = {10},
  pages   = {413},
  year    = {2026},
  doi     = {10.1007/s40314-026-03794-2}
}
```

<details>
<summary><b>The doctoral thesis</b> (BibTeX)</summary>

```bibtex
@phdthesis{Macedo2026SimOpt,
  author = {Macedo, Humberto Gimenes},
  title  = {M{\'e}todos inexatos de primeira ordem com dire{\c{c}}{\~o}es gerais em otimiza{\c{c}}{\~a}o
            restrita por equa{\c{c}}{\~o}es diferenciais: an{\'a}lise de converg{\^e}ncia e de
            propaga{\c{c}}{\~a}o de erro},
  school = {Instituto Tecnol{\'o}gico de Aeron{\'a}utica and Universidade Federal de S{\~a}o Paulo},
  address = {S{\~a}o Jos{\'e} dos Campos, Brazil},
  year   = {2026},
  type   = {Tese de Doutorado (TD008/2026)}
}
```

</details>

## License

MIT, see [`LICENSE`](LICENSE). © 2025–2026 Humberto Gimenes Macedo.
