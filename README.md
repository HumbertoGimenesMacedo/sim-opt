<div align="center">

# SimOpt

**Inexact first-order methods with general directions for PDE/ODE-constrained optimization**

Reference implementation of the ARTEA gradient oracle and the IGDM-D descent framework

[![CI](https://github.com/HumbertoGimenesMacedo/sim-opt/actions/workflows/ci.yml/badge.svg)](https://github.com/HumbertoGimenesMacedo/sim-opt/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/HumbertoGimenesMacedo/sim-opt?color=E69F00)](https://github.com/HumbertoGimenesMacedo/sim-opt/releases/latest)
[![API docs](https://img.shields.io/badge/docs-API%20reference-56B4E9.svg)](https://humbertogimenesmacedo.github.io/sim-opt/)
[![Article](https://img.shields.io/badge/DOI-10.1007%2Fs40314--026--03794--2-CC79A7.svg)](https://doi.org/10.1007/s40314-026-03794-2)
[![C++23](https://img.shields.io/badge/C%2B%2B-23-009E73.svg)](CMakeLists.txt)
[![License: MIT](https://img.shields.io/badge/license-MIT-0072B2.svg)](LICENSE)

[Quick start](#quick-start) ·
[Your own problem](#your-own-problem) ·
[The problems](#the-problems) ·
[How it works](#how-it-works) ·
[Results](#results) ·
[Documentation](#documentation) ·
[Citing](#citing-simopt)

<table>
<tr>
<td align="center" width="50%">
<img src="docs/media/ode_ibfgs.gif" alt="IBFGS fitting the solution of a boundary-value problem to 12 measurements" width="100%"><br>
<sub><b>ODE</b>: identifying the 8 coefficients and boundary values of a 1-D boundary-value problem from 12 measurements (<a href="docs/media/ode_ibfgs.mp4">MP4, 1080p</a>)</sub>
</td>
<td align="center" width="50%">
<img src="docs/media/laplace_ibfgs.gif" alt="IBFGS steering the solution of the Laplace equation through the measured nodes" width="100%"><br>
<sub><b>Laplace</b>: recovering a boundary control of the 2-D Laplace equation from interior measurements (<a href="docs/media/laplace_ibfgs.mp4">MP4, 1080p</a>)</sub>
</td>
</tr>
</table>

</div>

SimOpt solves parameter-estimation problems constrained by differential equations with
**gradients that are never exact**. Every state and adjoint equation is solved only as accurately
as the current iterate needs, and the descent method is designed to tolerate exactly that error.

> [!NOTE]
> SimOpt implements the methods of the doctoral thesis *Métodos inexatos de primeira ordem com
> direções gerais em otimização restrita por equações diferenciais* (TD008/2026, ITA/UNIFESP).
> Its central results are published, open access, as H. G. Macedo and L. F. Bueno,
> [*An inexact first-order descent method with general directions: theory and applications to
> DE-constrained optimization*](https://doi.org/10.1007/s40314-026-03794-2),
> Comp. Appl. Math. **45**, 413 (2026).

## Highlights

- **Certified inexact gradients.** The relative-error condition H.12 holds at every iteration,
  not on average, because the tolerance controller uses the exact constants of the error bound.
- **Up to 29× faster than the thesis settings**, with the same methods, solvers and stopping test
  ([validation](#validation)).
- **Methods exactly as in the thesis.** Every free parameter of the `recommended` preset is chosen
  by a documented study ([`docs/PARAMETERS.md`](docs/PARAMETERS.md)).
- **Engineered for speed.** No allocation in the iteration loop, the reduced gradient in O(M)
  without Jacobians, cache-blocked kernels: about 0.7 µs per ODE iteration.
- **Reproducible bit for bit.** Deterministic work model, and every run records its resolved
  configuration, build and exact final gradient.
- **Publication-ready output.** LaTeX-typeset, colour-blind-safe figures (PDF and 600 dpi PNG),
  animations, resumable parameter sweeps.

## Quick start

> [!TIP]
> Ready-to-run executables for Linux and Windows (no installation, no dependencies) are attached
> to every [release](https://github.com/HumbertoGimenesMacedo/sim-opt/releases/latest). Unpack
> and run `bin/simopt run configs/recommended/ode_ibfgs.json --out runs/ode`. The `x86-64-v3`
> builds (`…-v3`) are faster on Intel Haswell, AMD Zen and newer processors (AVX2 and FMA).

To build from source you need a C++23 compiler (GCC ≥ 14 or Clang ≥ 18 on Linux, MinGW-w64
GCC ≥ 14 on Windows), CMake ≥ 3.21 and Ninja. nlohmann_json and Catch2 v3 are used if installed and fetched
otherwise.

```bash
cmake --preset release
cmake --build --preset release
ctest --preset release            # unit, contract and theory tests

build/release/simopt run configs/recommended/ode_ibfgs.json --out runs/ode
```

> [!NOTE]
> On a recent x86-64 machine, `cmake --preset x86-64-v3` (AVX2 and FMA) or `--preset native`
> runs 1.2–1.5× faster than the portable `release` build
> ([measurements](docs/PARAMETERS.md#e10--implementation-choices-that-leave-the-method-unchanged)).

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
simopt check-gradient cfg.json                          # adjoint vs finite differences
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
```

See [`python/README.md`](python/README.md).

</details>

## Your own problem

SimOpt is also a C++ library. Write your state and adjoint equations with your own solvers as a
plain type, and the oracle, the tolerance control and the descent method of the thesis are yours:

```cpp
#include <simopt/minimize.hpp>

struct MyProblem {                       // any type with these members is a simopt::ReducedProblem
    struct State { simopt::Vec u, psi; };  // what a solve changes (and its warm start)
    std::size_t designDim() const;
    State makeState() const;
    simopt::SolveReport solveState(const simopt::Vec& z, const simopt::SolveControl& ctl, State& s) const;    // ||R|| < ctl.tol
    simopt::SolveReport solveAdjoint(const simopt::Vec& z, const simopt::SolveControl& ctl, State& s) const;
    double objective(const simopt::Vec& z, const State& s) const;
    void gradient(const simopt::Vec& z, const State& s, simopt::Vec& g) const;
};

auto r = simopt::minimize(MyProblem{/*...*/}, z0);                    // IBFGS + ARTEA
auto s = simopt::minimize(problem, z0, simopt::Options::igd(), [](const simopt::IterationEvent& e) {
    return e.gradNorm > 1e-6;                                           // a callback can stop the run
});
```

Every choice of the thesis is an option: exact or ARTEA gradients; certified, calibrated, fixed,
scheduled or your own tolerance controller; steepest descent, BFGS or your own direction (always
under the H.8 safeguard); theory, constant or diminishing steps. `simopt::checkGradient` tests the
adjoint against finite differences. Link with `find_package(SimOpt 3)` and `SimOpt::core`, or
fetch it with `FetchContent`.

The [tutorial](https://humbertogimenesmacedo.github.io/sim-opt/tutorial.html) builds a complete
example step by step ([`examples/`](examples)); the two thesis problems below are written against
the same contract.

## The problems

### ODE: parameter identification (thesis, Sec. 2.2)

```math
\begin{aligned}
&\min_{\mathbf{z} \in \mathbb{R}^8}\; F(\mathbf{z}) = \sum_{i \in I} \bigl(u(x_i; \mathbf{z}) - u^*_i\bigr)^2 + \lambda\,(z_0 - 1)^2,\qquad \mathbf{z} = (z_0, \dots, z_7),\\
&\text{s.t. } z_0 u'' + z_1 u' + z_2 u = z_3 + z_4 x + z_5 x^2 \text{ in } (0,1),\qquad u(0) = z_6,\quad u(1) = z_7 .
\end{aligned}
```

State and adjoint: tridiagonal systems solved by SOR with the optimal relaxation factor.

### Laplace: boundary control (thesis, Sec. 2.3)

```math
\begin{aligned}
&\min_{\mathbf{z} \in \mathbb{R}^3}\; F(\mathbf{z}) = \sum_{i \in I} \bigl(u(x_i, y_i; \mathbf{z}) - u^*_i\bigr)^2,\qquad \mathbf{z} = (z_0, z_1, z_2),\\
&\text{s.t. } \Delta u = 0 \text{ in } \Omega = (0,1)^2,\qquad u(1, y) = z_0 + z_1 y + z_2 y^2,\quad u = 0 \text{ elsewhere on } \partial\Omega .
\end{aligned}
```

State: AF1/ADI with Thomas sweeps. Adjoint: GMRES preconditioned by block SOR.

## Gallery

Six more inverse problems written against the same contract
([`examples/gallery`](examples/gallery), [details](https://humbertogimenesmacedo.github.io/sim-opt/gallery.html)),
each with its own solver and adjoint, data generated from known parameters, and tests that the
run ends within 1e-6 of them. All state equations are linear in the state. Each design is placed
where the state depends on it linearly when the physics allows (the flexibility of the beam rather
than its stiffness: a quadratic objective with a unique minimizer), positive coefficients of an
operator are parametrized by their logarithm, and each design is kept small and well seen by the
sensors (a well-conditioned objective).

<table>
<tr>
<td width="50%"><img src="docs/media/gallery/beam.gif" alt="IBFGS recovering the flexibility of a damaged beam" width="100%"><br>
<sub><b>Beam</b>: flexibility of 6 segments of a damaged Euler–Bernoulli beam from 15 deflections. SOR, certified γ (<a href="docs/media/gallery/beam.mp4">MP4</a>)</sub></td>
<td width="50%"><img src="docs/media/gallery/heat_source.gif" alt="IBFGS locating a heat source in a plate" width="100%"><br>
<sub><b>Heat source</b>: power, position and width of a source from 81 temperatures. SOR, certified γ (<a href="docs/media/gallery/heat_source.mp4">MP4</a>)</sub></td>
</tr>
<tr>
<td><img src="docs/media/gallery/plume.gif" alt="IBFGS finding the pollution sources of a plume" width="100%"><br>
<sub><b>Plume</b>: emission rates of 6 candidate sources in a wind field (advection–diffusion). GMRES, certified γ (<a href="docs/media/gallery/plume.mp4">MP4</a>)</sub></td>
<td><img src="docs/media/gallery/conductivity.gif" alt="IBFGS recovering the conductivity of a bar" width="100%"><br>
<sub><b>Conductivity</b>: k(x) of a bar from 20 temperatures, with a heat flux at one end. PCG, calibrated γ (<a href="docs/media/gallery/conductivity.mp4">MP4</a>)</sub></td>
</tr>
<tr>
<td><img src="docs/media/gallery/reaction.gif" alt="IBFGS recovering the reaction rate of a medium" width="100%"><br>
<sub><b>Reaction</b>: reaction rate c(x) of a reaction–diffusion medium from 20 concentrations. SOR, calibrated γ (<a href="docs/media/gallery/reaction.mp4">MP4</a>)</sub></td>
<td><img src="docs/media/gallery/ode_experiments.gif" alt="IBFGS recovering the operator and the source of the thesis ODE" width="100%"><br>
<sub><b>The thesis ODE, identifiable</b>: operator and source of u'' + a u' + b u = f from three experiments. From one solution, as in the thesis, it is not identifiable (cond 3.5e11); here cond 4e2 and z ends within 1e-6 of z_ref. SOR, calibrated γ (<a href="docs/media/gallery/ode_experiments.mp4">MP4</a>)</sub></td>
</tr>
</table>

```sh
simopt problems
simopt run configs/gallery/plume.json
python experiments/problem_gallery.py   # all six, with videos
```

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
    D -- "state u, residual R" --> B
    E -- "adjoint ψ, residual r_ψ" --> B
    B -- "gradient with H.12 certified" --> A
```

**1. The oracle.** At iterate $`\mathbf{z}_k`$, ARTEA (Alg. 7) solves the state equation to a
residual $`R_k`$ and the adjoint equation to a residual $`r_{\psi,k}`$, tightening the tolerances
only until

```math
\left\|R_k\right\|_2 \le \gamma_{1,k} \left\|\overline{\nabla}\widetilde{F}(\mathbf{z}_k)\right\|_2,
\qquad
\left\|r_{\psi,k}\right\|_2 \le \gamma_{2,k} \left\|\overline{\nabla}\widetilde{F}(\mathbf{z}_k)\right\|_2 .
```

**2. The certificate.** The problems provide constants $`D_R`$ and $`D_\psi`$ with

```math
\left\|\overline{\nabla}\widetilde{F}(\mathbf{z}_k) - \nabla F(\mathbf{z}_k)\right\|_2 \le D_R \left\|R_k\right\|_2 + D_\psi \left\|r_{\psi,k}\right\|_2
```

for any residuals (exact for Laplace, rigorous perturbation bounds between anchors for the ODE).
The certified controller then sets

```math
\gamma_{1,k} = \frac{\hat\zeta\, w}{D_R}, \qquad \gamma_{2,k} = \frac{\hat\zeta\,(1 - w)}{D_\psi},
\qquad \hat\zeta = \frac{\zeta}{1 + \zeta},
```

which gives H.12, $`\left\|\overline{\nabla}\widetilde{F}(\mathbf{z}_k) - \nabla F(\mathbf{z}_k)\right\|_2 \le \zeta \left\|\nabla F(\mathbf{z}_k)\right\|_2`$,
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

The calibrated controller (probes plus error feedback) meets H.12 on average but violates it in
up to 4 % of the iterations, by up to 38×. The certified controller never does, at a comparable
cost.

<p align="center">
<img src="docs/figures/h12.png" alt="Relative gradient error divided by zeta, calibrated vs certified gamma" width="100%">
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
| [`docs/PARAMETERS.md`](docs/PARAMETERS.md) | every parameter, its default and the study behind it |
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | design notes, written with the thesis (in Portuguese) |
| [`python/README.md`](python/README.md) | the `simopt-analysis` package: readers, figures, animations, sweeps |
| [`CHANGELOG.md`](CHANGELOG.md) | what changed between versions |
| [`CONTRIBUTING.md`](CONTRIBUTING.md) | building, testing and proposing changes |

The code is organized in strict layers, each depending only on the ones below. Algorithms publish
events and never do I/O.

| Layer | Contents |
|---|---|
| `core` | vectors, solver control and reports, TSC clock |
| `linalg` | prefactored Toeplitz Thomas (single, batched, accumulate), SOR in correction form, matrix-free restarted GMRES with CGS2 |
| `problems` | `SecondOrderOde`, `Laplace2D`: state, adjoint, reduced gradient, error constants |
| `oracle` | `ArteaOracle` with fixed, scheduled, calibrated and certified γ; `FixedToleranceOracle` for GD |
| `optim` | `Igdmd` with constant, diminishing or H.13 steps; steepest descent, BFGS, the H.8 safeguard |
| `app` | JSON presets with validation, the `simopt` command line, versioned run directories |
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
