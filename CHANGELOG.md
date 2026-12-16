# Changelog

All notable changes to SimOpt. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/)
and the project uses [semantic versioning](https://semver.org/).

## [Unreleased]

## [3.1.0] — 2026-12-16

### Added

- **A 3-D problem in the gallery, `leaks`**: the rates and positions of two gas leaks in a swirling wind,
  2N³ unknowns, matrix-free GMRES, no factorization. Its certified γ rests on a comparison principle:
  two iterative solves give a rigorous bound of ‖A⁻¹‖₂ for an M-matrix. Study E13
  (`experiments/e13_leaks_3d.py`) compares it with a sparse direct solver.
- **3-D states in `simopt-analysis`**: a volume renderer (`simopt_analysis.volume`, optional dependency
  numba) for animations, projections for the state figure, and `animate(..., stills=...)`.
- **Python module**: `recommended_options(name, method)`; your own direction
  (`opt.direction.custom`), tolerance rule (`opt.oracle.gamma.custom`) and Lipschitz estimate
  (`opt.step.lipschitz_at`); `minimize(..., history=True)`; `Options("igd", grad_tol=...)`; options that
  print, copy and pickle, results that pickle; type stubs; a [guide](https://humbertogimenesmacedo.github.io/sim-opt/python.html) and
  `examples/python/quickstart.py`.
- `StoppingRule::interrupt`: a function called every 0.1 s that can abandon a run by throwing.

### Changed

- `simopt.minimize` and `simopt.discrepancy_principle` without options run a **built-in** problem with its
  recommended options (before: the generic ones; on Laplace, 467 iterations instead of 14,537). Problems
  of your own are not affected. Pass `simopt.Options()` for the previous behaviour.
- Results print with significant digits (`grad_norm=9.996e-07`, not `0.000001`), warnings of a run are
  also Python warnings, and errors in a problem's methods say which one and what it must return.
- A shorter README with Python first; the results moved to [`docs/RESULTS.md`](docs/RESULTS.md), and the
  animations weigh 11 MB in total, with the new one (before: 27 MB).
- `experiments/gallery.py` is now `experiments/make_figures.py`; `docs/DIAGNOSTICO.md` moved to
  `docs/history/`.

### Fixed

- Ctrl-C now stops `simopt.run` and `simopt.discrepancy_principle`, and `minimize` at the next iteration
  (before, only every 1024 iterations of `minimize`).
- Calibrated γ asked solvers that do not report their initial residual (every plain Python problem) for a
  tolerance of NaN during its probes. Runs of problems that report it are unchanged.

## [3.0.0] — 2026-12-07

### Changed

- C++23 (GCC ≥ 14, Clang ≥ 18, MSVC ≥ 19.37): `std::print` and `std::format` for messages and
  descriptions, ranges in the configuration layer. The optimization path is bit-for-bit
  unchanged (checked by `experiments/regression.py` on the 24 validation runs).
- `--out` accepts any directory name (it is passed to the configuration as a JSON string).
- The exact final gradient of a run record comes from the problem's direct solver when it has one
  (before: the iterative solvers at tolerance 1e-11); the norms agree to about 1e-6 relative.
  `experiments/regression.py` checks the optimization path bit for bit and reports the exact final
  gradient norm when it changes.

- `simopt::makeProblem` returns `std::shared_ptr<problems::Problem>` (before: a pointer to const),
  so `setData` reaches the problem; it converts to `std::shared_ptr<const problems::Problem>`
  wherever one is expected, so existing code compiles unchanged.

- The thesis problems (`SecondOrderOde`, `Laplace2D`) are written against the public contract
  (no base class); the JSON layer only translates a configuration into `simopt::Options`.
- The library installs as a CMake package; SimOpt's warning and architecture flags are no longer
  passed on to projects that link it.

### Added

- **Library API for your own problems**: the `simopt::ReducedProblem` concept (state, adjoint,
  objective, gradient and your own solvers; optional members detected at compile time),
  `simopt::minimize` / `simopt::Minimizer` with `simopt::Options` for every choice of the thesis
  (oracle, γ controller, direction, step, stopping rule), user-defined directions and γ
  controllers, iteration callbacks that can stop the run, and the tools `checkGradient`,
  `referenceGradient`, `estimateCurvature` and `admissibleStep`.
- Constant and diminishing steps are tested; a constant step can be checked against the H.13
  bound (`StepOptions::checkAdmissible`, `step.check_admissible`).
- `find_package(SimOpt 3)` / `FetchContent` with the target `SimOpt::core`; `examples/` with a
  problem written from scratch; a tutorial on the API site; CI builds the examples against the
  installed package.
- `experiments/regression.py`: bit-for-bit regression of the optimization path.
- **Gallery of inverse problems** (`examples/gallery`, header-only): damage in a beam, a heat
  source in a plate, pollution sources in a plume (advection–diffusion, GMRES), the conductivity
  of a bar (PCG), the reaction rate of a medium, and the ODE of the thesis made identifiable (leading
  coefficient fixed, a Legendre source, three experiments: condition number 4e2 instead of 3.5e11). All have state equations linear in the state,
  certified γ, tests (adjoint vs finite differences, recovery of the true
  parameters to 1e-6), videos and a documentation page. Each design sits where the state
  depends on it linearly when the physics allows (a quadratic objective with a unique minimizer)
  and is kept small and identifiable (a well-conditioned objective). The command line knows them as problem types (`simopt problems`,
  `configs/gallery/*.json`), through a registry open to other types (`app::registerProblem`).
- A new front page: a title banner and a step-by-step guide to a problem of your own, both in light
  and dark versions (`experiments/readme_media.py`), one featured animation and the gallery as
  cards, also on the documentation site.
- Animations take the problem's title from the run record and show z_k against the true
  parameters when the problem reports them.
- **Certified γ for the operator-design problems** (`conductivity`, `reaction`,
  `ode_experiments`): exact error constants at every z (exact state and adjoint by tridiagonal
  LU, the linear part of the error bound exact, the second-order term bounded through
  `Σ_j ∂A/∂z_j ≼ A` or through `‖A⁻¹‖`, `‖D₁A⁻¹‖` with perturbation bounds between anchors for the
  ODE). Tests check the bound for any residuals and H.12 at every iteration.
- **Exact reference gradients by direct solvers**: the optional member
  `bool solveExact(const Vec&, State&) const` (Thomas, pivoted tridiagonal LU, banded LU, the sine
  transform), implemented by the two thesis problems and the six gallery problems. Reference
  gradients (`referenceGradient`, the H.12 measurements of a run, `checkGradient`, the final
  "exact gradient" of every run record) use it when the problem has it; iterative solves at a tight
  tolerance remain the fallback.
- **Taylor test** of the adjoint gradient (`simopt::taylorTest`, and in `simopt check-gradient`):
  the remainder `|F(z+εv) − F(z) − ε∇F(z)ᵀv|` must decrease as ε², and the observed order is
  reported per halving of ε. A wrong gradient gives order 1.
- **`direct` oracle** (`oracle.type = "direct"`, `OracleOptions::Kind::Direct`): the exact
  gradient by the problem's direct solver at every iterate, for the comparison of the inexact
  methods with exact gradients computed the cheap way (`experiments/e11_exact_vs_inexact.py`,
  documented in `docs/PARAMETERS.md` and the README).

- **Noisy data and regularization**: `simopt::addNoise` (Gaussian noise of relative level σ on
  any problem's data, the same samples for a seed on every platform), the Tikhonov wrapper
  `simopt::problems::Tikhonov` (`α‖L(z − z_p)‖²` with L = I or first differences, on any problem; the
  error constants carry over, so certified γ still holds), early stopping by the discrepancy
  principle (`StoppingRule::discrepancy`, `StopReason::Discrepancy`) and Morozov's choice of α
  (`simopt::discrepancyPrinciple`). Optional problem members `setData` and `predictions`; all
  eight problems implement them. Command line: `data.noise`, `data.seed`, `data.tau`,
  `regularization.*` (`alpha` a number or `"discrepancy"`), `stop.discrepancy`; run records keep
  the noise, the data residual and the α path. Study E12 (`experiments/e12_noisy_data.py`).

- **Python module** `simopt` (nanobind, `pip install .`; not on PyPI): `minimize` with every
  option of `simopt::Options` and an iteration callback, the thesis and gallery problems by name
  (`simopt.problem("beam", ...)`), the checks (`check_gradient`, `taylor_test`,
  `reference_gradient`, `estimate_curvature`, `admissible_step`), `add_noise`, `tikhonov`,
  `discrepancy_principle`, and the configuration layer (`simopt.run`, `simopt.resolve`). A problem
  can be written in Python (duck typing; the same optional members as in C++, certified γ
  included). NumPy arrays in and out; the run releases the GIL and checks for Ctrl-C. CMake option
  `SIMOPT_BUILD_PYTHON`; tests in `tests/python`, example `examples/python/heat_source_rod.py`, CI
  on Linux (pip) and Windows (MinGW-w64). Same optimization path and speed as the command line.

- `docs/ARCHITECTURE.md` in English; the Portuguese original is `docs/ARCHITECTURE.pt.md`. Both
  end with the changes of version 3.

- Code style and checks: `.clang-format` (clang-format 19.1.7, pinned) and `.clang-tidy`; CI jobs
  for formatting, static analysis (clang-tidy 18 on `src/` and `apps/`) and test coverage (gcov +
  gcovr: summary in the job, HTML report as an artifact). The sources were reformatted once, in a
  commit of their own that changes no code.

### Fixed

- A solver that reports no work is charged its iterations in the certified controller's
  cost split (before, the split was undefined for such solvers).

## [2.0.0] — 2026-12-05

A complete rewrite, consistent with the thesis and the article. The methods are unchanged.

### Added

- Layered C++17 library (`core`, `linalg`, `problems`, `oracle`, `optim`, `app`) and the `simopt`
  command line (`run`, `resolve`, `check-gradient`, `defaults`).
- Certified tolerance controller: γ from the exact constants of the gradient-error bound, so
  H.12 holds at every iteration.
- `thesis` and `recommended` presets; JSON configurations with validation and suggestions for
  unknown keys; versioned run directories with the resolved configuration, build and exact
  final gradient.
- Seventeen parameter studies (`experiments/`, documented in `docs/PARAMETERS.md`) and the
  validation of `recommended` against `thesis` (up to 29× faster).
- `simopt-analysis` Python package: readers, LaTeX-typeset figures, animations, sweeps.
- CMake presets `release`, `native`, `x86-64-v3`, `debug` (sanitizers); Catch2 unit, contract
  and theory tests; continuous integration on Linux and Windows.
- Citation metadata (`CITATION.cff`), contributing guide, code of conduct and security policy.

### Changed

- Deterministic, work-based split of the tolerance between the state and adjoint solvers, so
  runs are reproducible bit for bit.

## [1.x] — thesis code

The code used to produce the results of the thesis, kept for reference in [`legacy/`](legacy).

[Unreleased]: https://github.com/HumbertoGimenesMacedo/sim-opt/compare/v3.1.0...HEAD
[3.1.0]: https://github.com/HumbertoGimenesMacedo/sim-opt/releases/tag/v3.1.0
[3.0.0]: https://github.com/HumbertoGimenesMacedo/sim-opt/releases/tag/v3.0.0
[2.0.0]: https://github.com/HumbertoGimenesMacedo/sim-opt/releases/tag/v2.0.0
