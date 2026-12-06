# Changelog

All notable changes to SimOpt. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/)
and the project uses [semantic versioning](https://semver.org/).

## [Unreleased]

### Changed

- C++23 (GCC ≥ 14, Clang ≥ 18, MSVC ≥ 19.37): `std::print` and `std::format` for messages and
  descriptions, ranges in the configuration layer. The optimization path is bit-for-bit
  unchanged (checked by `experiments/regression.py` on the 24 validation runs).
- `--out` accepts any directory name (it is passed to the configuration as a JSON string).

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
  certified or calibrated γ, tests (adjoint vs finite differences, recovery of the true
  parameters to 1e-6), videos and a documentation page. Each design sits where the state
  depends on it linearly when the physics allows (a quadratic objective with a unique minimizer)
  and is kept small and identifiable (a well-conditioned objective). The command line knows them as problem types (`simopt problems`,
  `configs/gallery/*.json`), through a registry open to other types (`app::registerProblem`).
- A new front page: a title banner and a step-by-step guide to a problem of your own, both in light
  and dark versions (`experiments/readme_media.py`), one featured animation and the gallery as
  cards, also on the documentation site.
- Animations take the problem's title from the run record and show z_k against the true
  parameters when the problem reports them.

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

[2.0.0]: https://github.com/HumbertoGimenesMacedo/sim-opt/releases/tag/v2.0.0
