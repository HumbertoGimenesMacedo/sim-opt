# SimOpt: architecture

> **Status.** Design document, written and approved before the implementation (the original, in
> Portuguese, is [ARCHITECTURE.pt.md](ARCHITECTURE.pt.md); this is its translation). Sections 0–14
> record the plan and the reasons for each choice. Where the code took another path (output
> format, Python package, directory tree, build), the section
> [Updates after the implementation](#updates-after-the-implementation), at the end, prevails.
> Usage is in the [README](../README.md), and the parameters, with the studies that fixed them, in
> [PARAMETERS.md](PARAMETERS.md).

Goal: each concept of the thesis becomes **one type** with **one owner** in the code; the layers
talk only through **small contracts** (request and response objects) and depend only on the layer
below.

## 0. Scope

| Part | Rule |
|---|---|
| **Numerical methods** (state and adjoint solvers) | **Exactly those of the thesis.** ODE: SOR with the ω of eq. (2.48), for the state and the adjoint. Laplace: AF1 (Alg. 2) with Thomas (Alg. 3) and periodic α (eq. 2.106) for the state; restarted preconditioned GMRES for the adjoint. Optimized as far as possible **without changing the method**. |
| **Oracle** | ARTEA (Alg. 7, Obs. 4.1–4.3) and the fixed-tolerance baseline (GD, τ = 1e-9). |
| **Optimization** | IGDM-D with the directions of Section 7.1: IGD (−ĝ) and IBFGS (BFGS update, ‖s‖ = ‖ĝ‖, falls back to −ĝ if the safeguard fails). Constant (H.13) and diminishing (6.2.2) steps. |
| **Extensions that do not change the theory** | Allowed: choices *within* the freedom the thesis already gives. Examples: how to choose γ1, γ2 (eq. 4.2, Obs. 4.1), which general direction to use as long as it satisfies H.8, and how to update BFGS. Convergence is still guaranteed by the same results (Theorems 6.4, 6.9 and following). |
| **Structure, input, output, post-processing, build, tests** | Free to be new. |

Whatever changes the **method** (another solver, another oracle, another class of step) is in
section 13 as future work.

**Two presets in every configuration:**
- `thesis`: reproduces Ch. 7 exactly (fixed γ, plain BFGS with H0 = I, initial guess as in the
  original code).
- `recommended`: the best choices within the theory (section 14). It is the default for library
  users.

---

## 1. Overview

```
                ┌──────────────────────────────────────────────────────────┐
  INPUT         │ app/   Config (JSON) → Registry/Factory → Builder        │
                │        ExperimentRunner (sweeps, repetitions), CLI        │
                └───────────────┬──────────────────────────────────────────┘
                                │ builds the object graph
                ┌───────────────▼──────────────────────────────────────────┐
  OPTIMIZATION  │ optim/ Igdmd ─ DirectionRule (+H8Safeguard) ─ StepRule    │
                │        StoppingRule (Composite)                          │
                └───────────────┬──────────────────────────────────────────┘
                                │ OracleRequest{z,k,ĝ_prev,ζ} → OracleResult
                ┌───────────────▼──────────────────────────────────────────┐
  ORACLE        │ oracle/ GradientOracle: Artea | FixedTolerance            │
                │         ToleranceController, Safeguards                  │
                └───────────────┬──────────────────────────────────────────┘
                                │ solveState/solveAdjoint(z, SolveControl, Workspace) → SolveReport
                ┌───────────────▼──────────────────────────────────────────┐
  SOLVER        │ problems/ Problem (ODE, Laplace…) + Workspace            │
                │ linalg/   LinearOperator, IterativeSolver (SOR, AF1/ADI,  │
                │           GMRES), Thomas (scalar and block)               │
                └──────────────────────────────────────────────────────────┘
  CROSS-CUTTING instrument/  Events (Solver/Oracle/Iteration) → EventBus → Sinks
  POST-PROCESS  io/ CSV/JSON sinks (versioned schema)  →  python/simopt_analysis
                core/ basic types, errors, clock, validation
```

**Dependency rule** (checkable by includes): `core ← linalg ← problems ← oracle ← optim ← app`.
`instrument` depends only on `core`. Post-processing depends **only on the data format**, never on
the C++ code.

- `optim` does not know `problems`: it sees only `GradientOracle`. IGDM-D is the same for the ODE,
  Laplace or a synthetic problem.
- `oracle` does not know SOR, ADI or GMRES: it sees only `Problem`.
- No algorithm layer does I/O, plots or prints: it emits events.

---

## 2. Contracts between layers

These objects are what make the layers "talk properly". All are *value objects*: immutable once
built, validated in the constructor, and without pointers to internal state.

| Boundary | Request | Response |
|---|---|---|
| optim → oracle | `OracleRequest{z, k, prevGradNorm, zeta}` | `OracleResult{grad, gradNorm, certified, OracleStats}` |
| oracle → problem | `SolveControl{tol, maxIters, initialGuess}` + `Workspace&` | `SolveReport{residual, iters, converged, seconds}` |
| problem → linalg | `LinearOperator&`, `rhs`, `x` (in/out), `SolveControl` | `SolveReport` |
| any → instrument | `SolverEvent`, `OracleEvent`, `IterationEvent` | — |
| app → optim | graph built by the `Builder` | `RunResult{z*, F*, history, stop, totals}` |
| sinks → post-processing | files in `schema v1` (section 8) | — |

Conventions fixed once in `core/`:
- `residual` is always the `‖·‖₂` of the residual **as defined in the thesis** (Ch. 2). Scalings
  such as 1/h² are documented in the `Problem`, never implicit.
- Numerical failure (did not converge, stagnated) is **data** (`converged=false`,
  `certified=false`), not an exception. Exceptions are for programming or configuration errors.

---

## 3. Solver layer

### 3.1 `linalg/`: generic linear algebra

```cpp
namespace simopt::linalg {

class LinearOperator {                       // A, without forming the matrix
public:
  virtual ~LinearOperator() = default;
  virtual std::size_t size() const = 0;
  virtual void apply(const Vec& x, Vec& y) const = 0;           // y = A x
  virtual void applyTranspose(const Vec& x, Vec& y) const = 0;  // y = Aᵀ x  (adjoint)
};

class Preconditioner { public: virtual ~Preconditioner() = default;
  virtual void apply(const Vec& r, Vec& z) const = 0; };

class IterativeSolver {                      // Strategy
public:
  virtual ~IterativeSolver() = default;
  virtual SolveReport solve(const LinearOperator& A, const Vec& b,
                            Vec& x /* in: guess; out: solution */,
                            const SolveControl& ctl) = 0;
};

class Sor final   : public IterativeSolver { /* ω of eq. (2.48), stagnation safeguard */ };
class Gmres final : public IterativeSolver { /* restart + SOR preconditioner, as in the thesis */ };

// Thomas: used by AF1 (Alg. 3) and by the direct adjoint (only as a test reference)
void thomas(double a, double b, double c, const Vec& d, Vec& x);
}
```

- **The initial guess is the argument `x`.** The starting point stops being a side effect of a
  member (`phi_`, `y_`) and becomes an explicit policy (`SolveControl::initialGuess`), see 3.3.
- AF1/ADI is specific to Laplace and lives in `problems/laplace/`, implementing the same
  `IterativeSolver` interface over a structured operator.

### 3.2 `problems/`: the PDE-constrained problem of the thesis

```cpp
namespace simopt::problems {

class Workspace {                            // mutable state of ONE thread of execution
public:
  virtual ~Workspace() = default;
  // the concrete one holds u, ψ, buffers and caches; only the Problem that created it understands it
};

class Problem {                              // R(z,u)=0, F(z)=f(z,u(z))
public:
  virtual ~Problem() = default;
  virtual std::string name() const = 0;
  virtual std::size_t designDim() const = 0;
  virtual std::unique_ptr<Workspace> makeWorkspace() const = 0;        // Factory Method

  virtual SolveReport solveState  (const Vec& z, const SolveControl&, Workspace&) = 0;  // ‖R‖ ≤ τR
  virtual SolveReport solveAdjoint(const Vec& z, const SolveControl&, Workspace&) = 0;  // ‖r‖ ≤ τψ
  virtual Vec    reducedGradient(const Vec& z, const Workspace&) const = 0;  // ∇zF − (∂R/∂z)ᵀψ
  virtual double objective      (const Vec& z, const Workspace&) const = 0;
};
}
```

Implementations:

```
problems/
├── ode/       SecondOrderProblem       (state and adjoint: SOR; direct adjoint by Thomas only as a reference)
├── laplace/   Laplace2DProblem         (state: AF1 + Thomas; adjoint: restarted preconditioned GMRES)
└── synthetic/ QuadraticProblem         (closed-form solution and gradient: only to test oracle/optim)
```

- The solver of each equation is **injected** (Strategy), but the default configuration is always
  the thesis's. Injection serves tests (direct reference, fake solver) and leaves the extension
  point ready for the future.
- No plotting, no `getGridSize()` exposed to the optimizer and no hidden state: the `Problem` is
  reentrant, and all state lives in the `Workspace`.
- Regularization (the `λ(z0−1)²` of the ODE) becomes an explicit parameter of the problem, with
  objective and gradient in the same place.

### 3.3 Initial-guess policy (the only grey area)

The initial guess does not change the method, but it changes the number of iterations and
therefore the times. Today each solver does something different: the ODE state starts from the
linear interpolation of the boundary conditions; the ODE adjoint continues from the last `y_`; the
Laplace state continues from the last `phi_`; the GMRES of the Laplace adjoint starts from zero.
The SOR pseudocode in the thesis (Section 2.2.3.2) initializes with zeros.

Proposal: `InitialGuess::{Zero, BoundaryInterpolation, Previous}`, configurable per equation:
- preset `thesis`: reproduces exactly the behaviour of the code that produced the results of
  Ch. 7 (including the asymmetries above);
- preset `recommended` (**default**): `Previous` for state and adjoint in both problems,
  **including the GD baseline**, so that the comparison stays fair. The README documents the
  difference from Ch. 7.

---

## 4. Oracle layer

```cpp
namespace simopt::oracle {

struct OracleRequest { const Vec& z; int k; double prevGradNorm; double zeta; };
struct OracleStats   { int stateSolves, adjointSolves; long stateIters, adjointIters;
                       double stateResidual, adjointResidual, tauR, tauPsi; double seconds;
                       double stateSecPerDecade, adjointSecPerDecade;   // measured cost (for CalibratedGamma)
                       std::optional<double> dR, dPsi; };               // estimates of D_R, D_ψ, if any
struct OracleResult  { Vec grad; double gradNorm; bool certified; OracleStats stats; };

class GradientOracle {
public:
  virtual ~GradientOracle() = default;
  virtual OracleResult evaluate(const OracleRequest&) = 0;
  virtual double objective(const Vec& z) = 0;                // uses the last state (no re-solve)
};

// --- ARTEA tolerance policy (Strategy) ---
struct ToleranceTargets { double gamma1, gamma2; };
class ToleranceController {
public:
  virtual ~ToleranceController() = default;
  virtual ToleranceTargets targets(const OracleRequest&) = 0;
};
class FixedGamma      final : public ToleranceController { /* Section 7.1: (60,3) for IGD; (1e-3,1e-3)/(1e-1,1e-1) for IBFGS */ };
class ScheduledGamma  final : public ToleranceController { /* Obs. 4.1, Fig. 7.10: γ1,k and γ2,k as functions of k */ };
class CalibratedGamma final : public ToleranceController { /* section 4.1: γ = ζ·w/D̂, D̂ and w measured online */ };

struct ToleranceSafeguards { double floorR, floorPsi, ceilR, ceilPsi; int maxStateTries, maxAdjointTries;
                             double rhoR = 0.5, rhoPsi = 0.1; };   // Obs. 4.2–4.3

class ArteaOracle final : public GradientOracle {               // Algorithm 7, literally
public:
  ArteaOracle(problems::Problem&, std::unique_ptr<ToleranceController>,
              ToleranceSafeguards, instrument::EventBus* = nullptr);
  OracleResult evaluate(const OracleRequest&) override;
private:
  problems::Problem& problem_;
  std::unique_ptr<problems::Workspace> ws_;                     // owner of u, ψ and buffers
  // ...
};

class FixedToleranceOracle final : public GradientOracle { /* GD of Section 7.1: τR = τψ = 1e-9, SAME solvers and initial guess */ };

// Decorators
class CountingOracle;   // counts calls and time, without touching the real oracle
class CheckingOracle;   // in tests: compares with the reference gradient and measures ‖e‖/‖∇F‖ (H.12)
}
```

Design points:
- **Algorithm 7, literally**, with the corrections of the diagnosis: the adjoint loop counter is
  reset at every new state (line 14), the floor is applied to the solver tolerance and not to the
  acceptance test (Obs. 4.3), and there is a ceiling on τ(0).
- **ζ comes with the request.** The direction knows the admissible ζ (`ζ < c1'/c2'`, H.12).
  `CalibratedGamma` uses that ζ; `FixedGamma` uses it only for validation in the `Builder` and in
  the `CheckingOracle`.
- **`certified`** is true only when the acceptance tests of Algorithm 7 passed. Exhausting a
  safeguard gives `false`, and this is recorded.
- When ARTEA solves the same equation again (same z, smaller tolerance), the solver **continues**
  from the previous approximation. It is the same equation; this only avoids discarding iterations
  already done.

### 4.1 `CalibratedGamma`: choosing γ by the theory itself

The thesis already says which γ guarantees H.12: `γ1 ≤ ζ/(2D_R)` and `γ2 ≤ ζ/(2D_ψ)` (Section 4.1,
from eq. 4.3). ARTEA does not change; only **how γ is chosen** changes: instead of a sweep
(Fig. 7.1), from estimates of the constants D.

1. **ζ:** `ζ = s·c1'/c2'`, with safety factor s = 0.5.
2. **Optimal split of the allowed error between the two equations.** Minimizing the cost
   `a_R·log(1/τR) + a_ψ·log(1/τψ)` subject to `D_R τR + D_ψ τψ = ζ g` gives
   `γ1 = ζ·w_R / D_R`, `γ2 = ζ·w_ψ / D_ψ`, with `w_R = a_R/(a_R + a_ψ)` and `w_ψ = 1 − w_R`,
   where `a` = seconds per decade of residual reduction, measured from the `SolveReport`s
   (exponential moving average). With `w_R = w_ψ = 1/2` the thesis's split is recovered exactly.
   The more expensive equation automatically gets more slack: the observation of §7.2.3 becomes a
   rule.
3. **Estimate D by probing.** At a probe, the oracle computes, at the same z:
   - a reference gradient `g*` with tight tolerances (the floor);
   - a gradient with a loose state and a tight adjoint, which gives `D̂_R = ‖g − g*‖ / ‖R‖`;
   - a gradient with a tight state and a loose adjoint, which gives `D̂_ψ = ‖g − g*‖ / ‖r‖`.

   This measures the **actual error** of the gradient, not a bound. Cost: about 3 gradients per
   probe.
4. **When to probe:** at k = 0 and then at k = K, 2K, 4K… (geometric intervals, total cost
   O(log k)). Also probe when there is a sign of trouble: the rate of fallbacks to −ĝ rising, or
   ‖∇̄F̃‖ no longer decreasing.
5. **Robustness:** D̂ = maximum of the latest probes × 2 (conservative, because each probe sees
   only one direction of the error), γ limited to `[γ_min, γ_max]` and its change per probe
   limited (at most 10× at a time), so that it does not oscillate.
6. **No probe, no blind guess:** if the user turns the probes off, it falls back to `FixedGamma`
   with the thesis's values.

What this delivers: no γ sweep per problem or mesh, H.12 satisfied by construction (up to the
safety factor) and tolerances that never get stuck at the ceiling, as happened in Fig. 7.10.

---

## 5. Optimization layer

```cpp
namespace simopt::optim {

struct IterState { int k; const Vec& z; const Vec& grad; double gradNorm; };

class DirectionRule {                                   // Strategy
public:
  virtual ~DirectionRule() = default;
  virtual Vec  propose(const IterState&) = 0;
  virtual void observeStep(const Vec& s, const Vec& y) {}   // BFGS updates H with the ACTUAL step
  virtual void reset() {}
};
class SteepestDescent final : public DirectionRule {};
class Bfgs final : public DirectionRule {
  // Formula of Section 7.1: H_{k+1} = (I − ρ s yᵀ) H_k (I − ρ y sᵀ) + ρ s sᵀ, ρ = 1/(yᵀs).
  // Bfgs(std::unique_ptr<CurvaturePolicy>, std::unique_ptr<InitialScaling>, ResetPolicy)
};

// What to do with each pair (s, y) — Strategy. Any choice keeps H SPD, so s = −Hĝ is still a
// general direction; H.8 is then guaranteed by the H8Safeguard. The theory does not change.
class CurvaturePolicy { public: virtual ~CurvaturePolicy() = default;
  virtual CurvatureDecision decide(const Vec& s, const Vec& y, const Mat& H, const NoiseInfo&) = 0; };
class SkipIfNotPositive final;   // preset thesis: skip if yᵀs ≤ ε‖s‖‖y‖ (only avoids dividing by ~0)
class NoiseAwareSkip   final;    // default: skip if yᵀs ≤ κ‖s‖·ζ/(1−ζ)·(‖ĝ_k‖+‖ĝ_{k+1}‖)
class PowellDualDamping final;   // optional: s̃ = θs + (1−θ)Hy with s̃ᵀy = 0.2·yᵀHy (the right form for H)

class InitialScaling { public: virtual ~InitialScaling() = default; virtual double scale(const Vec& s, const Vec& y) = 0; };
class IdentityH0  final;          // preset thesis: H0 = I
class ShannoPhuaH0 final;         // default: before the 1st update, H0 = (sᵀy / yᵀy)·I

struct ResetPolicy { int maxConsecutiveFallbacks = 30; };   // H ← H0 after many consecutive fallbacks to −ĝ

struct H8Params { double c1p; double c2p = 1.0;
                  enum class Length { Normalize, Clip } length = Length::Normalize; double c3 = 0.0; };
class H8Safeguard final : public DirectionRule {        // Decorator: guarantees (5.10a)/(5.10b)
public:
  H8Safeguard(std::unique_ptr<DirectionRule> inner, H8Params);
  Vec  propose(const IterState&) override;  // 1) normalizes ‖s‖ = c2'‖ĝ‖ (or clips to [c3, c2']‖ĝ‖)
                                            // 2) tests −ĝᵀs ≥ c1'‖ĝ‖² AFTER normalizing  3) else −ĝ
  void observeStep(const Vec& s, const Vec& y) override { inner_->observeStep(s, y); }
  double maxZeta() const { return p_.c1p / p_.c2p; }   // the H.12 limit, for validation
  std::size_t fallbacks() const;                         // number of fallbacks to IGD (a thesis metric)
};

class StepRule { public: virtual ~StepRule() = default; virtual double step(int k) = 0; };
class ConstantStep; class DiminishingStep;              // H.13 and Section 6.2.2

class StoppingRule {                                    // Composite
public:
  virtual ~StoppingRule() = default;
  virtual std::optional<StopReason> check(const IterationEvent&) = 0;
};
class GradNormBelow; class MaxIterations; class MaxTime; class Diverged; class AnyOf;

class Igdmd final {                                     // the method of the thesis, written once
public:
  Igdmd(oracle::GradientOracle&, std::unique_ptr<H8Safeguard>,
        std::unique_ptr<StepRule>, std::unique_ptr<StoppingRule>,
        instrument::EventBus* = nullptr);
  RunResult run(const Vec& z0);
};
}
```

The whole IGDM-D loop, which today exists in two copies:

```cpp
RunResult Igdmd::run(const Vec& z0) {
  Vec z = z0, zOld, gOld; double gPrev = NaN;
  const double zeta = dir_->maxZeta();                             // H.12 limit (validation/diagnostics)
  for (int k = 0;; ++k) {
    auto o = oracle_.evaluate({z, k, gPrev, zeta});                // ARTEA
    IterationEvent ev{k, z, o, oracle_.objective(z)};
    bus_.publish(ev);
    if (auto why = stop_->check(ev)) return finish(z, o, *why);
    if (k > 0) dir_->observeStep(z - zOld, o.grad - gOld);         // (s,y) pair of the actual step, before proposing
    Vec s = dir_->propose({k, z, o.grad, o.gradNorm});             // H.8 guaranteed here
    zOld = z; gOld = o.grad; gPrev = o.gradNorm;
    z += step_->step(k) * s;
  }
}
```

The methods of the thesis, composed:

| Method | Assembly |
|---|---|
| GD (reference) | `Igdmd(FixedToleranceOracle, H8Safeguard(SteepestDescent), ConstantStep)` |
| IGD | `Igdmd(ArteaOracle(FixedGamma{60,3}), H8Safeguard(SteepestDescent), ConstantStep)` |
| IBFGS (preset `thesis`) | `Igdmd(ArteaOracle(FixedGamma{1e-3,1e-3}), H8Safeguard(Bfgs{SkipIfNotPositive, IdentityH0}, {1e-3, 1}), ConstantStep)` |
| IBFGS (preset `recommended`) | `Igdmd(ArteaOracle(CalibratedGamma), H8Safeguard(Bfgs{NoiseAwareSkip, ShannoPhuaH0}, {0.1, 1}), ConstantStep)` |

On `c1'`: Section 7.1 states `c1' = 1` together with `c2' = 1`, which forces `s = −ĝ`
(Cauchy–Schwarz). This has to be corrected in the text. In the code:
- preset `thesis`: 1e-3, as the original code;
- preset `recommended`: 0.1, that is, an angle of at most ~84° with −ĝ. Reason: `ζ < c1'/c2'`.
  With 1e-3 the admissible ζ is tiny, and the oracle has to tighten the tolerances ~100× more.
  With the test done after normalizing and a scaled H0, good quasi-Newton directions pass this
  angle comfortably. The final value is confirmed by the study of section 14 (fallback rate ×
  oracle cost).

---

## 6. Instrumentation (cross-cutting)

```cpp
namespace simopt::instrument {
struct SolverEvent    { Equation eq; int k; SolveControl ctl; SolveReport rep; };
struct OracleEvent    { int k; OracleStats stats; bool certified; };
struct IterationEvent { int k; Vec z; double F, gradNorm, step; bool fallback; };

class EventSink { public: virtual ~EventSink() = default;           // Observer
  virtual void on(const SolverEvent&) {}  virtual void on(const OracleEvent&) {}
  virtual void on(const IterationEvent&) {}  virtual void on(const RunSummary&) {} };

class EventBus { public: void subscribe(EventSink&); template<class E> void publish(const E&); };
}
```

Ready-made sinks: `CsvIterationSink`, `JsonRunSink`, `ConsoleProgressSink`, `NullSink`. Want to
measure something new (for example, adjoint iterations per call)? Write a sink, without touching
any algorithm.

---

## 7. Input layer

- A **JSON config** describes the whole graph. Each component has a `"type"` and parameters.
- **Registry + Factory**: each implementation registers itself by name (`"artea"`,
  `"fixed_gamma"`, `"bfgs"`…). A new component = a class + one registration line.
- The **Builder** validates the configuration (types, ranges, ζ consistent with H.8) **before**
  running.
- The **ExperimentRunner** expands sweeps (`"M": [64, 72, …]`, `"repeat": 5`) and writes each run
  to its own directory with the resolved config and the code version, so that it is reproducible.

```json
{
  "problem":   { "type": "laplace2d", "M": 64, "samples": "4(M+1)+2", "z_ref": [0, 1, -1],
                 "state_solver": { "type": "adi", "n_alpha": 5 },
                 "adjoint_solver": { "type": "gmres", "restart": 4, "precond": "sor" } },
  "oracle":    { "type": "artea",
                 "tolerance": { "type": "calibrated", "zeta_safety": 0.5, "probe": "geometric" },
                 "safeguards": { "floor": 1e-9, "rho_R": 0.5, "rho_psi": 0.1, "max_tries": 20 } },
  "preset": "recommended",
  "initial_guess": "previous",
  "optimizer": { "type": "igdmd",
                 "direction": { "type": "bfgs", "curvature": "noise_aware_skip", "h0": "shanno_phua",
                                "h8": { "c1p": 0.1, "c2p": 1.0, "length": "normalize" } },
                 "step": { "type": "constant", "t": "3.5/(ns-2)" },
                 "stop": { "grad_tol": 1e-6, "max_iters": 100000, "max_time": 3600 } },
  "z0": [0.5, 1.0, 0.25],
  "output": { "dir": "runs/laplace_ibfgs", "sinks": ["csv_iterations", "json_run"] }
}
```

CLI: `simopt run config.json`, `simopt sweep sweep.json`, `simopt check-gradient config.json`.

---

## 8. Output and post-processing (publication figures)

### 8.1 Separation of concerns
- The C++ code **only writes data**, in a versioned format (`schema_version: 1`):
  - `run.json`: resolved config, code commit, compiler and flags, machine, totals, stop reason;
  - `iterations.*`, `oracle.*`, `solver.*`: one row per event;
  - `fields/*.bin`: fields (u, ψ) when asked for, in binary with a header.
- Large numeric columns go in **binary** (Parquet through Arrow, or HDF5) so as not to weigh on
  the measured time; CSV remains a readable option. Buffered sinks, written at the end (or in a
  separate thread), **outside the clock** of the optimization.
- `gnuplot-iostream` goes, the `Problem`'s `plotComparison` goes, and the C++ code no longer
  depends on Boost.

### 8.2 The `python/simopt_analysis` package
```
python/simopt_analysis/
├── io.py            # reads the schema (checks the version), joins repetitions and sweeps into DataFrames
├── stats.py         # median, IQR, bootstrap; percentage reductions with CI
├── style/
│   ├── simopt.mplstyle      # the single house style
│   ├── sizes.py             # target widths: single/double column (Elsevier 90/190 mm, IEEE 3.5/7.16 in), A4 thesis
│   └── labels_pt.yaml / labels_en.yaml   # labels and symbols (thesis in PT, papers in EN)
├── figures/         # one pure function per kind: convergence(), time_vs_mesh(), reduction(), gamma_map(), field()
└── reproduce/       # one script per figure of Ch. 7: fig_7_1.py … fig_7_10.py
```
CLI: `simopt-fig reproduce --all --lang pt --target thesis` or `--target elsevier-1col`.

### 8.3 Quality standard (mandatory for every figure)
- **Vector**: PDF with embedded fonts (`pdf.fonttype = 42`), plus PGF for native LaTeX and PNG at
  600 dpi for slides. Dense elements (thousands of points, meshes) with `rasterized=True` inside
  the vector file, so that the PDF stays light.
- **The thesis's typography**: text in LaTeX (`text.usetex`) or mathtext with the document's font;
  8–9 pt at the final size, without rescaling in LaTeX (the figure is born at the exact column
  width).
- **Colours**: a colour-blind-safe categorical palette (Okabe–Ito) with **redundant markers and
  dashes**, readable in black-and-white print. Fields and heatmaps in perceptually uniform maps
  (`cividis`/`viridis`; diverging centred at zero for errors).
- **Honest statistics**: times with repetitions show the median and the interquartile range (band
  or bars), never a single run. Percentage reductions with a confidence interval.
- **Axes**: log where the quantity varies by orders of magnitude (‖∇F‖, residuals, tolerances),
  with minor ticks; units and symbols as in the thesis (`τ_R`, `γ_1`, `‖∇̄F̃(z_k)‖₂`).
- **Layout**: `constrained_layout`, labelled panels (a), (b)…, legend outside the data area when
  possible, no title inside the figure (the title is the LaTeX caption).
- **Reproducibility**: every figure writes next to it a `.json` with its source runs (config hash
  and commit). `make figures` regenerates everything from `runs/`. Smoke tests check that each
  figure is generated without error.

### 8.4 Planned kinds of figure
| Figure | Use |
|---|---|
| Convergence `‖∇̄F̃‖` vs iteration and vs time | GD/IGD/IBFGS comparison |
| Time vs M with bands, and percentage reduction | Figs. 7.3, 7.4, 7.8, 7.10 |
| (γ1, γ2) map of convergence/time | Fig. 7.1 |
| Tolerances τR, τψ and residuals along the iterations | ARTEA diagnostics |
| Solver iterations per call (state vs adjoint) | the asymmetry of §7.2.3 |
| Field u(x,y) with contours + measurement points; error in a diverging map | Laplace |
| Optimal solution vs reference with sampled points | ODE |
| Animation of the optimization (optional, ffmpeg) | presentations |

---

## 9. Directory structure

```
SimOpt/
├── CMakeLists.txt  CMakePresets.json  CITATION.cff  LICENSE  README.md  CHANGELOG.md
├── include/simopt/
│   ├── core/        types.hpp, solve_control.hpp, errors.hpp, timer.hpp
│   ├── linalg/      linear_operator.hpp, iterative_solver.hpp, sor.hpp, gmres.hpp, thomas.hpp
│   ├── problems/    problem.hpp, workspace.hpp, ode/…, laplace/…, synthetic/…
│   ├── oracle/      gradient_oracle.hpp, artea.hpp, tolerance_controller.hpp, fixed_tolerance.hpp
│   ├── optim/       igdmd.hpp, direction_rule.hpp, h8_safeguard.hpp, bfgs.hpp, step_rule.hpp, stopping.hpp
│   ├── instrument/  events.hpp, event_bus.hpp, sinks.hpp
│   └── app/         config.hpp, registry.hpp, builder.hpp, experiment_runner.hpp
├── src/             (mirrors include/)
├── apps/simopt/     main.cpp  (CLI)
├── configs/thesis/  ode_gd.json, ode_igd.json, ode_ibfgs.json, laplace_*.json   # Ch. 7
├── tests/
│   ├── unit/        linalg, BFGS policies, H8Safeguard, controllers
│   ├── contract/    every Problem: adjoint vs finite differences; every Oracle: H.12 when certified
│   ├── theory/      IGDM-D with QuadraticProblem + an oracle with controlled error ζ‖g‖
│   └── regression/  short runs with a reference result
├── bench/           Google Benchmark of the kernels (SOR, ADI, GMRES, stencil)
├── python/simopt_analysis/   style, figures, reproduce/
├── third_party/     (or FetchContent: Catch2 v3, nlohmann_json)
├── docs/            architecture, "how to add a problem" guide, theory ↔ code
└── .github/workflows/  ci.yml (build + tests), docs.yml (Pages)
```

---

## 10. Patterns used and why

| Pattern | Where | Reason |
|---|---|---|
| Strategy | IterativeSolver, ToleranceController, DirectionRule, StepRule, CurvaturePolicy, InitialScaling, InitialGuess | Variants swappable by configuration (presets `thesis` and `recommended`) |
| Decorator | H8Safeguard, CountingOracle, CheckingOracle | Guarantees and measurements without changing the decorated piece |
| Composite | StoppingRule (`AnyOf`) | Combinable criteria |
| Observer | EventBus + EventSink | Algorithms without I/O; new metrics without touching the core |
| Factory Method | `Problem::makeWorkspace()` | Each problem creates its own opaque state |
| Registry + Abstract Factory | app/ | Components by name from the JSON |
| Builder | app/ | Validation of the whole graph before running |
| Null Object | NullSink | Removes `if`s and flags |
| Value Object | Request/Result/Report/Settings | Immutable, validated contracts between layers |

To avoid: deep inheritance, Template Method in the loop, Singleton, global state, templates in
the algorithm layer (virtual polymorphism costs nothing next to a PDE solve). Templates and
optimized code stay in the `linalg/` kernels.

---

## 11. Traceability thesis ↔ code

| Thesis | Code |
|---|---|
| Problem (2.x), R(z,u)=0 | `problems::Problem` |
| Discrete adjoint method (Ch. 3) | `Problem::solveAdjoint` + `reducedGradient` |
| Choice of γ1, γ2 (eq. 4.2, Obs. 4.1); limit γ ≤ ζ/(2D) (Section 4.1) | `FixedGamma`, `ScheduledGamma`, `CalibratedGamma` |
| ARTEA, Algorithm 7, Obs. 4.1–4.3 | `oracle::ArteaOracle`, `ToleranceController`, `ToleranceSafeguards` |
| H.8 (5.10a/b) | `optim::H8Safeguard` |
| H.12 (ζ) | `OracleRequest::zeta`, `OracleResult::certified`, `CheckingOracle` test |
| H.13 / Section 6.2.2 (steps) | `ConstantStep` / `DiminishingStep` |
| IGDM-D (6.1) | `optim::Igdmd` |
| IGD, IBFGS (7.1) | compositions of section 5 + `configs/thesis/` |

---

## 12. Performance

Principle: **almost all the cost is in the state and adjoint solves**. The optimizer (m = 3 or 8)
and the oracle are negligible. Hence the order of attack: (1) do fewer solver iterations, (2) make
each iteration cheaper, (3) only then micro-optimize. Abstraction stays at the coarse level (one
virtual call per *solve*), never per element.

The scope rule: **the same methods as the thesis, the same mathematics**. What is optimized is how
each method is executed, never which method is used. Whenever possible, the optimized version
produces **the same numbers** (the same sequence of floating-point operations); when the order of
sums changes (parallelism), the difference stays at the rounding level and is checked by tests.

### 12.1 ODE SOR (state and adjoint)
- **One pass per iteration.** Today each iteration goes through memory 3–4 times: residual,
  correction sweep, update and norm. All of it can be fused into a single loop: compute `L_j`, the
  correction `c_j = (−L_j − a·c_{j−1})·ω/b`, accumulate `‖L‖²` and update `y_{j−2}`, which no later
  residual uses. The arithmetic and the result are identical to the SOR algorithm of the thesis.
- **No allocation inside the loop.** Today `lPhiVec` and `pxj` are new vectors at every iteration
  (`src/SecondOrderSimulator.cpp:268-271`); for M ~ 100, allocating costs more than the
  arithmetic. `p(x_j)` depends only on z: compute it once per solve.
- **Stopping test on the square**: compare `‖L‖² < τ²`, without a `sqrt` per iteration.
- ω (eq. 2.48) and the coefficients `ā, b̄, c̄` computed once per z, shared between state and
  adjoint (the adjoint uses the same coefficients, swapped).

### 12.2 AF1/ADI + Thomas for Laplace (state)
- **Thomas prefactored per α.** The line systems have constant coefficients (`offDiag`,
  `2/h² + β`) for each value of the periodic α sequence (n_α = 5). Today `scalarThomas` refactors
  at every line, every sweep, every iteration, and also allocates two vectors per call
  (`src/LinearAlgebra.cpp:24-25`). Precomputing the multipliers and `1/pivot` once per α when the
  problem is created, each line solve becomes only forward and backward substitution, **without
  divisions**. Same result.
- **Batched Thomas.** All lines of a sweep share the same coefficients. Instead of solving one line
  at a time (which, in the row sweep of a column-major matrix, accesses memory with stride P), **all
  lines are solved together**, advancing column by column over contiguous vectors. This gives
  sequential memory access and automatic SIMD vectorization, with the same arithmetic per line.
- **Fused 5-point residual**: today it is five `submat`s added with temporaries, then the norm. A
  single loop computes the residual and accumulates `‖·‖²`.
- **Optional OpenMP** over the lines in the sweeps and in the residual, for large M. With a fixed
  number of threads, recorded in `run.json`; the thesis comparisons run with 1 thread.

### 12.3 Restarted preconditioned GMRES (Laplace adjoint)
- **Matrix-free matrix-vector product**: apply the stencil directly, without `arma::sp_mat`
  (`Tt_sparse_`, `B_sparse_`) and its index indirection.
- **Krylov basis, Hessenberg matrix and Givens rotations preallocated** in the `Workspace`; the
  residual estimated by the rotations during the cycle (standard GMRES) and the true residual only
  at the end of each restart, as today. Restart (m = 4) and orthogonalization stay as they are, so
  as not to change the numerics.
- SOR preconditioner applied with a fused kernel.

### 12.4 Assembly of the gradient and the objective
- **Reduced gradient without a dense matrix**: `dRdz_` is P²×m, but it has entries only on one
  boundary line (Laplace). Compute `(∂R/∂z)ᵀψ` as m sums over that boundary: from O(P²m) to O(Pm).
  For the ODE likewise, without allocating `dRdzT` (8×P) at every call.
- **Objective and adjoint right-hand side only at the measured points**: today
  `(u % selected_) − Z_` creates P×P matrices at every evaluation. With the list of the n_s
  indices, the cost goes from O(P²) to O(n_s).

### 12.5 Oracle and optimizer
- ARTEA without allocations: `u`, `ψ` and buffers live in the `Workspace`.
- When ARTEA solves the **same** equation again (same z, smaller tolerance), the solver continues
  from the previous approximation.
- The initial guess between iterations follows the policy of section 3.3 (presets `thesis` or
  `recommended`).
- IGDM-D/IBFGS: m ≤ 8, negligible cost. Still, `H y` computed once per iteration, the rank-2
  update in place, and explicit symmetrization.

### 12.6 Implementation in general
- **Zero allocation in steady state**, checked by an allocation counter in the debug-mode tests.
- Explicit loops with `__restrict` pointers in the hot kernels; Armadillo stays for setup and cold
  code.
- `final` classes and kernels as internal functions of the concrete solvers, so that the compiler
  removes virtual calls and inlines.
- **Measure before optimizing**: profile (perf/VTune) the thesis runs to confirm where the time
  really goes.
- **Safety net**: regression tests that compare, on the thesis configurations, iterations,
  residuals and z* with the current version (bit-for-bit equal where the arithmetic does not
  change; rounding tolerance where it does).

### 12.7 Build
- CMake with presets: `release` (`-O3`, LTO/IPO, `-DNDEBUG -DARMA_NO_DEBUG`), `native` (adds
  `-march=native`, only to run locally; never in the distributed package), `debug` + sanitizers
  (ASan/UBSan).
- No `-ffast-math` (it breaks NaN/Inf tests and reproducibility); `-fno-math-errno` is safe.
- Optimized BLAS/LAPACK (OpenBLAS/MKL) only where there is real dense algebra; the core has almost
  none.

### 12.8 Instrumentation at no cost
- An event without a subscriber is not built (`if (bus.wants<SolverEvent>())`).
- Buffered sinks, written at the end or in a separate thread, outside the clock.
- Measure **CPU time per run** in addition to wall time.

### 12.9 Experiments
- Sweeps are independent: the `ExperimentRunner` runs them in parallel (each with its own
  `Problem`/`Workspace`, possible because nothing is global). **To measure time** (the thesis
  comparisons), run serially, with fixed CPU affinity and repetitions.
- Kernel benchmarks with Google Benchmark (`bench/`) and an optional performance-regression check
  in CI.

---

## 13. Future work (changes the method, outside the current scope)

| Idea | Why it is left out | Extension point |
|---|---|---|
| Multigrid, CG and fast DST solvers for Laplace; direct Thomas as a baseline for the ODE | Replaces the thesis's solver | `IterativeSolver` |
| Line search (H.14) | The thesis shows it does not apply to PDE-constrained problems (inexact F) | `StepRule` |
| Finite-difference oracle (IGDM-A, Ch. 5) | Another method (outside the oracle/IGDM-D scope) | `GradientOracle` |
| "Lengthening" of the (s, y) pair with extra gradients, for reliable curvature with small steps | Changes the cost and the flow of the oracle | `CurvaturePolicy` + oracle |

---

## 14. Design decisions

Criteria, in this order: (1) do not change the method or the theory; (2) performance;
(3) robustness without manual calibration; (4) reproducibility of Ch. 7 by the `thesis` preset.

| Decision | Choice (`recommended`) | Why |
|---|---|---|
| Choice of γ | `CalibratedGamma` | Uses the thesis's own condition (γ ≤ ζ/2D), removes the sweep and corrects the error split by cost |
| Safety factor on ζ | 0.5 | Margin for the error of the D estimates |
| c1' (H.8 angle) | 0.1 | Balance between fallbacks to −ĝ and the admissible ζ (oracle cost); confirmed by the study below |
| Direction length | Normalize (‖s‖ = ‖ĝ‖) | Keeps the step regime of IGD (fixed step calibrated by L); `Clip` stays as an experimental option |
| Safeguard test | After normalizing | Before normalizing, the test depends on the scale of H and rejects good directions (the likely cause of the constant fallbacks) |
| BFGS curvature | `NoiseAwareSkip` (κ = 2) | Uses the H.12 information to discard (s, y) pairs dominated by the gradient error; does not distort H as damping does |
| Damping | Off (dual Powell available) | Skipping addresses the cause (noise); damping only masks it |
| H0 | Shanno–Phua | Corrects the scale of H on badly scaled problems (ODE), standard in the quasi-Newton literature |
| Reset of H | After 30 consecutive fallbacks | Keeps the current heuristic, now documented and configurable |
| Initial guess | `Previous` for every equation, GD included | Performance with a fair comparison |
| `certified = false` | Record it and continue; optional strict mode to stop | Follows Obs. 4.3 (a numerical safeguard), but stays visible |
| Parallelism | 1 thread per run; sweeps in parallel | Times comparable with the thesis; throughput in the experiments |

**Validation study** (before fixing the defaults; becomes `configs/studies/` and figures in the
post-processing):
1. Reproduce Ch. 7 with the `thesis` preset (regression: the same iterations and times of the same
   order).
2. Ablation, one change at a time on top of `thesis`: H.8 test after normalizing → Shanno–Phua H0 →
   `NoiseAwareSkip` → `Previous` → `CalibratedGamma`. Measure time, iterations, solves, fallbacks to
   −ĝ and certification.
3. Sweep of c1' ∈ {1e-3, 1e-2, 0.1, 0.3} with `CalibratedGamma`: choose the c1' with the smallest
   total time.
4. Check the exact gradient at the final point of every run (to avoid false convergence).

## Updates after the implementation

* `StepRule` gained the `theory` kind: `t = θ · 2c1/(c2² L)` (Thm. 6.4 + H.13), with `L` estimated
  from the Hessian of F (`oracle/curvature`) and re-estimated at k = 100, 400, … when F is not
  quadratic (`Problem::constantHessian()`); see `docs/PARAMETERS.md`, E06.
* `CalibratedGamma` corrects the scale of D with the error measured in the run itself (feedback),
  but it still estimates D: H.12 fails in part of the iterations (E08). This is why the default
  became `CertifiedGamma` (`oracle/certified_gamma`): the problem provides the exact constants of
  the error bound (`Problem::errorConstants`), with `‖∇̄F̃ − ∇F‖ ≤ D_R‖R‖ + D_ψ‖r‖` for any
  residuals, and γ = ẑ·w/D with ẑ = ζ/(1+ζ) makes H.12 hold at every certified iteration. For
  Laplace the constants do not depend on z (computed once); for the ODE they depend on z and,
  between recomputations, are bounded by rigorous perturbation bounds (`ErrorConstants::near`).
  See `docs/PARAMETERS.md`, E09–E09d.
* GMRES: Arnoldi by classical Gram–Schmidt twice (CGS2) with a fused sweep; reductions with four
  accumulators. AF1: column solves interleaved four at a time.
* The `recommended` preset is the default; all of its values come from the studies in
  `experiments/`.
* Error-budget split of the certified γ (`cost_split`): the default `work` uses the work counted by
  the solvers (`SolveReport::work`, in flops, with a latency weight on the Thomas recurrences of
  the GMRES preconditioner) instead of wall-clock time; the run is deterministic (the same number
  of iterations at every repetition). `measured` and `equal` remain available.
* Snapshots for animations: `output.snapshots = n` turns on the `SnapshotRecorder` (an
  `EventSink`), which keeps z and the state u at k = 0, round(10^(j/n)) and at the last iteration,
  in `snapshots.csv`. It copies vectors only at those iterations; with `n = 0` (the default) it is
  not subscribed.
* Post-processing implemented (`python/simopt_analysis`): `style.py` (LaTeX through `text.usetex`
  with Latin Modern and amsmath, Okabe–Ito with redundant markers and dashes, vector PDF + 600 dpi
  PNG; without LaTeX installed it falls back to mathtext), `figures.py` (convergence, thesis ×
  recommended grid, cost by part, ARTEA tolerances, solutions, the H.12 ratio, parameter studies),
  `animate.py` (MP4 1080p and GIF video of the optimization: a timeline by arc length and log k with
  smoothing, smooth zoom for Laplace) and `experiments/make_figures.py`, which regenerates all figures
  of `docs/figures` and the videos of `docs/media`.
* Departures from the plan, as in the code:
  * C++23 standard (since version 3; 2.0.0 used C++17); a numerical core without dependencies;
    `nlohmann_json` only in the application layer; Catch2 v3 in the tests (both found on the system
    or fetched by CMake).
  * Output in JSON + CSV (`run.json`, `iterations.csv`, `measurements.csv`, `field_*.csv`,
    `snapshots.csv`), written outside the clock of the optimization; there is no Parquet/HDF5 and
    no `fields/*.bin`.
  * The input layer in three files: `src/app/presets.cpp` (preset defaults), `src/app/config.cpp`
    (overrides, merge patch and the register of known keys: an unknown key is an error, with the
    closest key as a suggestion) and `src/app/builder.cpp` (the object graph of a run). There is
    no generic registry/factory: the types are few and the builder picks them by name.
  * The actual tree: `include/simopt/{core,linalg,problems,oracle,optim,instrument,app}`, `src/`
    mirroring it, `apps/simopt` (CLI), `configs/{thesis,recommended}`, `tests/` (Catch2, one file
    per layer, with the contract and theory tests inside them), `bench/` (own micro-benchmarks,
    without Google Benchmark), `experiments/` (studies E01–E10, validation and gallery), `python/`
    (package and tests) and `legacy/` (the original code, for reference only).
  * Python package: `io.py`, `style.py`, `figures.py`, `animate.py`, `sweep.py` and `__main__.py`
    (`simopt-analysis summary|plot|animate`); the README figures are regenerated by
    `experiments/make_figures.py`. Tests in `python/tests` (units without the executable; end to end
    with `SIMOPT_EXE`).
  * Continuous integration: `.github/workflows/ci.yml` (Linux GCC and Clang in Release, GCC Debug
    with sanitizers, Windows MinGW-w64; C++ and Python tests).
* Version 3 (after the first public release):
  * The problem contract is a concept (`simopt::ReducedProblem`, `reduced_problem.hpp`): a plain
    type with its own state, solvers and adjoint, no base class; `ProblemAdapter` erases the type
    for the engine (one virtual call per solve). Optional members, detected at compile time, add
    certified γ (`errorConstants`), direct solves (`solveExact`), the exact H.13 step
    (`constantHessian`), fields and measurements, noisy data (`setData`, `predictions`).
  * A gallery of six inverse problems (`examples/gallery`) written against that contract, and
    registered as problem types of the command line (`apps/simopt/gallery.cpp`).
  * Exact gradients by a direct solver: `Problem::solveExact` for reference gradients, checks and
    the `direct` oracle (`OracleOptions::Kind::Direct`, study E11); `simopt::taylorTest`.
  * Noisy data and regularization (`inverse.hpp`): `addNoise`, the `problems::Tikhonov` wrapper
    (its error constants carry over, so certified γ still holds), the discrepancy stop and
    Morozov's α (`discrepancyPrinciple`); study E12.
  * Python module `simopt` (`python/bindings`, nanobind): the library, the problems by name, the
    configuration layer, and problems written in Python (duck typing, wrapped by a `Problem` that
    calls back into Python); the run releases the GIL.
