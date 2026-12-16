# Parameters of the `recommended` preset

Every free constant of SimOpt is set by a measurement, never by habit. The methods themselves
(SOR with eq. 2.48; AF1/ADI with periodic α and Thomas; preconditioned restarted GMRES; ARTEA;
IGDM-D with IGD and IBFGS) are those of the thesis and are not tuned here. What is tuned are
the constants the theory leaves free, under one rule: **H.8, H.12 and H.13 must hold together**,
so that Theorem 6.9 applies to every run made with the defaults.

Each decision below names the study in `experiments/` that produced it. Studies run the
`simopt` executable sequentially on one machine (timings comparable within a study), and every
run records the exact gradient norm at its final point, so a configuration that stops early
because of gradient error is visible, not rewarded.

The `thesis` preset is kept to reproduce Sec. 7.1 exactly; it is not a recommendation.

## How the theory couples the constants

* H.8 (5.10a)–(5.10b): `c1' ‖∇̄F̃‖² ≤ −∇̄F̃ᵀs` and `‖s‖ ≤ c2' ‖∇̄F̃‖`. The direction is normalized,
  so `c2' = 1`; steepest descent satisfies H.8 with `c1' = 1`.
* H.12: `‖∇̄F̃ − ∇F‖ ≤ ζ ‖∇F‖` with `ζ < c1'/c2'`. ARTEA guarantees it when
  `γ1 ≤ ζ/(2 D_R)` and `γ2 ≤ ζ/(2 D_ψ)` (Sec. 4.1); the certified controller sets
  `ζ = safety · c1'/c2'` and computes `D_R`, `D_ψ` exactly from the discrete equations.
* Thm. 6.4 turns H.8 + H.12 into `c1 = (c1' − ζ c2')/(1 + ζ)²` and `c2 = c2'/(1 − ζ)` for the
  exact gradient, and H.13 / Lemma 6.5 require `t_k ≤ (2 c1 − γ)/(c2² L)`.
* The step is therefore `t = θ · 2 c1/(c2² L)` with `θ < 1`. `L` is the spectral radius of the
  Hessian of `F` (Prop. 2.2 / H.6), estimated at `z0` by central differences of tight gradients;
  for a non-quadratic `F` it is re-estimated at `k = 100, 400, 1600, …` and never decreased.

A small `ζ` costs solver work at every iteration but allows a long step; a large `ζ` makes
solves cheap but shrinks the step (for IGD the factor `2(1 − ζ)³/(1 + ζ)²` is 1.2 at ζ = 0.1
and 0.11 at ζ = 0.5). That trade-off, not the convergence proof, decides the defaults.

Two findings about the settings of Sec. 7.1 follow from these relations:

* IGD with `γ = (60, 3)` and `t = 1.15/12` (ODE) ends with `‖∇F‖ = 1.5–2.1·10⁻⁶` when
  `‖∇̄F̃‖ < 10⁻⁶`, i.e. an effective `ζ ≥ 0.43`; with that `ζ`, H.13 admits `t ≤ 0.18/L`, while
  `t = 1.15/12 ≈ 1.9/L` (L = 19.7 at z0, M = 32).
* IBFGS with `c1' = 10⁻³` admits `t ≤ 2·10⁻³/L`; Sec. 7.1 uses a step of order `1/L`.

## Decisions

| Parameter | `thesis` | `recommended` | Evidence |
|---|---|---|---|
| state initial guess | boundary (ODE), previous (Laplace) | previous | E02 |
| adjoint initial guess | previous (ODE), zero (Laplace) | previous | E02 |
| GMRES restart (Laplace adjoint) | legacy adaptive | m = 6 | E03, E03b |
| block-SOR preconditioner ω | legacy fit `2.08188 − 2.52909/M^0.59664` | optimal line-SOR weight (closed form) | E03, `simopt_omega_check` |
| SOR ω (ODE) | eq. (2.48) | eq. (2.48) | `simopt_omega_check` |
| tolerance controller | fixed γ | certified γ (exact error constants: H.12 at every iteration) | E08, E09, E09c |
| ζ (IGD) | — (γ = 60, 3) | ζ = 0.15 (ODE), 0.3 (Laplace) | E09d |
| c1', ζ, curvature, H₀ (IBFGS) | 10⁻³, — (γ = 10⁻³, 10⁻¹), skip, I | ODE: c1' = 0.8, ζ = 0.1 c1' = 0.08; Laplace: c1' = 0.2, ζ = 0.5 c1' = 0.1; skip, I | E09d, E05c |
| ODE constants between anchors | — | perturbation bounds, new anchor at 30 % inflation | E09c |
| split of the error budget (certified γ) | equal (½, ½) | by solver work (deterministic cost model) | E09, below |
| ρ_R, ρ_ψ; H.8 length; n_α | 0.5, 0.1; normalize; 5 | unchanged | E08 |
| step | `c/n_s` | `θ · 2 c1/(c2² L)`; θ = 0.99 if F is quadratic (L exact), else θ = 0.9 with L re-estimated at k = 100, 400, … | Thm. 6.4, H.13, E06 |
| tolerance ceiling | τ₀ | τ₀ (Alg. 7) | E07 |

### E02 — initial guesses

Previous solution for both equations is fastest in every case, by 1.4× to 12×
(ODE IGD M = 32: 10.7 s vs 67–120 s; Laplace IGD M = 32: 3.4 s vs 21–41 s; GD: 3.4–3.6 s vs
4.6–13.7 s). Warm starts do not change the method: the solvers are still run to the tolerance
ARTEA prescribes.

### E03 — GMRES restart and preconditioner

The adjoint is a small share of the Laplace cost and the restart length barely matters: at
M = 32 (GD) m = 2–4 are within 4 % (best m = 3), at M = 64 (IBFGS) m = 2–6 are within 8 % of the
adjoint time. The legacy fit of the preconditioner's relaxation factor (≈ 1.76 at M = 32) is the
best or within a few percent of the best in both cases; fixed ω ≤ 1.6 is 15–40 % slower.

### The calibrated γ must be corrected with the run's own error

(History: this controller was the default until E08/E09 showed that no tuning of it makes H.12
hold at every iteration; it remains available as `oracle.gamma.type = "calibrated"`. E04, E05 and
E05b below were measured with it.)

Probes from cold starts underestimate `D_R`, `D_ψ` for the warm-started solves of the run (the
error a warm start leaves is smooth, where `‖A⁻¹‖` is largest). With probes only, the measured
ratio `‖∇̄F̃ − ∇F‖/‖∇F‖` (`output.check_h12_every`) exceeded ζ in 36 % (Laplace IBFGS, ζ = 0.25)
and 70 % (Laplace IGD, ζ = 0.5) of the iterations, while the ODE was over-solved by 15×. With
the error feedback (the probe's tight gradient is compared with the run's gradient at the same
point and the scale of D corrected), violations fall to a few percent, concentrated in the first
iterations, and the ODE no longer over-solves.

### E04 — ζ for IGD

ζ is the only free constant of IGD (c1' = c2' = 1). Small ζ means tighter solves but a longer
step (factor `2(1 − ζ)³/(1 + ζ)²`: 1.82 at ζ = 0.03, 0.11 at ζ = 0.5); the step wins down to
ζ ≈ 0.03, below which the extra solver work stops paying. Seconds to `‖∇̄F̃‖ ≤ 10⁻⁶`
(K = first probe iteration):

| ζ | ODE M=32 | Laplace M=32 | Laplace M=48 |
|---|---|---|---|
| 0.01 | 0.89–0.91 | 0.92–1.11 | 3.40–3.60 |
| **0.03** | **0.85** | **0.88**–0.95 | **2.84**–2.91 |
| 0.10 | 1.07–1.10 | 0.95–1.06 | 2.81–3.01 |
| 0.20 | 1.79–1.86 | 1.24–1.40 | 3.35–4.09 |
| 0.50 | 11.7 | 3.4 | 11.2–12.3 |

(For reference, the thesis settings take 4.8 s on ODE M = 32.) K = 1 and K = 10 are within
noise; K = 1 is kept because it starts the error feedback earliest. Every run ends with an exact
gradient norm of 1.00·10⁻⁶ ± 0.3 %: with H.12 enforced, the stopping test on `∇̄F̃` is a test on
`∇F`.

### E05 — IBFGS: c1', ζ, curvature policy, H₀

All 144 combinations (c1' ∈ {0.05, …, 0.8}, ζ_safety ∈ {0.05, 0.2, 0.5}, skip / Powell,
H₀ = I / Shanno–Phua) on ODE and Laplace, M = 32. Individual timings are noisy (with a constant
step the path, and the number of rejected BFGS pairs, changes discretely with the constants), so
the choice is by the geometric mean over both problems and by medians per axis:

* ζ_safety: median 2.6 s (0.05), 3.9 s (0.2), 11.1 s (0.5) on the ODE; 0.86 / 1.06 / 1.50 s on
  Laplace. Small ζ wins, as for IGD.
* c1': 0.05 is far too small (median 37 s on the ODE: the step factor scales with c1'); 0.4–0.8
  are equivalent.
* H₀: identity is better on Laplace (median 0.77 vs 1.63 s), Shanno–Phua slightly better on the
  ODE (4.6 vs 5.8 s); identity wins overall.
* Curvature: skip and Powell damping are within noise.

Best geometric mean: c1' = 0.4, ζ_safety = 0.05, skip, H₀ = I (0.40 s ODE, 0.28 s Laplace).

Under H.8 + H.13 the BFGS direction is normalized to `‖s‖ = c2'‖∇̄F̃‖` and the step is constant,
so IBFGS gains from the direction's angle only, not from its quasi-Newton length; with the
admissible step IBFGS is therefore not systematically faster than IGD on these problems. That is
a property of the theory's constant-step regime, not of the implementation.

### E03 (M = 64, GD) and solver kernels

For GD at M = 64 the adjoint is three quarters of the time (tight fixed tolerance): m = 3, 4, 6
give 41.3, 42.7, 46.4 s. The GMRES kernel was then rewritten (four-way reductions, CGS2 with one
fused sweep per pass), which lowers the cost per iteration from 14.5–16 to 10–12 ns per unknown
and makes longer restarts cheaper; E03b re-measures m with the new kernel.

E03b, same GD run with the new kernel (identical iterates for every m, so only the solver cost
differs): m = 3, 4, 6 give 31.7, 29.6, 28.9 s (adjoint 25.8, 24.2, 23.7 s), against 41–46 s with
the previous kernel. m = 6 is the default. (In the IBFGS run the iterates differ with m, so total
adjoint work there reflects the path, not the restart length.)

### E05b — IBFGS confirmation at M = 64

Seconds to `‖∇̄F̃‖ ≤ 10⁻⁶` (ζ = 0.05 c1', H₀ = I):

| c1' | curvature | ODE M=64 | Laplace M=64 |
|---|---|---|---|
| 0.2 | skip | 5.69 | 3.57 |
| **0.4** | **skip** | **3.47** | **4.88** |
| 0.8 | skip | 2.51 | 5.20 |
| 0.2 | Powell | 9.17 | 2.92 |
| 0.4 | Powell | 7.19 | 4.39 |
| 0.8 | Powell | 4.72 | 4.79 |

Skip beats Powell damping on the ODE at every c1' and is within noise on Laplace. Over the four
cases of E05 and E05b (ODE and Laplace, M = 32 and 64) the geometric mean is 1.17 s for c1' = 0.4
and 1.56 s for c1' = 0.8, so c1' = 0.4 with skip stays the default. For comparison, the thesis
settings take 116 s (ODE M = 64) with this code and 47.5 s with the pre-2.0 code.

### E06 — fraction θ of the admissible step

`θ < 1` must cover two things: the slack `γ > 0` of H.13, and the error of the estimated `L`.
Estimated at one point, `L` is a lower bound of the Lipschitz constant on the level set unless the
Hessian is constant. Seconds (re-estimation on; "div." = diverged):

| case | θ = 0.5 | 0.8 | 0.9 | 0.95 | 0.99 |
|---|---|---|---|---|---|
| ODE GD 32 | 6.65 | 4.45 | 4.08 | 3.91 | div. |
| ODE IGD 32 | 1.73 | 1.16 | 0.92 | 0.85 | 0.81 |
| ODE IBFGS 32 | 3.68 | 1.16 | 0.38 | 0.53 | 0.29 |
| Laplace GD 32 | 3.55 | 2.35 | 2.41 | 2.25 | 2.21 |
| Laplace IGD 32 | 0.77 | 0.62 | 0.52 | 0.48 | 0.48 |
| Laplace IBFGS 32 | 0.84 | 0.54 | 0.17 | 0.20 | 0.15 |
| ODE GD 64 | | | 20.9 | | div. |
| ODE IGD 64 | | | 6.11 | | 5.50 |
| ODE IBFGS 64 | | | 4.14 | | 1.79 |
| Laplace GD 64 | | | 29.4 | | 29.1 |
| Laplace IGD 64 | | | 6.49 | | 4.24 |
| Laplace IBFGS 64 | | | 5.15 | | 4.19 |

On the ODE, `L` grows from 19.68 at `z0` to 20.24 along the path; GD, whose admissible step is
exactly `2/L`, diverges at θ = 0.99 (with or without re-estimation, before the first re-estimate
at k = 100). The Laplace objective is quadratic (the state is linear in z), its `L` is exact
(53.75 at M = 32), and θ = 0.99 is safe and fastest for every method. Hence `theta = "auto"`:
0.99 when the problem declares a constant Hessian (`Problem::constantHessian()`, then nothing is
re-estimated), 0.9 with scheduled re-estimation otherwise, a 10 % margin for the growth of `L`.

### E07 — tolerance ceiling

Removing the ceiling `τ ≤ τ₀` of Alg. 7 changes nothing measurable: IGD produces the same
iterates (ODE 0.83–0.92 s, Laplace 0.49–0.55 s, noise), IBFGS within its path noise. The ceiling
of Alg. 7 is kept.

## Validation: `thesis` vs `recommended`

`experiments/validate.py` runs both presets for every method, problem and M ∈ {32, 64} with
`ε = 10⁻⁶` (same code, same machine, median of the repeats; figures in `docs/figures/`,
drawn by `experiments/make_figures.py`). `‖∇F‖` is the exact gradient
norm at the final point.

![speedup](figures/speedup.png)

| problem | M | method | thesis s | recommended s | speed-up | thesis ‖∇F‖ | recommended ‖∇F‖ |
|---|---|---|---|---|---|---|---|
| ODE | 32 | GD | 10.2 | 3.57 | 2.8× | 1.00e-6 | 1.00e-6 |
| ODE | 32 | IGD | 5.37 | 1.21 | 4.4× | **1.77e-6** | 1.00e-6 |
| ODE | 32 | IBFGS | 2.67 | 1.09 | 2.5× | 1.00e-6 | 1.00e-6 |
| ODE | 64 | GD | 92.5 | 20.5 | 4.5× | 1.00e-6 | 1.00e-6 |
| ODE | 64 | IGD | 48.6 | 6.96 | 7.0× | **2.12e-6** | 1.00e-6 |
| ODE | 64 | IBFGS | 115 | 3.94 | 29× | 1.00e-6 | 1.00e-6 |
| Laplace | 32 | GD | 4.35 | 2.23 | 2.0× | 9.99e-7 | 1.00e-6 |
| Laplace | 32 | IGD | 0.631 | 0.536 | 1.2× | **1.48e-6** | 9.99e-7 |
| Laplace | 32 | IBFGS | 0.210 | 0.0878 | 2.4× | 9.86e-7 | 9.64e-7 |
| Laplace | 64 | GD | 55.5 | 27.4 | 2.0× | 9.99e-7 | 9.99e-7 |
| Laplace | 64 | IGD | 5.93 | 6.12 | 0.97× (noise) | **1.34e-6** | 1.00e-6 |
| Laplace | 64 | IBFGS | 1.15 | 0.778 | 1.5× | 9.92e-7 | 9.82e-7 |

* The `recommended` preset is as fast or faster in every case (Laplace IGD at M = 64 is a tie
  within timing noise), and every one of its runs is covered by Theorem 6.9: H.8 is enforced on
  every direction, H.13 by the step, and H.12 holds at **every** iteration by construction
  (certified γ). It ends at `‖∇F‖ = 10⁻⁶` to within 4 %; the thesis IGD runs stop at
  `‖∇F‖` = 1.3–2.1·10⁻⁶ (their gradient error exceeds what H.12 allows).
* The thesis IBFGS run on Laplace uses `t = 0.0267 ≈ 1.44/L` with `c1' = 10⁻³`, about 700 times
  the step H.13 admits for that `c1'`. With the calibrated controller the theory-consistent preset
  lost this case by 2.5–3×; with certified γ and `c1' = 0.2, ζ = 0.1` it wins by 1.5–2.4×.
  Exact error constants let ζ be large without risk, and a large ζ makes the solves cheap.
* The largest gain, 29× on ODE IBFGS at M = 64, is spent at the end of the thesis run: below
  `‖∇̄F̃‖ ≈ 10⁻⁵` its gradient norm stalls and climbs again before it converges, and that
  stretch takes most of its 115 s (see `figures/convergence_M64.png`).
* `figures/h12.png` checks H.12 at every iteration with the exact gradient: at the same ζ the
  calibrated controller exceeds it in 3.9 % (Laplace IGD, by up to 38×), 1.7 % (Laplace IBFGS,
  16×) and 0.03 % (ODE IGD, 1.1×) of the iterations; the certified controller never does.

### Relaxation factors (`simopt_omega_check`)

**ODE, eq. (2.48).** For the tridiagonal Toeplitz matrix of `z0 y'' + z1 y' + z2 y` (sub-, main and
super-diagonal `a, b, c`) the Jacobi spectral radius is `ρ_J = 2√(ac) cos(π/(M+1))/|b|` and the
matrix is consistently ordered, so `ω = 2/(1 + √(1 − ρ_J²))` is Young's optimum (with `ac < 0`
the Jacobi eigenvalues are imaginary and the same expression gives `2/(1 + √(1 + |ρ_J|²)) < 1`,
again optimal). Brute force over ω (step 5·10⁻⁴, cold start to a 10⁻¹⁰ relative residual) puts
the minimum 0.0003–0.0018 above the formula for three z and M = 32–256; at the formula SOR needs
1–10 % more iterations, the transient of the 2×2 Jordan block that SOR has at exactly the optimal
ω (error ~ n ρⁿ). The effect is a finite-n one and depends on the tolerance; the warm-started
solves of the inexact methods take 1–14 SOR iterations, so (2.48) is kept as is.

**Laplace adjoint preconditioner.** One forward block-SOR sweep with column blocks
`T = tridiag(1, −4, 1)`. Block Jacobi has spectral radius `ρ = cos(πh)/(2 − cos(πh))`,
`h = 1/(M+1)`, the matrix is block consistently ordered, and Young's formula gives
`ω = 2/(1 + √(1 − ρ²))` (1.7637, 1.8722, 1.9334 at M = 32, 64, 128). The fit of the original code
approximates it (1.7620, 1.8704, 1.9420) and drifts with M. GMRES(6), cold, tol 10⁻⁸:

| M | closed form | legacy fit | fastest in the sweep (step 0.02) |
|---|---|---|---|
| 32 | 96 it, 1.01 ms | 96 it, 1.05 ms | the closed form |
| 64 | 180 it, 8.0 ms | 198 it, 9.0 ms | ω = 1.88: 186 it, 8.0 ms |
| 128 | 390 it, 70.8 ms | 432 it, 79.2 ms | the closed form |

In a full GD run (Laplace, M = 64) the adjoint takes 6 % fewer GMRES iterations than with the
fit. The closed form is the default; the thesis preset keeps the fit.

### E05c — curvature test with inexact gradients

`y = ∇̄F̃_{k+1} − ∇̄F̃_k` carries the gradient errors; under H.12 they can change `sᵀy` by at most
`‖s‖ ζ/(1 − ζ)(‖∇̄F̃_k‖ + ‖∇̄F̃_{k+1}‖)`. The noise-aware test (update only if `sᵀy` exceeds κ times
that bound) is never better than the plain one (`sᵀy > √ε_mach ‖s‖‖y‖`, which keeps H positive
definite), seconds:

| test | ODE 32 | Laplace 32 | ODE 64 | Laplace 64 |
|---|---|---|---|---|
| plain | **0.49** | **0.42** | **3.86** | **4.99** |
| noise-aware κ = 0.5 | 2.14 | 1.10 | 10.1 | 8.96 |
| noise-aware κ = 1 | 2.25 | 1.01 | 11.2 | 9.79 |
| noise-aware κ = 2 | 2.18 | 0.93 | 8.98 | 13.1 |

The worst-case bound rejects almost every pair (H stays ≈ I, no H.8 fallbacks left: the method
degenerates to IGD). The actual error in `y` is much smaller than the bound: consecutive gradients
come from warm-started solves at nearby points, so their errors are strongly correlated and mostly
cancel in the difference. Convergence does not depend on the quality of H (H.8 is enforced on
every direction), only speed does, and the plain test is kept.

### E08 — the remaining free constants

One block at a time around the preset, M ∈ {32, 64}, IGD and IBFGS on both problems (seconds;
geometric mean over the 8 cases). IBFGS paths vary by ±30 % between neighbouring settings
(another skipped update changes the whole path), so only differences beyond that count.

* **ARTEA reduction factors ρ_R, ρ_ψ** (Alg. 7, lines 7 and 15). Geometric mean 1.50–1.80 s over
  the 3×3 grid {0.1, 0.3, 0.6}², with no trend: a reduction (a retry) happens in fewer than
  0.15 % of the iterations, because the initial tolerances `τ = ½ γ ‖∇̄F̃_{k−1}‖` already pass the
  tests. The values of Sec. 7.1 (0.5, 0.1) are kept.
* **H.8 length rule** (IBFGS): `normalize` (‖s‖ = c2'‖∇̄F̃‖) 1.41 s, `clip` (‖s‖ ≤ c2'‖∇̄F̃‖) 1.29 s,
  case by case within the path noise (ODE M=32 favours clip by 2×, Laplace M=64 normalize by
  1.3×). `normalize` is kept: it is the thesis rule and makes `t` the actual step length.
* **n_α**, the number of AF1 parameters (Laplace state): 3–8 within 10 % (geometric mean
  2.57–2.85 s over GD, IGD, IBFGS); n_α = 5, the thesis value, is the best and is kept.
* **Calibrated-γ internals** (feedback target 0.25–0.9, margin on D 1–4, cost split measured or
  equal). Timings move by up to 1.5× (geometric mean 1.47–2.30 s), but every setting violates H.12:
  with `output.check_h12_every = 1`, up to 10–33 % of the checked iterations of a Laplace run have
  `‖∇̄F̃ − ∇F‖ > ζ‖∇F‖` (at the preset's own settings: 2–23 %), with peaks of 2–250 ζ, mostly at
  k = 0 and in the first ~100 iterations; the ODE stays at ≤ 2 % (9 % at feedback target 0.9),
  peaks ≤ 3 ζ. The calibrated controller only *estimates* `D_R`, `D_ψ`, so no
  tuning of it can make H.12 hold at every iteration. This led to the certified controller below.

### Certified γ — H.12 by construction (E09, E09b, E09c)

ARTEA's condition `γ1 ≤ ζ/(2D_R)`, `γ2 ≤ ζ/(2D_ψ)` (Sec. 4.1) needs constants with
`‖∇̄F̃ − ∇F‖ ≤ D_R‖R‖ + D_ψ‖r_ψ‖` for **every** pair of residuals. `oracle.gamma.type = "certified"`
computes them from the discrete equations instead of estimating them (`Problem::errorConstants`):

* **Laplace.** `u(z) = A⁻¹ B z` with `A` independent of `z`: F is quadratic, and with the residuals
  `R` (state) and `r` (adjoint, interior rows; they decouple into `L ψ = b` with `L` the 5-point
  Laplacian), the gradient error is exactly `e = H R − G r` with `G = Wᵀ E L⁻¹` and
  `H = 2h² G SᵀS L⁻¹`. The sharp constants `D_ψ = ‖G‖₂`, `D_R = ‖H‖₂` are computed once
  (fast sine-transform solver, 2·n_z solves and an n_z×n_z eigenproblem; milliseconds).
* **ODE.** `A(z) = T(a, b, c)` depends on `z` and the gradient is bilinear in `(u, ψ)`:
  `e = H R + G r + Q₀(δu) δψ`, with `G`, `H` built from 2·8 tridiagonal solves at `z` (LU with
  partial pivoting, since `A(z)` need not be diagonally dominant away from `z0`). The quadratic
  remainder is bounded by `(β₂² + β₁² + α²)^½ α ‖R‖ (2α‖R‖ + ‖r‖)` with `α = ‖A⁻¹‖₂`,
  `β₂ = ‖D₂A⁻¹‖₂`, `β₁ = ‖D₁A⁻¹‖₂`, all bounded from above via `min(‖B‖_F, (‖B‖₁‖B‖_∞)^½)` on the
  full inverse (M solves). The remainder needs a bound of `‖∇̄F̃_k‖`; the controller uses
  `2 max(‖∇̄F̃_{k−1}‖, ‖∇F(z_c)‖)` and counts the iterations where it fails (none in any run).
* **ODE, between recomputations.** Recomputing at every iterate costs ~65 µs at M = 32, against
  ~0.8 µs for a warm-started IGD iteration (the runs take ~10⁶ iterations), so it made the run
  100× slower. Instead the constants are computed at an anchor `z_c` together with a few norms
  there, and at later `z` the problem returns rigorous upper bounds from perturbation theory
  (`ErrorConstants::near`, O(1) work): with `δ = |δa| + |δb| + |δc| ≥ ‖A(z) − A(z_c)‖₂` and
  `κ = 1/(1 − αδ)`, `‖B A(z)⁻¹‖ ≤ κ ‖B A(z_c)⁻¹‖`, which bounds the changes of `u`, `ψ`, `G` and `H`
  (`D_ψ(z) ≤ ‖G_c‖ + ‖δG‖_F`, `D_R(z) ≤ ‖H_c‖ + ‖δH‖_F`). A new anchor is taken when the bounds
  exceed the anchor's constants by `max_inflation`. Bounding `D₂ δu` by `‖D₂A⁻¹‖ ≈ 1/z₀` rather than
  `‖D₂‖ ‖A⁻¹‖ ≈ 4/(h² z₀ π²)` matters: the first version of the bounds inflated by 38 % for a move
  of 10⁻⁵, the final one by 0.3 % (unit test: bounds ≥ exact constants and ≥ the actual error of
  arbitrary solves at perturbed points).

With `ẑ = ζ/(1 + ζ)` and a split `w` of the error budget between the equations (by solver cost,
see *Cost split* below), the controller sets `γ1 = ẑ w/D_R`, `γ2 = ẑ (1 − w)/D_ψ` (for the ODE scaled down so that
the quadratic term fits in the same budget). ARTEA's acceptance tests then give
`‖e‖ ≤ ẑ ‖∇̄F̃‖ ≤ ẑ (‖∇F‖ + ‖e‖)`, i.e. `‖e‖ ≤ ζ ‖∇F‖`: **H.12 holds at every certified iteration,
not on average.** The unit tests check this along 300–400 iterations of descent on both problems
and check the constants against the error of arbitrary warm and cold solves.

The step uses the same ζ = `zeta_safety · c1'/c2'`. Because H.12 is now exact, ζ can be chosen
for speed alone: a larger ζ means looser solves and a shorter step (Thm. 6.4).

**E09 (Laplace, ζ as for the calibrated controller).** Certified γ has no H.12 violation (largest
`‖e‖/(ζ‖∇F‖)` 0.03–0.09); the calibrated controller violates it in 0.4–9 % of the iterations, with
peaks of 4.5–38 ζ. Splitting the error budget by measured solve cost beats the equal split by
5–20 %.

**E09c (ODE).** With the constants recomputed at every iterate, a run took 100× longer (109 s
against 0.9 s at M = 32, IGD), almost all of it in the constants. With the perturbation bounds:
0 violations (largest ratio 0.07–0.16 ζ), 0 misses of the a-priori gradient bound, and
`max_inflation` = 0.03 / 0.1 / 0.3 gives 5.5k / 1.8k / 0.7k anchors at M = 32 (constants time
0.28 / 0.08 / 0.04 s) with the same iterates otherwise; 0.3 is the default.

**E09d — ζ (and c1') for certified γ**, seconds, M = 32 / 48 / 64 (geometric mean):

| case | setting | M=32 | M=48 | M=64 | geo. mean |
|---|---|---|---|---|---|
| ODE IGD | **ζ = 0.15** | 1.64 | 3.56 | 7.20 | **3.48** |
| | ζ = 0.1 | 1.42 | 3.59 | 8.10 | 3.45 |
| | ζ = 0.2 | 2.06 | 3.75 | 7.01 | 3.78 |
| | ζ = 0.3 | 3.34 | 5.33 | 8.41 | 5.31 |
| ODE IBFGS | **c1' = 0.8, safety 0.1** | 1.15 | 1.56 | 4.34 | **1.98** |
| | c1' = 0.4, safety 0.03 | 0.82 | 2.57 | 5.13 | 2.21 |
| | c1' = 0.4, safety 0.3 | 3.09 | 4.33 | 8.24 | 4.79 |
| Laplace IGD | **ζ = 0.3** | 0.60 | 2.45 | 6.80 | **2.16** |
| | ζ = 0.2 | 0.73 | 2.38 | 7.10 | 2.31 |
| | ζ = 0.1 | 0.67 | 3.82 | 7.93 | 2.73 |
| Laplace IBFGS | **c1' = 0.2, safety 0.5** | 0.10 | 0.33 | 0.77 | **0.30** |
| | c1' = 0.2, safety 0.7 | 0.09 | 0.34 | 0.86 | 0.29 |
| | c1' = 0.4, safety 0.3 | 0.23 | 1.71 | 1.42 | 0.82 |

The ODE prefers a small ζ (its warm-started SOR solves are cheap, the step factor of Thm. 6.4
dominates); Laplace prefers a larger one (AF1 and GMRES solves are expensive). For IBFGS on Laplace
a small c1' (wide-angle directions, close to Newton on this quadratic F) with a large ζ is best.
ODE IGD ζ = 0.1 and 0.15 tie; 0.15 is faster at M = 64.

**Cost split: work, not wall-clock time.** The split `w = a_R/(a_R + a_ψ)` needs the relative cost
of the two solves. Wall-clock seconds (`cost_split = "measured"`, used in E09–E09d) make γ, and so
every iterate, depend on the machine's timing: three runs of ODE IBFGS at M = 32 took 0.86 M, 1.14 M
and 1.35 M iterations. The default `"work"` uses the cost each kernel counts
(`SolveReport::work`): per SOR pass 12 M flops (state and adjoint run the same kernel, so the split
is the ratio of sweeps); per AF1 iteration 21 per node; for GMRES the operator, the preconditioner,
both CGS passes and the update. The preconditioner's Thomas solve is a serial recurrence, unlike the
interleaved ADI sweeps, and is charged 15 per row instead of its 5 flops (fitted once against
wall-clock time). Runs are now reproducible bit for bit, with the same speed within the timing noise:

| case | `work` | `measured` |
|---|---|---|
| Laplace IGD 32 | w = 0.46, 0.56 s | w = 0.43, 0.60 s |
| Laplace IBFGS 32 | w = 0.23, 0.087 s | w = 0.21, 0.099 s |
| Laplace IGD 64 | w = 0.48, 7.4–7.8 s | w = 0.45, 7.1–8.1 s |
| Laplace IBFGS 64 | w = 0.16, 0.84 s | w = 0.13, 0.79 s |
| ODE IGD 32 | w = 0.62, 1.40 s | w = 0.62, 1.34 s |

The cost is flat near the optimal split, which is why a few percent in `w` does not show.

### E10 — implementation choices that leave the method unchanged

`experiments/e10_kernels.py`, `recommended` preset, median of 3 repeats with the variants
interleaved inside each repeat.

**GMRES re-orthogonalization (`problem.gmres_reorth`).** The second classical Gram-Schmidt pass
done always vs only when the first one cancelled more than `1 - 1/√2` of the norm. With restart
length 6 the second pass is almost never skippable: the adjoint solves take the same number of
GMRES iterations (up to 1 % fewer with `selective`) and the times differ by less than the spread
between repeats (0.84–1.07×). The default stays `always`, which is orthogonal to working precision
in every case.

**Instruction set of the build.** The same code compiled for the default x86-64 baseline
(`release`), for AVX2 + FMA (`x86-64-v3` preset, `-DSIMOPT_ARCH=x86-64-v3`, any x86-64 CPU from
2015 on) and for the build machine (`native`, `-march=native`, here a Tiger Lake with AVX-512):

| problem | M | method | release s | x86-64-v3 s | speed-up | native s | speed-up |
|---|---|---|---|---|---|---|---|
| ODE | 32 | GD | 4.21 | 2.88 | 1.46× | 3.18 | 1.33× |
| ODE | 32 | IGD | 1.50 | 1.24 | 1.20× | 1.25 | 1.20× |
| ODE | 32 | IBFGS | 1.45 | 1.03 | 1.41× | 1.05 | 1.39× |
| ODE | 64 | GD | 21.8 | 15.0 | 1.46× | 15.3 | 1.43× |
| ODE | 64 | IGD | 7.46 | 5.58 | 1.34× | 5.86 | 1.27× |
| ODE | 64 | IBFGS | 4.07 | 2.90 | 1.40× | 3.00 | 1.36× |
| Laplace | 32 | GD | 2.37 | 1.90 | 1.25× | 1.78 | 1.33× |
| Laplace | 32 | IGD | 0.653 | 0.478 | 1.37× | 0.427 | 1.53× |
| Laplace | 32 | IBFGS | 0.0843 | 0.0684 | 1.23× | 0.0634 | 1.33× |
| Laplace | 64 | GD | 29.2 | 20.5 | 1.43× | 20.3 | 1.44× |
| Laplace | 64 | IGD | 6.44 | 5.61 | 1.15× | 5.25 | 1.23× |
| Laplace | 64 | IBFGS | 0.888 | 0.648 | 1.37× | 0.612 | 1.45× |

The gain comes from AVX2 and fused multiply-add; AVX-512 adds little (only the Laplace solves with
GMRES gain a few percent more). The iterates are the same except where FMA rounds differently: ODE
IBFGS takes 0.6 % fewer (M = 32) or 0.1 % more (M = 64) iterations. The `release` preset stays on the
baseline so that it builds anywhere, ARM included; on x86-64 use `x86-64-v3` for binaries that run
on other machines and `native` for local studies. The validation table above was measured with
`release`.


### E11 — exact gradients by a direct solver

`experiments/e11_exact_vs_inexact.py`, `recommended` preset, the fastest of 3 repeats (one for runs
over 20 s), stop at the gradient tolerance of each problem, 600 s limit. The same direction (IBFGS /
BFGS or IGD / GD) and stopping rule with four gradients:

- **inexact**: ARTEA with certified γ;
- **iterative**: the exact gradient of the thesis, from the same solvers at the fixed tolerance
  `τ_R = τ_ψ` = ARTEA's floor;
- **direct**: `oracle.type = "direct"`, one direct state solve and one direct adjoint solve per
  iterate;
- **direct, same step**: direct, with the ζ of the inexact run in the theory step.

The theory step `t = factor(ζ)/L` grows as ζ → 0. An exact oracle therefore takes longer steps than
the inexact one, which changes the path, so the last variant isolates the cost of the gradients.

The direct solvers (`Problem::solveExact`) are:

- the thesis ODE, conductivity, reaction and ODE with 3 experiments: tridiagonal LU, refactored at
  every z because the matrix depends on it;
- beam: Thomas;
- heat source and plume: banded LU, factorized once because the matrix does not depend on z;
- Laplace: the fast sine transform.

Time in seconds, with iterations in parentheses:

| case | inexact | iterative | direct | direct, same step | best direct / inexact |
|---|---:|---:|---:|---:|---:|
| ODE M=32 BFGS | 1.10 (1.19e6) | 6.35 (1.78e6) | 2.11 (1.89e6) | 3.52 (3.17e6) | 1.93 |
| ODE M=32 GD | 1.22 (2.15e6) | 3.54 (1.00e6) | 1.02 (1.00e6) | 2.08 (2.15e6) | 0.83 |
| ODE M=64 BFGS | 3.63 (6.23e5) | 29.5 (2.00e6) | 4.26 (2.11e6) | 6.55 (3.25e6) | 1.17 |
| ODE M=64 GD | 6.59 (2.90e6) | 19.5 (1.35e6) | 2.51 (1.35e6) | 5.41 (2.90e6) | 0.38 |
| Laplace M=32 BFGS | 0.085 (478) | 1.94 (3671) | 0.180 (3671) | 0.033 (474) | 0.39 |
| Laplace M=32 GD | 0.527 (16550) | 2.16 (3356) | 0.170 (3356) | 0.768 (16554) | 0.32 |
| Laplace M=64 BFGS | 0.755 (467) | 17.2 (4769) | 1.69 (4769) | 0.235 (466) | 0.31 |
| Laplace M=64 GD | 6.09 (29263) | 29.2 (5936) | 1.79 (5936) | 8.57 (29265) | 0.29 |
| beam | 1.40 (27292) | 6.68 (12597) | 0.040 (12597) | 0.063 (27267) | 0.029 |
| heat source | 46.3 (8117) | 600, limit (25725) | 96.2 (104779) | 8.18 (8117) | 0.18 |
| plume | 0.461 (143) | 55.6 (90) | 0.146 (90) | 0.168 (144) | 0.32 |
| conductivity | 0.873 (32637) | 5.16 (13174) | 0.039 (13142) | 0.086 (30513) | 0.045 |
| reaction | 1.01 (14994) | 2.21 (6476) | 0.074 (6476) | 0.121 (15105) | 0.074 |
| ODE, 3 experiments | 2.83 (23058) | 13.8 (8937) | 0.270 (8937) | 0.530 (23060) | 0.095 |

- **Against the thesis's exact baseline**, the inexact method is 2.2× to 121× faster. This is the
  comparison the thesis makes: the case where factorizing is not possible.
- **Against a direct solver**, the exact gradient wins in 12 of 14 cases:
  - 3–35× on the gallery;
  - 2.6–3.4× on Laplace;
  - 1.2–2.6× on the thesis ODE with GD.
- **On the thesis ODE with BFGS the inexact method stays ahead**: 1.9× at M = 32, 1.2× at M = 64.
  - The cost per iterate is not the reason. At M = 32 a direct iterate costs 1.1 µs against
    0.9 µs inexact; at M = 64 it costs 2.0 µs against 5.8 µs.
  - The path is. On this objective (condition number 3.5·10¹¹), BFGS with exact gradients needs
    1.6–5.2× more iterations.
- **The step rule matters as much as the oracle.** For the heat source the exact theory step
  needs 13× more iterations than the inexact one (IBFGS rejects most of its directions). With the
  inexact run's ζ, the direct oracle follows the same 8117 iterations in 8.2 s instead of 46 s.

A direct iterate here costs from a few µs (1-D) to about 1 ms (heat source, 63² unknowns), because
the systems are small (at most about 4·10³ unknowns) and tridiagonal, banded or diagonalizable by
sine transforms. The case for the inexact methods is a
state equation that cannot be factorized at an acceptable cost: 3-D, large, or available only as
a matrix-free operator. There the thesis's comparison is the right one.

### E12 — noisy data and regularization

`experiments/e12_noisy_data.py`, the gallery configurations (IBFGS, certified γ), 600 s limit. The
data get Gaussian noise of relative level σ, `d^δ = d + σ·max|d|·ε` with ε ~ N(0, I) from a
portable generator (`data.noise`, `data.seed`), and δ = ‖d^δ − d‖₂ is the realized noise norm.
Four ways to solve, all with τ = 1.1:

- **none**: minimize the misfit to the gradient tolerance;
- **early**: stop at the first iterate with ‖P u(z_k) − d^δ‖₂ ≤ τδ (`stop.discrepancy`);
- **Tikhonov, L = I**: F̃_α(z) = F̃(z) + α‖z − z₀‖₂², α by Morozov: the largest of 1, 1/2, 1/4, …
  whose minimizer satisfies the same inequality, each minimization started from the previous one
  (`regularization.alpha = "discrepancy"`);
- **Tikhonov, L = D**: the same with first differences, α‖D(z − z₀)‖₂².

Error is ‖z − z_true‖₂ / ‖z_true‖₂.

**The gallery at σ = 1 %**, one noise sample (seed 1), error with iterations in parentheses:

| problem | none | early | Tikhonov I | Tikhonov D |
|---|---:|---:|---:|---:|
| beam | 0.182 (30023) | 0.182 (229) | 0.178 (3302) | 0.174 (3834) |
| heat source | 0.00396 (8044) | 0.0339 (298) | 0.0313 (5000) | 0.0248 (5084) |
| plume | 0.00975 (143) | 0.0168 (21) | 0.00927 (123) | 0.0146 (138) |
| conductivity (5 nodes) | 0.423 (45798) | 0.294 (484) | 0.174 (4882) | 0.110 (7991) |
| reaction | 0.0838 (15310) | 0.155 (78) | 0.0651 (3648) | 0.224 (3796) |
| ODE, 3 experiments | 0.0471 (22966) | 0.172 (327) | 0.113 (4510) | 0.113 (5038) |

These problems are designed to be identifiable: few parameters, enough data. The noise moves the
unregularized minimizer only a little, and a penalty toward z₀ adds bias. The 5-node conductivity
is the exception (42 % → 11 %).

**An ill-posed problem**: the conductivity with log k on 9 hat nodes,
z_true,j = 0.6 sin(2πj/8) e^(−j/8) + 0.2 cos(πj/8), started from z = 0. Median error over 10 noise
samples per level:

| σ | none | early | Tikhonov I | Tikhonov D |
|---:|---:|---:|---:|---:|
| 0.1 % | 0.0517 | 0.0945 | 0.0713 | 0.0665 |
| 0.25 % | 0.131 | 0.147 | 0.119 | 0.133 |
| 0.5 % | 0.265 | 0.188 | 0.163 | 0.202 |
| 1 % | 0.537 | 0.226 | 0.211 | 0.255 |
| 2 % | 1.10 | 0.281 | 0.275 | 0.350 |
| 5 % | 3.48 | 0.442 | 0.394 | 0.443 |

Median iterations, and median Morozov α (I / D):

| σ | none | early | Tikhonov I | Tikhonov D | α (I / D) |
|---:|---:|---:|---:|---:|---:|
| 0.1 % | 87290 | 828 | 15977 | 14081 | 4.9e-4 / 2.4e-4 |
| 0.25 % | 83188 | 297 | 5381 | 5575 | 1.5e-3 / 9.8e-4 |
| 0.5 % | 80746 | 115 | 2533 | 2586 | 3.9e-3 / 3.9e-3 |
| 1 % | 80819 | 81 | 1491 | 1327 | 7.8e-3 / 7.8e-3 |
| 2 % | 83369 | 58 | 852 | 484 | 0.016 / 0.031 |
| 5 % | 7.4e6 | 27 | 359 | 350 | 0.031 / 0.25 |

- **The unregularized error grows linearly with σ**, with an amplification of about 50–70. At
  σ = 5 % five of the ten unregularized runs do not converge (four reach the iteration limit, one
  the time limit).
- **Every strategy that stops at the noise level holds the error near 20–25 % at σ = 1 %**, and below
  45 % at σ = 5 %. Tikhonov with L = I is the most accurate in this test; L = D penalizes the
  oscillation of a z_true that itself oscillates.
- **Below σ ≈ 0.25 % the regularized solutions are worse.** The noise is too small to matter, and
  stopping early or penalizing pulls z toward z₀.
- **Early stopping is the cheapest by far**: 27–828 iterations, against about 8·10⁴ unregularized.
  The Tikhonov counts are those of the final minimization. The α path adds 3–13 more minimizations, each warm
  started from the previous minimizer.
- **Morozov's α is close to the best α.** Along the path of one sample at σ = 1 % (α = 2⁻ʲ, j = 0…24,
  the right panels of `docs/figures/noisy_data.png`), it picks α = 0.0078 for both operators. The
  smallest error is at α = 0.0039 for L = I (error 0.216 against 0.223 at Morozov's α) and at
  α = 0.0020 for L = D (0.207 against 0.252).

### E13 — the 3-D problem

`experiments/e13_leaks_3d.py`, the gallery problem `leaks` (two leaks in a 3-D wind, 2N³ unknowns,
matrix-free). The comparison with a sparse direct solver is in
[RESULTS.md](RESULTS.md#a-3-d-problem). Its preset differs from the generic one in three values:

- **Floors** `floor_R = 1e-15`, `floor_psi = 1e-14` (generic: 1e-9). The rows are flux balances of cells of
  volume N⁻³, so residuals are small numbers: the state residual can reach 1.4·10⁻¹⁶. At N = 48 a
  gradient of 10⁻⁷ needs a state residual of 5·10⁻¹⁵ to be certified.
- **ζ** `zeta_safety = 0.05` (generic: 0.2), seconds to `‖∇̄F̃‖ ≤ 10⁻⁶` with iterations in parentheses:

| safety | N = 16 | N = 24 | N = 32 |
|---|---:|---:|---:|
| 0.01 | 2.2 (560) | 15.2 (1049) | 44.9 (906) |
| 0.02 | 1.9 (582) | 15.1 (1140) | 42.9 (921) |
| 0.05 | 2.6 (890) | 15.0 (1104) | 45.9 (1008) |
| 0.1 | 3.3 (1078) | 15.9 (1391) | 50.0 (1282) |
| 0.2 | 3.2 (1337) | 24.4 (2183) | 34.6 (842) |
| 0.4 | 7.1 (3650) | 48.3 (5998) | 122.7 (4277) |

  From 0.01 to 0.1 the times stay within a factor of 1.8 and no value wins at every N: a tighter
  solve costs a few more GMRES iterations, a smaller ζ allows a longer step, and the BFGS path
  changes with both (at N = 32, 0.2 happens to be the fastest). 0.05 is the middle of that range;
  0.4 is clearly too large.
