# Results

What SimOpt was measured to do, and where it does not pay off. Every number comes from a script in
[`experiments/`](../experiments); the studies behind the default parameters are in
[PARAMETERS.md](PARAMETERS.md).

| Section | Question |
|---|---|
| [Validation](#validation) | How much faster than the settings of the thesis? |
| [H.12 at every iteration](#h12-at-every-iteration) | Does the certificate hold? |
| [Exact gradients by a direct solver](#exact-gradients-by-a-direct-solver) | When is an inexact gradient *not* worth it? |
| [A 3-D problem](#a-3-d-problem) | And when is it? |
| [Noisy data and regularization](#noisy-data-and-regularization) | What about real data? |

## Validation

The `thesis` preset reproduces the settings of the thesis (Sec. 7.1). The `recommended` preset
keeps every method and sets the free parameters to the values chosen by the studies. Both stop at
$`\left\|\overline{\nabla}\widetilde{F}(\mathbf{z}_k)\right\|_2 \le 10^{-6}`$, and every run
records the exact gradient norm at its final point.

<p align="center">
<img src="figures/speedup.png" alt="Wall time to convergence, thesis vs recommended, 12 cases" width="88%">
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
<img src="figures/convergence_M64.png" alt="Gradient norm vs wall time, M = 64, every problem and method" width="100%">
</p>

</details>

## H.12 at every iteration

Each panel plots the H.12 ratio at every iteration,
$`\left\|\overline{\nabla}\widetilde{F}(\mathbf{z}_k) - \nabla\widetilde{F}(\mathbf{z}_k)\right\|_2 \big/ \bigl(\zeta \left\|\nabla\widetilde{F}(\mathbf{z}_k)\right\|_2\bigr)`$.
The exact gradient $`\nabla\widetilde{F}(\mathbf{z}_k)`$ comes from the problem's direct solver
(LU or the sine transform), whose correctness the Taylor test checks.

- **Calibrated γ** (probes plus error feedback) meets H.12 on average but not at every iteration.
  - Thesis problems: it violates H.12 in up to 4 % of the iterations, by up to 38×.
  - Gallery: up to 29 % of the iterations (beam).
- **Certified γ** never violates H.12, on all eight problems.

<p align="center">
<img src="figures/h12.png" alt="H.12 ratio at every iteration, calibrated vs certified gamma, thesis problems" width="100%">
<img src="figures/h12_gallery.png" alt="H.12 ratio at every iteration, calibrated vs certified gamma, the six gallery problems" width="100%">
</p>

<details>
<summary><b>Inside a run</b>: tolerances, residuals, cost and the optimized state</summary>

<table>
<tr>
<td width="50%"><img src="figures/artea_ode_ibfgs_M32.png" alt="ARTEA tolerances, residuals and gammas, ODE IBFGS"></td>
<td width="50%"><img src="figures/cost_M64.png" alt="Share of the wall time per component, M = 64"><br><br>
<img src="figures/solution_laplace.png" alt="Optimized Laplace state with the measured nodes"></td>
</tr>
<tr>
<td><sub>Requested tolerances, attained residuals and the certified γ along an IBFGS run.</sub></td>
<td><sub>Where the time goes, and the optimized Laplace state with each measured node filled with its measured value.</sub></td>
</tr>
</table>

</details>

## Exact gradients by a direct solver

The thesis compares the inexact methods with exact gradients obtained from the same iterative
solvers at a fixed tight tolerance, the situation of a problem too large to factorize. When the
state matrix *can* be factorized, the exact gradient
$`\nabla\widetilde{F}(\mathbf{z}_k)`$ costs one direct state solve and one direct adjoint solve per
iterate. [E11](../experiments/e11_exact_vs_inexact.py) runs the same direction and stopping rule with
three oracles: ARTEA with certified γ, the thesis's fixed-tolerance exact gradient, and the
problem's direct solver (`oracle.type = "direct"`). Because the theory step depends on ζ, each exact
oracle also runs with the inexact run's steps.

<p align="center">
<img src="figures/e11_times.png" alt="Wall time to convergence: inexact, exact by iterative solvers, exact by a direct solver" width="88%">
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
[PARAMETERS.md](PARAMETERS.md#e11--exact-gradients-by-a-direct-solver).

## A 3-D problem

The problems above are small enough to factorize. [`leaks`](../examples/gallery/leaks.hpp), two gas
leaks in a 3-D wind, is not built that way: 2N³ unknowns, a non-symmetric operator that is never
assembled, and a certificate that needs no factorization either
([how](https://humbertogimenesmacedo.github.io/sim-opt/gallery.html#leaks)).
[E13](../experiments/e13_leaks_3d.py) compares three ways to get the gradient, iterations in
parentheses:

| N | unknowns | inexact (s) | fixed tolerance (s) | direct (s) | memory, inexact | memory, direct |
|---:|---:|---:|---:|---:|---:|---:|
| 16 | 8,192 | 2.2 (890) | 2.0 (397) | **1.8** (397) | 0.9 MB | 16 MB |
| 24 | 27,648 | **14.3** (1104) | 24.9 (1064) | 16.7 (1064) | 2.9 MB | 74 MB |
| 32 | 65,536 | **44** (1008) | 57 (759) | 55 (759) | 6.8 MB | 259 MB |
| 48 | 221,184 | **293** (1082) | 384 (815) | 318 (815) | 23 MB | 1.3 GB |

<p align="center">
<img src="figures/e13_leaks_3d.png" alt="Time to convergence and memory against the number of unknowns: inexact, fixed tolerance and direct" width="100%">
</p>

- **In time the inexact method draws level with a good sparse direct solver**, and is slightly ahead
  from 3·10⁴ unknowns on (by 8–25 %). This is not a large win, and the problem favours the direct
  solver: the matrix does not depend on z, so one factorization serves the whole run. If z entered
  the operator, each iterate would cost a new one, 8.5 s at N = 48 against 0.27 s for an inexact
  iterate.
- **In memory there is no contest**: 18 times less at N = 16 and 56 times less at N = 48, and the gap
  widens with N.
- **Against the same GMRES at fixed tight tolerances** (10⁻¹⁴, 10⁻¹³), the baseline of the thesis, it is 1.3–1.7×
  faster from N = 24 on, although exact gradients take longer steps and fewer iterations.

<sub>Recommended options to ‖g̃‖ < 10⁻⁶, H.12 certified at every iteration. Direct: MKL PARDISO with nested
dissection, one factorization. The fixed-tolerance and direct times are a measured cost per iterate
times the iterations of exact gradients. One thread, Intel Xeon (cloud, 2 cores), GCC 14, x86-64-v3.</sub>

## Noisy data and regularization

Real data carry noise. [E12](../experiments/e12_noisy_data.py) adds Gaussian noise of relative level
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
<img src="figures/noisy_data.png" alt="Error vs noise level for four strategies; data residual and error along the Tikhonov alpha path" width="100%">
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
[PARAMETERS.md](PARAMETERS.md#e12--noisy-data-and-regularization).

<details>
<summary><b>Parameter studies</b>: how the <code>recommended</code> values were chosen</summary>

<p align="center">
<img src="figures/study_e09d_igd.png" alt="Wall time vs zeta safety for IGD" width="100%">
<img src="figures/study_e09d_ibfgs.png" alt="Wall time vs zeta safety and c1' for IBFGS" width="100%">
</p>

Seventeen studies (initial guesses, GMRES restart and preconditioner, ζ, c₁′, curvature policy,
H₀ scaling, step fraction θ, tolerance ceiling, cost split, certified γ, kernels and builds) are
scripted in [`experiments/`](../experiments) and documented, with their tables, in
[`docs/PARAMETERS.md`](PARAMETERS.md).

</details>
