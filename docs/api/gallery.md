# Gallery of inverse problems {#gallery}

[TOC]

Seven stationary inverse problems beyond the two of the thesis (one of them the thesis ODE made
identifiable), each a plain type satisfying
simopt::ReducedProblem (`examples/gallery`, header-only), with its own solver, adjoint and
data generated from known parameters \f$\mathbf{z}_{\mathrm{true}}\f$. The command-line program
knows them as problem types:

```sh
simopt problems                                   # ode, laplace, beam, heat_source, plume, conductivity, reaction, ode_experiments, leaks
simopt run configs/gallery/beam.json
simopt run - --set problem.type=plume --set problem.N=63
```

All state equations are **linear in the state** \f$\mathbf{u}\f$, the setting of the thesis: the
design enters the right-hand side (beam, heat source, plume, leaks) or the operator (conductivity,
reaction) or both (the ODE), never as a nonlinearity in \f$\mathbf{u}\f$. Every misfit is
\f$\widetilde{F}(\mathbf{z}) = F(\mathbf{z}, \mathbf{u}(\mathbf{z})) = \sum_s \big((u(x_s; \mathbf{z}) - d_s)/d_{\max}\big)^2\f$ over the sensors. Every problem provides exact or rigorous error constants and uses the certified
\f$\gamma\f$ (H.12 at every iteration). All but the 3-D one have a direct solver (`solveExact`) for exact
reference gradients: the H.12 checks of the tests compare with the gradient from a factorization, not from
tighter iterative solves.

\image html h12_gallery.png "H.12 ratio at every iteration of each gallery run, against the exact gradient of the direct solver: certified gamma never exceeds 1, calibrated gamma does in up to 29 % of the iterations." width=100%

## Getting z to z_true

With noise-free data, \f$\mathbf{z}_{\mathrm{true}}\f$ is a minimizer, and the run should end close
to it. Near the solution the error is about \f$\|\nabla\widetilde{F}\|/\lambda_{\min}(\nabla^2 F)\f$, so three
things decide how close (and how fast):

1. **Where z sits in the equation.** When the state depends *linearly* on the design, \f$\widetilde{F}\f$ is a
   convex quadratic: its minimizer is unique, its Hessian is constant (the theory step uses the exact
   \f$L\f$) and no other minima exist. The beam uses the flexibility \f$1/EI\f$ instead of the
   stiffness, the plume the emission rates. The method is unconstrained, so a coefficient that must
   stay positive inside the operator is parametrized by its logarithm: the conductivity problem
   would be quadratic in the resistivity \f$1/k\f$, but the iterates leave \f$1/k > 0\f$ on the way
   and the solves fail; \f$\log k\f$ keeps the operator definite for every \f$\mathbf{z}\f$.
2. **Which basis, how many parameters.** Every direction of \f$\mathbf{z}\f$ must be seen by the
   sensors (identifiability), and the condition number of \f$\nabla^2 F\f$ grows with the number of
   parameters when the data are integrals of the unknown (beam: twice; conductivity: once). The
   heat source is parametrized by its total power, not its peak value: (peak, width) is a nearly
   flat valley of \f$\widetilde{F}\f$, (power, width) is not. A Vandermonde-type basis (monomials) is the
   example to avoid: its columns are nearly collinear and so are the directions of \f$\widetilde{F}\f$.
3. **A stopping test the oracle can honour.** \f$\|\widetilde{\mathbf g}_k\| < 10^{-9}\f$, with ARTEA
   floors low enough not to limit the gradient's accuracy (\f$10^{-12}\f$) but about ten times
   above the rounding level of the residual (\f$10^{-11}\f$ for the heat source, whose residual
   cannot go below \f$4\cdot 10^{-12}\f$ at \f$N = 63\f$): a floor under the rounding level makes
   every solve stagnate (`configs/gallery/*.json`).

| Problem | Unknown | \f$\widetilde{F}\f$ | Solver | \f$\gamma\f$ | cond(\f$\nabla^2\widetilde{F}\f$) | \f$\max|z - z_{\mathrm{true}}|\f$ |
|---|---|---|---|---|---:|---:|
| `beam` | flexibility \f$1/EI\f$ of 6 segments | quadratic | SOR | certified (exact) | \f$1.6\cdot 10^3\f$ | \f$3\cdot 10^{-7}\f$ |
| `heat_source` | power, position, width of a source | nonlinear | SOR (2-D) | certified (bound) | \f$2.6\cdot 10^2\f$ | \f$2\cdot 10^{-9}\f$ |
| `plume` | 6 emission rates | quadratic | GMRES + Gauss–Seidel | certified (exact) | \f$12\f$ | \f$2\cdot 10^{-9}\f$ |
| `conductivity` | \f$\log k(x)\f$ on 5 hats | nonlinear | Jacobi-PCG | certified (exact + bound) | \f$8.7\cdot 10^2\f$ | \f$2\cdot 10^{-7}\f$ |
| `reaction` | \f$\log c(x)\f$ on 7 hats | nonlinear | SOR | certified (exact + bound) | \f$3.9\cdot 10^2\f$ | \f$7\cdot 10^{-8}\f$ |
| `ode_experiments` | \f$a, b\f$ and a Legendre source, 3 experiments | nonlinear | SOR (thesis Alg. 1) | certified (perturbation bounds) | \f$4.0\cdot 10^2\f$ | \f$6\cdot 10^{-7}\f$ |
| `leaks` | rates and positions of 2 leaks | nonlinear | GMRES + sweep along the wind, no matrix | certified (bound) | \f$1.0\cdot 10^2\f$ | \f$7\cdot 10^{-7}\f$ |

(condition numbers at \f$\mathbf{z}_{\mathrm{true}}\f$ and errors of IBFGS from the default
starting point, on the test grids.)

## Beam: damage detection

![IBFGS recovering the flexibility of a damaged beam](beam.gif)

\f[
  -\frac{\partial^2 u}{\partial x^2}(x; \mathbf{z}) = -m(x)\,z(x),\quad u(0; \mathbf{z}) = u(1; \mathbf{z}) = 0,\qquad
  m(x) = m_0 + \tfrac12 x(1-x),\qquad z(x) = 1/EI(x) = z_j \text{ on segment } j .
\f]
The flexibility enters the source linearly: \f$\widetilde{F}\f$ is quadratic. Deflections are a double integral
of the curvature, so every extra segment multiplies the condition number (8 segments of
log-stiffness without end moments: \f$5\cdot 10^4\f$). The end moments \f$m_0\f$ make the segments
next to the supports visible in the data. Discretized, \f$\mathbf{A}\,\mathbf{u}(\mathbf{z}) = \mathbf{B}\,\mathbf{z}\f$ with
\f$\mathbf{A}\f$ and \f$\mathbf{B}\f$ constant: the constants \f$D_\psi = \|\mathbf{B}^{\top}\mathbf{A}^{-\top}\|_2\f$ and
\f$D_R = \|\mathbf{B}^{\top}\mathbf{A}^{-\top}\mathbf{P}\,\mathbf{A}^{-1}\|_2\f$ (\f$\mathbf{P}\f$ the Hessian of the misfit in
\f$\mathbf{y}\f$) are exact and computed once by Thomas.

## Heat source: locating a source in a plate

![IBFGS locating a heat source](heat_source.gif)

\f[
  -\Delta u(x, y; \mathbf{z}) = \frac{Q}{2\pi s^2}\,e^{-\frac{(x-x_0)^2 + (y-y_0)^2}{2 s^2}} \text{ in } \Omega = (0,1)^2,\quad u(\cdot\,; \mathbf{z}) = 0 \text{ on } \partial\Omega,
  \qquad \mathbf{z} = (\log Q, x_0, y_0, \log s).
\f]
Parametrized by the total power \f$Q\f$, not the peak value: far from the source the sensors see
only \f$Q\f$, so (peak, width) form a nearly flat valley (condition number \f$1.2\cdot 10^3\f$)
while (power, width) are almost decoupled (\f$2.6\cdot 10^2\f$). The error constants are bounded in
\f$O(n)\f$ through \f$\lambda_{\min}(\mathbf{A}) = 8\sin^2(\pi h/2)/h^2\f$.

## Plume: pollution sources

![IBFGS finding the sources of a plume](plume.gif)

\f[
  -\varepsilon\Delta u(x, y; \mathbf{z}) + \mathbf{w}\cdot\nabla u(x, y; \mathbf{z}) = \sum_{j=1}^{6} z_j\,G_j(x, y) \text{ in } \Omega = (0,1)^2,\quad u(\cdot\,; \mathbf{z}) = 0 \text{ on } \partial\Omega,
\f]
first-order upwind differences (a non-symmetric M-matrix), GMRES for the state and for the adjoint
(the transposed stencil). \f$\mathbf{A}\f$ and \f$\mathbf{B} = [\mathbf{G}_1 \dots \mathbf{G}_6]\f$ are constant: the exact constants are
computed once by a banded LU, and \f$\widetilde{F}\f$ is quadratic.

## Conductivity of a bar

![IBFGS recovering the conductivity of a bar](conductivity.gif)

\f[
  -\frac{\partial}{\partial x}\Big(k(x; \mathbf{z})\,\frac{\partial u}{\partial x}(x; \mathbf{z})\Big) = f \text{ in } (0,1),\quad u(0; \mathbf{z}) = 0,\quad k(1; \mathbf{z})\,\frac{\partial u}{\partial x}(1; \mathbf{z}) = q,\qquad k(x; \mathbf{z}) = \exp\Big(\sum_j z_j\phi_j(x)\Big),
\f]
\f$\phi_j\f$ piecewise-linear hats. The heat balance fixes the flux \f$k\,\partial u/\partial x = q + f(1 - x)\f$
whatever \f$k\f$ is, so \f$u(x; \mathbf{z}) = \int_0^x \big(q + f(1 - s)\big)/k(s; \mathbf{z})\,ds\f$: the data integrate \f$1/k\f$ once, and the number of hats is kept small
(7 hats: \f$2.4\cdot 10^3\f$; 5: \f$8.7\cdot 10^2\f$). \f$\log k\f$ rather than \f$1/k\f$ keeps the
operator positive definite along the whole run (see above). The design enters the operator, so the
gradient is bilinear in \f$(\mathbf{u}(\mathbf{z}), \boldsymbol\psi(\mathbf{z}))\f$: with \f$k_e = k(x_e; \mathbf{z})\f$ at the midpoint
\f$x_e\f$ of the element \f$e = (a, b)\f$,
\f$\partial\widetilde{F}/\partial z_j(\mathbf{z}) = -\sum_e k_e\,\phi_j(x_e)\,(\psi_b - \psi_a)(u_b - u_a)/h^2\f$. The error constants
are exact at every \f$\mathbf{z}\f$: \f$\partial\mathbf{A}/\partial z_j \succeq 0\f$ and \f$\sum_j \partial\mathbf{A}/\partial z_j = \mathbf{A}(\mathbf{z})\f$
(the hats are a partition of unity) bound the second-order term by \f$\|\mathbf{A}(\mathbf{z})^{-1}\|_2\f$.

## Reaction rate of a medium

![IBFGS recovering the reaction rate](reaction.gif)

\f[
  -\varepsilon\,\frac{\partial^2 u}{\partial x^2}(x; \mathbf{z}) + c(x; \mathbf{z})\,u(x; \mathbf{z}) = f \text{ in } (0,1),\quad u(0; \mathbf{z}) = u(1; \mathbf{z}) = 0,\qquad c(x; \mathbf{z}) = \exp\Big(\sum_j z_j\phi_j(x)\Big).
\f]
With small \f$\varepsilon\f$ the interior concentration is close to \f$f/c\f$: the data see \f$c\f$
locally, and 7 hats stay well conditioned. SOR with the relaxation of the Jacobi spectral radius at
the current \f$c\f$. Exact error constants at every \f$\mathbf{z}\f$, as for the conductivity
(\f$\partial\mathbf{A}/\partial z_j = \mathrm{diag}(c_i\,\phi_j(x_i)) \succeq 0\f$, summing to \f$\mathrm{diag}(c_i) \preceq \mathbf{A}(\mathbf{z})\f$).

## The ODE of the thesis, identifiable

![IBFGS recovering the operator and the source of the thesis ODE](ode_experiments.gif)

The thesis fits all coefficients of
\f$z_0 u'' + z_1 u' + z_2 u = z_3 + z_4 x + z_5 x^2\f$ (and the boundary values) to one solution,
and the run stops far from \f$\mathbf{z}_{\mathrm{ref}}\f$ even with \f$\widetilde{F}\f$ near zero. Two reasons:

- **Scale invariance.** Multiplying the equation by a constant leaves \f$u\f$ unchanged: the
  Hessian of \f$\widetilde{F}\f$ has a zero eigenvalue, and only the regularization (\f$\lambda = 10\f$) picks
  a point on that line.
- **Near-collinearity.** For a smooth \f$u\f$, the functions \f$u'', u', u, 1, x, x^2\f$ are nearly
  linearly dependent on \f$[0, 1]\f$, so very different coefficients give almost the same
  solution: cond(\f$\nabla^2\widetilde{F}\f$) \f$\approx 3.5\cdot 10^{11}\f$ with the regularization, and IBFGS
  ends at \f$z_2 = -4.17\f$ for \f$-3\f$ and \f$z_5 = 1.97\f$ for \f$5\f$.

The gallery version keeps the equation and the true values, and changes what is unknown and what
is measured:
\f[
  \frac{\partial^2 u_e}{\partial x^2}(x; \mathbf{z}) + a\,\frac{\partial u_e}{\partial x}(x; \mathbf{z}) + b\,u_e(x; \mathbf{z})
  = c_0 P_0(x) + c_1 P_1(x) + c_2 P_2(x) \text{ in } (0,1),\quad u_e(0; \mathbf{z}) = \alpha_e,\ u_e(1; \mathbf{z}) = \beta_e,
  \qquad \mathbf{z} = (a, b, c_0, c_1, c_2),
\f]
with \f$P_0 = 1\f$, \f$P_1 = 2x - 1\f$, \f$P_2 = 6x^2 - 6x + 1\f$ (shifted Legendre, orthogonal on
\f$[0,1]\f$) and three experiments \f$(\alpha_e, \beta_e) = (0,0), (1,0), (0,1)\f$, 20 sensors each.

1. The leading coefficient is fixed to 1: it only sets the scale of the equation.
2. The source is written in an orthogonal basis instead of the monomials.
3. Different boundary data excite the homogeneous solutions \f$e^{r x}\f$, \f$r^2 + a r + b = 0\f$,
   which carry \f$a\f$ and \f$b\f$ and are not polynomials.

| Experiments | cond(\f$\nabla^2\widetilde{F}\f$) | smallest eigenvalue |
|---:|---:|---:|
| 1 | \f$2.5\cdot 10^8\f$ | \f$1.0\cdot 10^{-8}\f$ |
| 2 | \f$1.3\cdot 10^3\f$ | \f$4.0\cdot 10^{-4}\f$ |
| 3 | \f$4.0\cdot 10^2\f$ | \f$1.5\cdot 10^{-3}\f$ |

With three experiments, IBFGS from \f$\mathbf{z} = 0\f$ ends within \f$10^{-6}\f$ of
\f$\mathbf{z}_{\mathrm{ref}} = (-3, -4, 19/6, 3, 5/6)\f$, where
\f$1 + x + 5x^2 = \tfrac{19}{6} P_0 + 3 P_1 + \tfrac56 P_2\f$. There are no regularization and no
constraints. Each experiment is solved by the library's SOR for the thesis' tridiagonal systems,
and the adjoint by the same SOR on the transposed system. The error constants are exact in their
linear part at every \f$\mathbf{z}\f$; the second-order term uses \f$\|\mathbf{A}(\mathbf{z})^{-1}\|_2\f$ and
\f$\|\mathbf{D}_1\mathbf{A}(\mathbf{z})^{-1}\|_2\f$ (\f$\mathbf{D}_1 = \partial\mathbf{A}/\partial a\f$, the central difference), computed at an anchor
from the full inverse and bounded around it by \f$\kappa = 1/(1 - \|\mathbf{A}_c^{-1}\|_2\,\delta)\f$,
\f$\delta = |\Delta a|/h + |\Delta b| \ge \|\mathbf{A}(\mathbf{z}) - \mathbf{A}_c\|_2\f$.

## Leaks: two sources in a 3-D wind {#leaks}

![IBFGS finding two gas leaks in a 3-D wind](leaks.gif)

\f[
  -\varepsilon\Delta u(\mathbf{x}; \mathbf{z}) + \mathbf{w}\cdot\nabla u(\mathbf{x}; \mathbf{z}) = \sum_{m=1}^{2} Q_m\,G(\mathbf{x} - \mathbf{p}_m) \text{ in } (0,2)\times(0,1)\times(0,1),
  \qquad \nabla\cdot\mathbf{w} = 0,
\f]
clean air at the inlet, free outflow, no flux through the ground, the lid and the sides. \f$G\f$ is a
Gaussian of unit mass; \f$\mathbf{z}\f$ holds \f$\log Q_m\f$ and the position \f$\mathbf{p}_m\f$ of each leak, the
latter in units (0.3 along the wind, 0.1 across) that balance the Hessian. The wind has shear, a
meander and a vortex along its axis. 40 masts carry 120 sensors.

This is the setting the inexact methods are meant for: \f$2N^3\f$ unknowns, a non-symmetric operator
that is never assembled, and no factorization, not even for the certificate. Three facts about the
upwind finite-volume operator \f$\mathbf{A}\f$ replace it:

1. **The adjoint is the wind reversed.** The discrete wind is the curl of a vector potential, so it is
   divergence-free cell by cell, and \f$\mathbf{A}^{\top}\f$ is the same stencil with
   \f$-\mathbf{w}\f$. One matrix-free kernel serves both equations; GMRES is preconditioned by a
   Gauss-Seidel sweep that follows the flow.
2. **The norms of the inverse come from a comparison principle.** \f$\mathbf{A}\f$ is an M-matrix, so
   \f$\mathbf{A}^{-1} \ge 0\f$. If \f$\mathbf{A}\mathbf{v} \ge \mathbf{1}\f$ and
   \f$\mathbf{A}^{\top}\mathbf{w} \ge \mathbf{1}\f$ (checked entry by entry), then
   \f$\|\mathbf{A}^{-1}\|_\infty \le \max\mathbf{v}\f$, \f$\|\mathbf{A}^{-1}\|_1 \le \max\mathbf{w}\f$, and
   \f$\|\mathbf{A}^{-1}\|_2 \le \sqrt{\max\mathbf{v}\,\max\mathbf{w}}\f$: rigorous, whatever the error of
   the solves that gave \f$\mathbf{v}\f$ and \f$\mathbf{w}\f$. With the sensor rows
   \f$\mathbf{C}\f$ in place of the identity it bounds \f$\|\mathbf{C}\mathbf{A}^{-1}\|_2\f$ as well, and
   \f$D_\psi = \|\mathbf{A}^{-1}\|_2\,\|\mathbf{b}'(\mathbf{z})\|_2\f$,
   \f$D_R = \tfrac{2}{d_{\max}^2}\|\mathbf{C}\mathbf{A}^{-1}\|_2^2\,\|\mathbf{b}'(\mathbf{z})\|_2\f$.
3. **\f$\|\mathbf{b}'(\mathbf{z})\|_2\f$ costs nothing.** The Gaussians are separable, so its
   \f$8\times 8\f$ Gram matrix is made of products of one-dimensional sums.

How it compares with a direct solver is study E13 in
[RESULTS.md](https://github.com/HumbertoGimenesMacedo/sim-opt/blob/main/docs/RESULTS.md#a-3-d-problem).

## Reproduce

```sh
python experiments/problem_gallery.py      # runs, docs/media/gallery/*.mp4|gif and results.md
```
