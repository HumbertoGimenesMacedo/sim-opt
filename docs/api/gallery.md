# Gallery of inverse problems {#gallery}

[TOC]

Six stationary inverse problems beyond the two of the thesis (one of them the thesis ODE made
identifiable), each a plain type satisfying
simopt::ReducedProblem (`examples/gallery`, header-only), with its own solver, adjoint and
data generated from known parameters \f$\mathbf{z}_{\mathrm{true}}\f$. The command-line program
knows them as problem types:

```sh
simopt problems                                   # ode, laplace, beam, heat_source, plume, conductivity, reaction, ode_experiments
simopt run configs/gallery/beam.json
simopt run - --set problem.type=plume --set problem.N=63
```

All state equations are **linear in the state** \f$\mathbf{u}\f$, the setting of the thesis: the
design enters the right-hand side (beam, heat source, plume) or the operator (conductivity,
reaction) or both (the ODE), never as a nonlinearity in \f$\mathbf{u}\f$. Every misfit is
\f$F(\mathbf{z}) = \sum_s \big((u(x_s) - d_s)/d_{\max}\big)^2\f$ over the sensors, and the
problems with exact or rigorous error-constant bounds use the certified \f$\gamma\f$ (H.12 at every
iteration); the others calibrate it.

## Getting z to z_true

With noise-free data, \f$\mathbf{z}_{\mathrm{true}}\f$ is a minimizer, and the run should end close
to it. Near the solution the error is about \f$\|\nabla F\|/\lambda_{\min}(\nabla^2 F)\f$, so three
things decide how close (and how fast):

1. **Where z sits in the equation.** When the state depends *linearly* on the design, \f$F\f$ is a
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
   flat valley of \f$F\f$, (power, width) is not. A Vandermonde-type basis (monomials) is the
   example to avoid: its columns are nearly collinear and so are the directions of \f$F\f$.
3. **A stopping test the oracle can honour.** \f$\|\widetilde{\mathbf g}_k\| < 10^{-9}\f$, with ARTEA
   floors low enough not to limit the gradient's accuracy (\f$10^{-12}\f$) but about ten times
   above the rounding level of the residual (\f$10^{-11}\f$ for the heat source, whose residual
   cannot go below \f$4\cdot 10^{-12}\f$ at \f$N = 63\f$): a floor under the rounding level makes
   every solve stagnate, and a calibrated \f$\gamma\f$ can then be misled
   (`configs/gallery/*.json`).

| Problem | Unknown | F | Solver | \f$\gamma\f$ | cond(\f$\nabla^2 F\f$) | \f$\max|z - z_{\mathrm{true}}|\f$ |
|---|---|---|---|---|---:|---:|
| `beam` | flexibility \f$1/EI\f$ of 6 segments | quadratic | SOR | certified (exact) | \f$1.6\cdot 10^3\f$ | \f$3\cdot 10^{-7}\f$ |
| `heat_source` | power, position, width of a source | nonlinear | SOR (2-D) | certified (bound) | \f$2.6\cdot 10^2\f$ | \f$2\cdot 10^{-9}\f$ |
| `plume` | 6 emission rates | quadratic | GMRES + Gauss–Seidel | certified (exact) | \f$12\f$ | \f$2\cdot 10^{-9}\f$ |
| `conductivity` | \f$\log k(x)\f$ on 5 hats | nonlinear | Jacobi-PCG | calibrated | \f$8.7\cdot 10^2\f$ | \f$2\cdot 10^{-7}\f$ |
| `reaction` | \f$\log c(x)\f$ on 7 hats | nonlinear | SOR | calibrated | \f$3.9\cdot 10^2\f$ | \f$7\cdot 10^{-8}\f$ |
| `ode_experiments` | \f$a, b\f$ and a Legendre source, 3 experiments | nonlinear | SOR (thesis Alg. 1) | calibrated | \f$4.0\cdot 10^2\f$ | \f$6\cdot 10^{-7}\f$ |

(condition numbers at \f$\mathbf{z}_{\mathrm{true}}\f$ and errors of IBFGS from the default
starting point, on the test grids.)

## Beam: damage detection

![IBFGS recovering the flexibility of a damaged beam](beam.gif)

\f[
  -u'' = -m(x)\,z(x),\quad u(0) = u(1) = 0,\qquad
  m(x) = m_0 + \tfrac12 x(1-x),\qquad z = 1/EI = z_j \text{ on segment } j .
\f]
The flexibility enters the source linearly: \f$F\f$ is quadratic. Deflections are a double integral
of the curvature, so every extra segment multiplies the condition number (8 segments of
log-stiffness without end moments: \f$5\cdot 10^4\f$). The end moments \f$m_0\f$ make the segments
next to the supports visible in the data. The constants \f$\|A^{-1}B\|\f$ and
\f$\|A^{-1}PA^{-1}B\|\f$ are exact and computed once by Thomas.

## Heat source: locating a source in a plate

![IBFGS locating a heat source](heat_source.gif)

\f[
  -\Delta u = \frac{Q}{2\pi s^2}\,e^{-\frac{(x-x_0)^2 + (y-y_0)^2}{2 s^2}} \text{ in } (0,1)^2,\quad u = 0 \text{ on } \partial\Omega,
  \qquad \mathbf{z} = (\log Q, x_0, y_0, \log s).
\f]
Parametrized by the total power \f$Q\f$, not the peak value: far from the source the sensors see
only \f$Q\f$, so (peak, width) form a nearly flat valley (condition number \f$1.2\cdot 10^3\f$)
while (power, width) are almost decoupled (\f$2.6\cdot 10^2\f$). The error constants are bounded in
\f$O(n)\f$ through \f$\lambda_{\min}(A) = 8\sin^2(\pi h/2)/h^2\f$.

## Plume: pollution sources

![IBFGS finding the sources of a plume](plume.gif)

\f[
  -\varepsilon\Delta u + \mathbf{w}\cdot\nabla u = \sum_{j=1}^{6} z_j\,G_j(x, y) \text{ in } (0,1)^2,\quad u = 0 \text{ on } \partial\Omega,
\f]
first-order upwind differences (a non-symmetric M-matrix), GMRES for the state and for the adjoint
(the transposed stencil). \f$A\f$ and \f$B = [G_1 \dots G_6]\f$ are constant: the exact constants are
computed once by a banded LU, and \f$F\f$ is quadratic.

## Conductivity of a bar

![IBFGS recovering the conductivity of a bar](conductivity.gif)

\f[
  -(k(x)\,u')' = f,\quad u(0) = 0,\quad k u'(1) = q,\qquad k = \exp\Big(\sum_j z_j\phi_j\Big),
\f]
\f$\phi_j\f$ piecewise-linear hats. The heat balance fixes the flux \f$q(x) = k u'\f$, so
\f$u(x) = \int_0^x q/k\f$: the data integrate \f$1/k\f$ once, and the number of hats is kept small
(7 hats: \f$2.4\cdot 10^3\f$; 5: \f$8.7\cdot 10^2\f$). \f$\log k\f$ rather than \f$1/k\f$ keeps the
operator positive definite along the whole run (see above). The design enters the operator, so the
gradient is bilinear in \f$(\mathbf{u}, \boldsymbol\psi)\f$:
\f$\partial F/\partial z_j = -\sum_e k_e\phi_j(x_e)(\psi_b - \psi_a)(u_b - u_a)/h^2\f$.

## Reaction rate of a medium

![IBFGS recovering the reaction rate](reaction.gif)

\f[
  -\varepsilon u'' + c(x)\,u = f,\quad u(0) = u(1) = 0,\qquad c = \exp\Big(\sum_j z_j\phi_j\Big).
\f]
With small \f$\varepsilon\f$ the interior concentration is close to \f$f/c\f$: the data see \f$c\f$
locally, and 7 hats stay well conditioned. SOR with the relaxation of the Jacobi spectral radius at
the current \f$c\f$.

## The ODE of the thesis, identifiable

![IBFGS recovering the operator and the source of the thesis ODE](ode_experiments.gif)

The thesis fits all coefficients of
\f$z_0 u'' + z_1 u' + z_2 u = z_3 + z_4 x + z_5 x^2\f$ (and the boundary values) to one solution,
and the run stops far from \f$\mathbf{z}_{\mathrm{ref}}\f$ even with \f$F\f$ near zero. Two reasons:

- **Scale invariance.** Multiplying the equation by a constant leaves \f$u\f$ unchanged: the
  Hessian of \f$F\f$ has a zero eigenvalue, and only the regularization (\f$\lambda = 10\f$) picks
  a point on that line.
- **Near-collinearity.** For a smooth \f$u\f$, the functions \f$u'', u', u, 1, x, x^2\f$ are nearly
  linearly dependent on \f$[0, 1]\f$, so very different coefficients give almost the same
  solution: cond(\f$\nabla^2 F\f$) \f$\approx 3.5\cdot 10^{11}\f$ with the regularization, and IBFGS
  ends at \f$z_2 = -4.17\f$ for \f$-3\f$ and \f$z_5 = 1.97\f$ for \f$5\f$.

The gallery version keeps the equation and the true values, and changes what is unknown and what
is measured:
\f[
  u'' + a\,u' + b\,u = c_0 P_0(x) + c_1 P_1(x) + c_2 P_2(x),\quad u(0) = \alpha_e,\ u(1) = \beta_e,
  \qquad \mathbf{z} = (a, b, c_0, c_1, c_2),
\f]
with \f$P_0 = 1\f$, \f$P_1 = 2x - 1\f$, \f$P_2 = 6x^2 - 6x + 1\f$ (shifted Legendre, orthogonal on
\f$[0,1]\f$) and three experiments \f$(\alpha_e, \beta_e) = (0,0), (1,0), (0,1)\f$, 20 sensors each.

1. The leading coefficient is fixed to 1: it only sets the scale of the equation.
2. The source is written in an orthogonal basis instead of the monomials.
3. Different boundary data excite the homogeneous solutions \f$e^{r x}\f$, \f$r^2 + a r + b = 0\f$,
   which carry \f$a\f$ and \f$b\f$ and are not polynomials.

| Experiments | cond(\f$\nabla^2 F\f$) | smallest eigenvalue |
|---:|---:|---:|
| 1 | \f$2.5\cdot 10^8\f$ | \f$1.0\cdot 10^{-8}\f$ |
| 2 | \f$1.3\cdot 10^3\f$ | \f$4.0\cdot 10^{-4}\f$ |
| 3 | \f$4.0\cdot 10^2\f$ | \f$1.5\cdot 10^{-3}\f$ |

With three experiments, IBFGS from \f$\mathbf{z} = 0\f$ ends within \f$10^{-6}\f$ of
\f$\mathbf{z}_{\mathrm{ref}} = (-3, -4, 19/6, 3, 5/6)\f$, where
\f$1 + x + 5x^2 = \tfrac{19}{6} P_0 + 3 P_1 + \tfrac56 P_2\f$. There are no regularization and no
constraints. Each experiment is solved by the library's SOR for the thesis' tridiagonal systems,
and the adjoint by the same SOR on the transposed system.

## Reproduce

```sh
python experiments/problem_gallery.py      # runs, docs/media/gallery/*.mp4|gif and results.md
```
