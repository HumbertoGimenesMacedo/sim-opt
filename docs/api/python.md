# Python guide {#python}

The module `simopt` is the C++ engine: the run happens in C++, without the GIL, and comes back to
Python only for what you wrote in Python. Vectors are NumPy arrays; any sequence of numbers is
accepted.

## Install

```bash
git clone https://github.com/HumbertoGimenesMacedo/sim-opt && cd sim-opt
pip install .
```

The module is built from source, so a C++23 compiler is needed: GCC 14 or newer, or Clang 18 or newer.
When the default compiler is older (Ubuntu 24.04 has GCC 13), name a newer one:
`CXX=g++-14 pip install .`. The module is not on PyPI: the packages `simopt` and `simoptlib` there are
other projects, and `simoptlib` also installs a module called `simopt`, so keep the two in separate
environments.

## Run a built-in problem

```python
import simopt

simopt.problem_types()                       # ['ode', 'laplace', 'beam', 'heat_source', 'plume', ...]
simopt.problem_defaults("beam")              # its parameters and their defaults

p = simopt.problem("beam", sensors=20)       # parameters as keywords
r = simopt.minimize(p, simopt.default_z0("beam"), history=True)
r.converged, r.stop, r.iterations, r.z
```

Without options, a built-in problem runs with `simopt.recommended_options(name)`: the values that the
studies of `docs/PARAMETERS.md` chose for it, and the same run, bit for bit, as `simopt run`. They
matter: on the Laplace problem the generic `Options()` takes 14,537 iterations and the recommended ones
467.

`history=True` keeps the convergence history as NumPy columns:

```python
import matplotlib.pyplot as plt
plt.loglog(r.history["k"] + 1, r.history["grad_norm"])
```

Results and options can be copied, printed and pickled, so runs can go to a `multiprocessing` pool. Threads
work too, because the engine releases the GIL.

## Write your own problem

Any object with these methods is a problem. There is nothing to inherit; `simopt.PythonProblem`
documents the protocol.

| Method | Contract |
|---|---|
| `design_dim()` | number of parameters |
| `make_state()` | a fresh state: whatever the solves change, and so their warm start |
| `solve_state(z, tol, state)` | iterate until the residual 2-norm is below `tol`; return that norm, or `(norm, iterations)` |
| `solve_adjoint(z, tol, state)` | the same for the adjoint equation, at the state held by `state` |
| `objective(z, state)` | the objective at the state held by `state` |
| `gradient(z, state)` | the reduced gradient, \f$\nabla_{\mathbf{z}}F - (\partial\mathbf{R}/\partial\mathbf{z})^{\top}\boldsymbol\psi\f$ |

A complete example of 60 lines is `examples/python/quickstart.py`. Two rules:

- **Report the true residual.** The tolerances control the error of the gradient through it. A direct
  solver returns `0.0`.
- **Stop at rounding level.** A solver that loops until `residual < tol` without a limit on its
  iterations can run forever when `tol` is below what rounding allows. SimOpt asks for 1e-11 when it
  estimates the curvature; give `opt.step.lipschitz` if your equations cannot reach that.

Then check the adjoint and minimize:

```python
print(simopt.taylor_test(problem, z))        # TaylorTest(passed=True, order=2.000)
print(simopt.check_gradient(problem, z))     # against central differences
r = simopt.minimize(problem, z0)
```

Optional methods unlock more:

| Method | What it gives |
|---|---|
| `error_constants(z)` | certified \f$\gamma\f$, H.12 at every iteration: `{"state": D_R, "adjoint": D_psi, "depends_on_z": ...}` |
| `solve_exact(z, state)` | exact reference gradients by a direct solver |
| `constant_hessian()` | `True` for a quadratic objective: the step uses the exact Lipschitz constant |
| `measurements()`, `set_data(d)`, `predictions(state)` | noisy data and the discrepancy principle |
| `name()`, `describe()`, `state_dim()` | run records |

`examples/python/heat_source_rod.py` uses them all.

## Choose the method

```python
opt = simopt.Options("igd", grad_tol=1e-8, max_seconds=60)      # "ibfgs" (the default), "igd", "gd"
opt = simopt.recommended_options("laplace", "igd")              # or start from the recommended ones
opt.oracle.gamma.certified.safety = 0.1                         # zeta = safety c1'/c2'
print(opt)                                                      # only what differs from the defaults
```

| Family | Field | Choices |
|---|---|---|
| Oracle | `opt.oracle.kind` | `Artea`, `FixedTolerance`, `Direct` |
| \f$\gamma\f$ | `opt.oracle.gamma.kind` | `Auto`, `Certified`, `Calibrated`, `Fixed`, `Scheduled`, `Custom` |
| Direction | `opt.direction.kind` | `Bfgs`, `SteepestDescent`, `Custom` |
| Step | `opt.step.kind` | `Theory`, `Constant`, `Diminishing` |
| Stop | `opt.stop` | `grad_tol`, `max_iters`, `max_seconds`, `discrepancy`, ... |

### Your own direction

The theory of IGDM-D holds for *general* directions: the safeguard enforces H.8 on whatever the rule
proposes, and replaces it by steepest descent when it fails. A rule is a function,

```python
opt.direction.custom = lambda k, z, g: -g / scale
```

or an object with memory:

```python
class BarzilaiBorwein:
    def reset(self, n):                      # optional: before a run
        self.t = 1.0
    def observe(self, s, y):                 # optional: s = z_{k+1} - z_k, y = g_{k+1} - g_k
        if s @ y > 0:
            self.t = (s @ s) / (s @ y)
    def propose(self, k, z, g):
        return -self.t * g

opt.direction.custom = BarzilaiBorwein()
```

`r.fallbacks` counts the proposals that were replaced. By default the direction is also normalized to
\f$\|\mathbf{s}\|_2 = c_2'\|\mathbf{g}\|_2\f$, as in the thesis, so a rule contributes its angle and
not its length; `opt.direction.h8.length = simopt.H8Length.Clip` (with `opt.direction.h8 =
simopt.H8Params(c1p, c2p)`) keeps lengths up to \f$c_2'\|\mathbf{g}\|_2\f$.

### Your own tolerances and step

```python
opt.oracle.gamma.custom = lambda k, prev_grad_norm, zeta: (1e-3, 1e-3)   # (gamma_1, gamma_2)
opt.step.zeta = 0.1                                # the H.12 constant your rule guarantees
opt.step.lipschitz_at = lambda z: 9.0              # your estimate of L; the default uses the Hessian
```

With many parameters, give `opt.step.lipschitz` or `lipschitz_at`: the default estimate costs two
accurate gradients per parameter before the first iteration.

## Noisy data and regularization

```python
noise = simopt.add_noise(p, 0.01, seed=1)                        # 1 %; noise.delta is its norm

opt = simopt.recommended_options("conductivity")
opt.stop.discrepancy = 1.1 * noise.delta                         # early stopping
simopt.minimize(p, z0, opt)

d = simopt.discrepancy_principle(p, z0, noise.delta)             # Tikhonov, alpha by Morozov
d.alpha, d.z

simopt.minimize(simopt.tikhonov(p, 1e-3, operator="first_difference"), z0)   # a given alpha
```

## Watch and stop a run

```python
def watch(it):                               # it.k, it.z, it.objective, it.grad_norm, it.step
    print(it)
    return it.grad_norm > 1e-4               # False stops the run here

simopt.minimize(p, z0, callback=watch, every=100)
```

Ctrl-C stops any run at its next iteration. A step that breaks the theory's bound
(`opt.step.check_admissible = True`) is reported as a Python warning.

## Configurations

`simopt.run` takes the JSON format of the command line and returns the run record:

```python
record = simopt.run({"problem": {"type": "leaks"}}, ["stop.grad_tol=1e-7"])
record["summary"]["iterations"]
```
