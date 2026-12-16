"""E13 -- the 3-D problem (two leaks in a wind field): inexact gradients against a sparse direct solver.

E11 found that on the small 1-D and 2-D problems a direct solver beats the inexact method. Here the
state has 2 N^3 unknowns in three dimensions, where a factorization fills in. For each N:

* inexact: IBFGS with ARTEA and certified gamma (the recommended options), to |g| < 1e-6;
* fixed tolerance: the exact gradient of the thesis, from the same GMRES at the fixed
  tolerances 1e-14 and 1e-13. Cost per iterate, on the same steps;
* direct: one sparse LU of A (it does not depend on z) by MKL PARDISO with nested dissection,
  then one solve with A and one with A' per iterate. An exact gradient admits the longer step of
  zeta = 0, which changes the path (E11), so the direct method is charged the smaller of the two
  iteration counts: that of the inexact run and its own (measured up to N = 48). The matrix is assembled here, in SciPy, from
  the description of the problem, which also checks the matrix-free operator of the C++ code.

    python experiments/e13_leaks_3d.py            # N = 16, 24, 32, 48
    python experiments/e13_leaks_3d.py 16 24      # other sizes
    python experiments/e13_leaks_3d.py --zeta     # the choice of zeta (N = 16, 24, 32)

The times of the fixed-tolerance and of the direct method are a cost per iterate times a number of
iterations (plus the factorization); the memory of GMRES is counted, that of PARDISO is its report.

Needs the Python module (pip install .) and pypardiso. One thread for every method. Output:
$SIMOPT_RUNS/experiments/e13/results.csv and docs/figures/e13_leaks_3d.{png,pdf}."""
from __future__ import annotations

import os

os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import sys
import time

import numpy as np
import pandas as pd
import scipy.sparse as sp

import simopt  # the installed module: before `common`, which puts python/ (its sources) on the path

from common import ROOT, out_dir, style


def assemble(N: int, L: int = 2, eps: float = 0.004, shear: float = 0.6, swirl: float = 0.45,
             meander: float = 0.12) -> sp.csr_matrix:
    """The upwind finite-volume matrix of examples/gallery/leaks.hpp."""
    nx, h, pi = L * N, 1.0 / N, np.pi
    x, y = np.arange(nx + 1) * h, np.arange(N + 1) * h
    xm, z = (np.arange(nx) + 0.5) * h, y
    psi_x = swirl / pi * np.cos(2 * pi * xm / L)[:, None, None] * np.sin(pi * y)[:, None] * np.sin(pi * z)
    psi_y = -((1 - 0.5 * shear) * z + 0.5 * shear * z ** 2)
    psi_z = meander / pi * np.sin(2 * pi * x / L)[:, None] * np.sin(pi * y)
    fx = h * np.diff(psi_z, axis=1)[:, :, None] - h * np.diff(psi_y)                # (nx+1, N, N)
    fy = h * np.diff(psi_x, axis=2) - h * np.diff(psi_z, axis=0)[:, :, None]        # (nx, N+1, N)
    fz = -h * np.diff(psi_x, axis=1)                                                # (nx, N, N+1)
    D = eps * h
    k = np.arange(nx * N * N).reshape(nx, N, N)
    rows, cols, vals = [], [], []

    def add(r, c, v):
        rows.append(r.ravel()), cols.append(c.ravel()), vals.append(np.broadcast_to(v, r.shape).ravel())

    for lo, hi, f in ((k[:-1], k[1:], fx[1:-1]), (k[:, :-1], k[:, 1:], fy[:, 1:-1]), (k[:, :, :-1], k[:, :, 1:], fz[:, :, 1:-1])):
        out, back = np.maximum(f, 0) + D, np.maximum(-f, 0) + D  # lo -> hi and hi -> lo
        add(lo, lo, out), add(hi, lo, -out), add(hi, hi, back), add(lo, hi, -back)
    add(k[0], k[0], 2 * D + 0 * fx[0])   # inlet: clean air
    add(k[-1], k[-1], fx[-1])            # outlet
    return sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))))


def direct(N: int) -> dict:
    from pypardiso import PyPardisoSolver
    A = assemble(N)
    s = PyPardisoSolver()
    t = time.perf_counter()
    s.factorize(A)
    factor = time.perf_counter() - t
    b = np.random.default_rng(0).random(A.shape[0])
    times = []
    for _ in range(3):
        t = time.perf_counter()
        s.set_phase(33)
        u = s._call_pardiso(A, b[:, None])
        times.append(time.perf_counter() - t)
    residual = np.linalg.norm(A @ u.ravel() - b) / np.linalg.norm(b)
    return {"factor_s": factor, "solve_s": min(times), "lu_gb": (s.get_iparm(16) + s.get_iparm(17)) / 1e6,  # PARDISO reports kB
            "lu_residual": residual}


def check_operator(N: int = 16):
    """u from the assembled matrix against the sensors of the C++ problem."""
    from scipy.sparse.linalg import spsolve
    d, p = simopt.problem_defaults("leaks"), simopt.problem("leaks", N=N)
    A, h, s = assemble(N), 1.0 / N, d["width"]
    X = [(np.arange(n) + 0.5) * h for n in (2 * N, N, N)]
    b = 0.0
    for q, *c in np.reshape(d["z_true"], (-1, 4)):
        g = [np.exp(-0.5 * ((x - v) / s) ** 2) * h / (s * np.sqrt(2 * np.pi)) for x, v in zip(X, np.array(c) * (0.3, 0.1, 0.1))]
        b = b + np.exp(q) * g[0][:, None, None] * g[1][:, None] * g[2]
    m = p.measurements()
    err = np.max(np.abs(spsolve(A.tocsc(), b.ravel())[m["index"].astype(int)] - m["target"])) / m["target"].max()
    print(f"assembled matrix against the matrix-free operator: {err:.1e}", flush=True)
    assert err < 1e-9


def run(N: int, seconds: float = 3600.0) -> dict:
    p, z0 = simopt.problem("leaks", N=N), simopt.default_z0("leaks")
    r = simopt.minimize(p, z0, simopt.recommended_options("leaks", max_seconds=seconds))
    o = simopt.recommended_options("leaks", max_iters=25)
    zeta = 0.2 * o.direction.h8.c1p
    fixed = o.copy()
    fixed.oracle.kind = simopt.OracleKind.FixedTolerance
    fixed.oracle.tau_R, fixed.oracle.tau_psi = 1e-14, 1e-13
    fixed.step.zeta, fixed.step.lipschitz = zeta, r.lipschitz_initial
    f = simopt.minimize(p, z0, fixed)
    own = None
    if N <= 48:  # exact gradients with their own step
        fixed.step.zeta, fixed.stop.max_iters = float("nan"), 100000
        own = simopt.minimize(p, z0, fixed)
    return {"exact_iterations": own.iterations if own and own.converged else np.nan, "N": N, "unknowns": p.state_dim, "stop": r.stop, "iterations": r.iterations, "inexact_s": r.seconds,
            "uncertified": r.uncertified, "fixed_iterate_s": f.seconds / f.iterations}


def figure(df):
    style.use()
    fig, (a, b) = style.plt.subplots(1, 2, figsize=(style.WIDTH["double"], 2.7))
    n = df.unknowns
    for ax, cols in ((a, (("inexact_s", "inexact (ARTEA, certified)"), ("fixed_s", "fixed tolerance (same GMRES)"),
                          ("direct_s", "direct (PARDISO)"))), ):
        for i, (c, lab) in enumerate(cols):
            ax.loglog(n, df[c], label=lab, **style.encoding(None, i))
    a.set_xlabel("unknowns of the state"), a.set_ylabel("time to convergence (s)")
    a.legend()
    b.loglog(n, df.lu_gb, label="LU factors", **style.encoding(None, 2))
    b.loglog(n, df.gmres_gb, label="matrix-free GMRES", **style.encoding(None, 0))
    b.set_xlabel("unknowns of the state"), b.set_ylabel("memory (GB)")
    b.legend()
    for p in style.save(fig, ROOT / "docs" / "figures" / "e13_leaks_3d"):
        print(p)


def zeta_study():
    """Time and iterations against safety (zeta = safety c1'/c2')."""
    rows, z_true = [], np.array(simopt.problem_defaults("leaks")["z_true"])
    for N in (16, 24, 32):
        p, z0 = simopt.problem("leaks", N=N), simopt.default_z0("leaks")
        for safety in (0.01, 0.02, 0.05, 0.1, 0.2, 0.4):
            o = simopt.recommended_options("leaks")
            o.oracle.gamma.certified.safety = safety
            r = simopt.minimize(p, z0, o)
            rows.append({"N": N, "safety": safety, "stop": r.stop, "iterations": r.iterations, "seconds": r.seconds,
                         "uncertified": r.uncertified, "error": np.abs(r.z - z_true).max()})
            print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(out_dir("e13") / "zeta.csv", index=False)


def main():
    if "--zeta" in sys.argv:
        return zeta_study()
    sizes = [int(v) for v in sys.argv[1:]] or [16, 24, 32, 48]
    check_operator()
    direct(8)  # loads MKL outside the timings
    csv, rows = out_dir("e13") / "results.csv", []
    for N in sizes:
        row = run(N) | direct(N)
        its = np.nanmin([row["iterations"], row["exact_iterations"]])
        row["fixed_s"] = its * row["fixed_iterate_s"]
        row["direct_s"] = row["factor_s"] + 2 * its * row["solve_s"]
        # u, psi, b; the Krylov basis (restart + 1) and two work vectors; three fluxes, the diagonal
        row["gmres_gb"] = row["unknowns"] * 8 * (3 + 4 + 2 + 4) / 1e9
        rows.append(row)
        pd.DataFrame(rows).to_csv(csv, index=False)
        print(pd.DataFrame([row]).T.to_string(header=False), flush=True)
    figure(pd.DataFrame(rows))


if __name__ == "__main__":
    main()
