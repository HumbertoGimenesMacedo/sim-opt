"""A problem written in Python, solved by SimOpt's C++ engine.

The source of a diffusion-reaction rod: -eps y'' + y = f(x) on (0, 1), y(0) = y(1) = 0, with the
source a combination of hat functions, f(x) = sum_j z_j phi_j(x). Second-order finite differences
on N interior nodes:

    R(z, y) = A y - B z = 0,        A = eps/h^2 tridiag(-1, 2, -1) + I,   B = Phi,
    F(z, y) = 1/2 ||C y - d||_2^2   (C picks the sensor nodes),

so u(z) = A^{-1} B z, the adjoint psi(z) solves A psi = C^T (C u(z) - d), and the reduced
gradient is grad F~(z) = B^T psi(z). The state and adjoint equations are solved by conjugate
gradients to the tolerance ARTEA asks for, warm-started from the previous solution.

Certified gamma needs the constants of the gradient-error bound: with u~ = u + A^{-1} R and
A psi~ = C^T (C u~ - d) + r_psi,

    ||g~ - grad F~|| <= ||B|| ||A^{-1}||^2 ||C||^2 ||R|| + ||B|| ||A^{-1}|| ||r_psi||,

with ||C|| = 1 and ||A^{-1}|| = 1 / lambda_min(A).

    PYTHONPATH=<build>/python python examples/python/heat_source_rod.py
"""
from __future__ import annotations

import numpy as np

import simopt


class HeatSourceRod(simopt.PythonProblem):
    def __init__(self, n: int = 63, hats: int = 5, sensors: int = 15, eps: float = 0.01, z_true=None):
        self.n, self.h = n, 1.0 / (n + 1)
        x = np.linspace(self.h, 1.0 - self.h, n)
        nodes = np.linspace(0.0, 1.0, hats)
        self.B = np.maximum(0.0, 1.0 - np.abs(x[:, None] - nodes[None, :]) / (nodes[1] - nodes[0]))
        self.sensors = np.linspace(0, n - 1, sensors).round().astype(int)
        T = 2.0 * np.eye(n) - np.eye(n, k=1) - np.eye(n, k=-1)
        self.A = eps / self.h ** 2 * T + np.eye(n)
        self.z_true = np.asarray(z_true if z_true is not None else [0.0, 1.0, 0.5, -0.5, 0.2], float)
        self.d = self.exact_state(self.z_true)[self.sensors]
        lam_min = eps / self.h ** 2 * (2.0 - 2.0 * np.cos(np.pi * self.h)) + 1.0
        nB = np.linalg.norm(self.B, 2)
        self.constants = {"state": nB / lam_min ** 2, "adjoint": nB / lam_min, "depends_on_z": False}

    # ---- required ----
    def design_dim(self):
        return self.B.shape[1]

    def make_state(self):
        return {"u": np.zeros(self.n), "psi": np.zeros(self.n)}

    def solve_state(self, z, tol, s):
        return self._cg(self.B @ z, tol, s, "u")

    def solve_adjoint(self, z, tol, s):
        return self._cg(self._misfit_rhs(s["u"]), tol, s, "psi")

    def objective(self, z, s):
        r = s["u"][self.sensors] - self.d
        return 0.5 * float(r @ r)

    def gradient(self, z, s):
        return self.B.T @ s["psi"]

    # ---- optional ----
    def name(self):
        return "heat_source_rod"

    def state_dim(self):
        return self.n

    def error_constants(self, z):
        return self.constants

    def solve_exact(self, z, s):
        s["u"] = self.exact_state(z)
        s["psi"] = np.linalg.solve(self.A, self._misfit_rhs(s["u"]))
        return True

    def constant_hessian(self):
        return True

    def measurements(self):
        return {"target": self.d, "index": self.sensors}

    def set_data(self, d):
        self.d = np.array(d, dtype=float)
        return True

    def predictions(self, s):
        return s["u"][self.sensors]

    # ---- helpers ----
    def exact_state(self, z):
        return np.linalg.solve(self.A, self.B @ np.asarray(z, float))

    def _misfit_rhs(self, u):
        rhs = np.zeros(self.n)
        rhs[self.sensors] = u[self.sensors] - self.d
        return rhs

    def _cg(self, b, tol, s, key):
        """Conjugate gradients on A x = b from the warm start s[key], until ||b - A x||_2 < tol."""
        x = s[key]
        r = b - self.A @ x
        rr = float(r @ r)
        p = r.copy()
        it = 0
        while np.sqrt(rr) >= tol and it < 10 * self.n:
            Ap = self.A @ p
            a = rr / float(p @ Ap)
            x += a * p
            r -= a * Ap
            rr_new = float(r @ r)
            p = r + (rr_new / rr) * p
            rr = rr_new
            it += 1
        return np.sqrt(rr), it


if __name__ == "__main__":
    prob = HeatSourceRod()
    z0 = np.zeros(prob.design_dim())
    print("Taylor test order:", round(simopt.taylor_test(prob, z0).order, 3))
    r = simopt.minimize(prob, z0)
    print(r, f"{r.seconds:.2f} s")
    print("gamma:", r.gamma)
    print("z      :", np.round(r.z, 6))
    print("z_true :", prob.z_true)
