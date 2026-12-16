"""The example of the README: which heat source explains these temperatures?

-u'' = z_1 sin(pi x) + ... + z_4 sin(4 pi x) on (0, 1), u(0) = u(1) = 0, measured at 12 points."""
import numpy as np

import simopt


def cg(A, b, x, tol):
    """Conjugate gradients from the last solution x (updated in place) until ||b - A x|| < tol."""
    r = b - A @ x
    p, rr = r.copy(), r @ r
    for _ in range(10 * len(b)):
        if rr ** 0.5 < tol:
            break
        Ap = A @ p
        step = rr / (p @ Ap)
        x += step * p
        r -= step * Ap
        rr, old = r @ r, rr
        p = r + rr / old * p
    return rr ** 0.5                                       # the residual norm: SimOpt needs it


class HeatSource:
    def __init__(self, z_true, n=63):
        x = np.arange(1, n + 1) / (n + 1)
        self.A = (n + 1) ** 2 * (2 * np.eye(n) - np.eye(n, k=1) - np.eye(n, k=-1))
        self.B = np.sin(np.pi * np.outer(x, range(1, len(z_true) + 1)))
        self.at = np.linspace(2, n - 3, 12).astype(int)     # the sensors
        self.data = np.linalg.solve(self.A, self.B @ z_true)[self.at]

    def design_dim(self):
        return self.B.shape[1]

    def make_state(self):                                   # what the solves change
        return {"u": np.zeros(len(self.A)), "psi": np.zeros(len(self.A))}

    def solve_state(self, z, tol, s):                       # A u = B z, only to ||residual|| < tol
        return cg(self.A, self.B @ z, s["u"], tol)

    def solve_adjoint(self, z, tol, s):                     # A' psi = dF/du
        rhs = np.zeros(len(self.A))
        rhs[self.at] = 2 * (s["u"][self.at] - self.data)
        return cg(self.A, rhs, s["psi"], tol)

    def objective(self, z, s):
        return np.sum((s["u"][self.at] - self.data) ** 2)

    def gradient(self, z, s):
        return self.B.T @ s["psi"]


if __name__ == "__main__":
    problem = HeatSource(z_true=[1.0, -0.5, 0.25, 0.8])
    print(simopt.taylor_test(problem, [0.3, 0.2, -0.1, 0.5]))   # is the adjoint right? order 2
    r = simopt.minimize(problem, np.zeros(4), simopt.Options(grad_tol=1e-8), history=True)
    print(r)
    print(np.round(r.z, 4))
