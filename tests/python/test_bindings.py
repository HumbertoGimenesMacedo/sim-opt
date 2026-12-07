"""Tests of the Python module (simopt._simopt).

    PYTHONPATH=<build>/python python -m pytest tests/python      (or run this file directly)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

import simopt

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "examples" / "python"))
from heat_source_rod import HeatSourceRod  # noqa: E402


def raises(exc, f, *args, **kwargs):
    try:
        f(*args, **kwargs)
    except exc:
        return
    raise AssertionError(f"{exc.__name__} not raised")


# ---- built-in problems ----

def test_problem_types():
    names = simopt.problem_types()
    assert len(names) == len(set(names))
    for n in ("ode", "laplace", "beam", "heat_source", "plume", "conductivity", "reaction", "ode_experiments"):
        assert n in names
    assert simopt.__version__.count(".") == 2


def test_problem_by_name_and_parameters():
    p = simopt.problem("conductivity")
    assert p.name == "conductivity" and p.design_dim == 5 and p.provides_error_constants
    q = simopt.problem("conductivity", z_true=[0.1, 0.2, 0.3, 0.2, 0.1, 0.0, -0.1])
    assert q.design_dim == 7
    assert "z_true" in simopt.problem_defaults("conductivity")
    raises(KeyError, simopt.problem, "conductivity", no_such_key=1)
    raises(ValueError, simopt.problem, "no_such_problem")
    m = p.measurements()
    assert m["target"].shape == m["index"].shape and m["target"].size > 0


def test_minimize_builtin_reaches_z_true():
    p = simopt.problem("conductivity")
    z0 = simopt.default_z0("conductivity")
    r = simopt.minimize(p, z0)
    assert r.converged and r.stop == "converged"
    assert r.gamma.startswith("certified")
    z_true = np.array([0.0, 0.6, 0.2, -0.4, 0.3])
    assert np.linalg.norm(r.z - z_true) < 1e-3
    assert isinstance(r.z, np.ndarray) and r.z.dtype == np.float64
    raises(ValueError, simopt.minimize, p, [0.0, 0.0])          # wrong dimension


def test_options_and_callback():
    p = simopt.problem("conductivity")
    opt = simopt.Options.igd()
    assert opt.direction.kind == simopt.DirectionKind.SteepestDescent
    opt.stop.grad_tol = 1e-4
    opt.oracle.gamma.kind = simopt.GammaKind.Certified
    opt.oracle.gamma.certified.safety = 0.3
    assert opt.oracle.gamma.certified.safety == 0.3
    seen = []

    def cb(it):
        seen.append((it.k, it.z.copy()))
        return it.k < 40

    r = simopt.minimize(p, [0.0] * 5, opt, callback=cb, every=10)
    assert r.stop == "user_requested" and [k for k, _ in seen] == [0, 10, 20, 30, 40]
    assert seen[0][1].shape == (5,)
    g = simopt.Options.gd()
    assert g.oracle.kind == simopt.OracleKind.FixedTolerance


def test_checks():
    p = simopt.problem("reaction")
    z = simopt.default_z0("reaction")
    assert simopt.check_gradient(p, z).relative_error < 1e-6
    t = simopt.taylor_test(p, z)
    assert t.passed and abs(t.order - 2.0) < 0.2
    ref = simopt.reference_gradient(p, z)
    assert ref.ok and ref.direct and ref.grad.shape == (p.design_dim,)
    c = simopt.estimate_curvature(p, z)
    assert c.hessian.shape == (p.design_dim, p.design_dim) and c.lipschitz > 0
    assert simopt.admissible_step(p, z).t_max > 0
    ec = p.error_constants(z)
    assert ec["state"] > 0 and ec["adjoint"] > 0


# ---- problems written in Python ----

def test_python_problem_certified():
    prob = HeatSourceRod()
    z0 = np.zeros(prob.design_dim())
    t = simopt.taylor_test(prob, z0)
    assert t.passed and t.direct
    assert simopt.check_gradient(prob, z0).relative_error < 1e-6
    r = simopt.minimize(prob, z0)
    assert r.converged and r.gamma.startswith("certified")
    assert np.linalg.norm(r.z - prob.z_true) < 1e-4
    w = simopt.wrap(prob)
    assert w.name == "heat_source_rod" and w.design_dim == 5 and w.provides_exact_solve


class Minimal:
    """Only the required methods, no base class: SimOpt calibrates gamma."""

    def __init__(self):
        self.rod = HeatSourceRod()

    def design_dim(self):
        return 5

    def make_state(self):
        return self.rod.make_state()

    def solve_state(self, z, tol, s):
        return self.rod.solve_state(z, tol, s)[0]          # a plain float

    def solve_adjoint(self, z, tol, s):
        res, it = self.rod.solve_adjoint(z, tol, s)
        return simopt.SolveReport(res, it)                  # a SolveReport

    def objective(self, z, s):
        return self.rod.objective(z, s)

    def gradient(self, z, s):
        return list(self.rod.gradient(z, s))               # any sequence


def test_minimal_python_problem():
    m = Minimal()
    r = simopt.minimize(m, [0.0] * 5)
    assert r.converged and r.gamma.startswith("calibrated")
    assert np.linalg.norm(r.z - m.rod.z_true) < 1e-3


def test_python_errors_propagate():
    class Broken(Minimal):
        def gradient(self, z, s):
            raise RuntimeError("boom")

    raises(RuntimeError, simopt.minimize, Broken(), [0.0] * 5)

    class Incomplete:
        def design_dim(self):
            return 2

    raises(TypeError, simopt.minimize, Incomplete(), [0.0, 0.0])


def test_noise_tikhonov_discrepancy():
    prob = HeatSourceRod()
    noise = simopt.add_noise(prob, 0.01, seed=3)
    assert noise.delta > 0 and noise.noisy.shape == noise.clean.shape
    assert np.allclose(prob.d, noise.noisy)                         # set_data reached the object
    assert abs(simopt.data_residual(prob, prob.z_true) - noise.delta) < 1e-8 * max(1.0, noise.delta)
    again = HeatSourceRod()
    assert np.allclose(simopt.add_noise(again, 0.01, seed=3).noisy, noise.noisy)  # reproducible

    z0 = np.zeros(prob.design_dim())
    reg = simopt.tikhonov(prob, 1e-3, operator="first_difference", prior=z0)
    r = simopt.minimize(reg, z0)
    assert r.converged and r.gamma.startswith("certified")

    opt = simopt.Options()
    opt.stop.discrepancy = 1.1 * noise.delta
    early = simopt.minimize(prob, z0, opt)
    assert early.stop == "discrepancy" and early.data_residual <= 1.1 * noise.delta

    d = simopt.discrepancy_principle(prob, z0, noise.delta)
    assert d.found and d.path[d.chosen].residual <= 1.1 * noise.delta
    assert d.alpha == d.path[d.chosen].alpha and d.z.shape == (5,)


# ---- the configuration layer ----

def test_run_config():
    cfg = {"problem": {"type": "conductivity"}, "stop": {"grad_tol": 1e-4},
           "output": {"fields": False, "iterations": False}}
    rec = simopt.run(cfg)
    assert rec["summary"]["stop_reason"] == "converged"
    assert rec["config"]["problem"]["type"] == "conductivity"
    resolved = simopt.resolve(cfg, ["oracle.gamma.zeta_safety=0.3"])
    assert resolved["oracle"]["gamma"]["zeta_safety"] == 0.3
    raises(ValueError, simopt.run, {"problem": {"type": "conductivity"}, "no_such_section": 1})


if __name__ == "__main__":
    failed = 0
    for name, f in list(globals().items()):
        if name.startswith("test_") and callable(f):
            try:
                f()
                print(f"ok      {name}")
            except Exception as e:  # noqa: BLE001
                failed += 1
                print(f"FAILED  {name}: {type(e).__name__}: {e}")
    sys.exit(1 if failed else 0)
