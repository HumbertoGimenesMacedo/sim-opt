"""Tests of the Python module (simopt._simopt).

    PYTHONPATH=<build>/python python -m pytest tests/python      (or run this file directly)
"""
from __future__ import annotations

import copy
import os
import pickle
import signal
import sys
import threading
import time
import warnings
from pathlib import Path

import numpy as np

import simopt

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "examples" / "python"))
from heat_source_rod import HeatSourceRod  # noqa: E402


def raises(exc, f, *args, **kwargs):
    """Calls f, which must raise exc; returns the message."""
    try:
        f(*args, **kwargs)
    except exc as e:
        return str(e)
    raise AssertionError(f"{exc.__name__} not raised")


# ---- built-in problems ----

def test_problem_types():
    names = simopt.problem_types()
    assert len(names) == len(set(names))
    for n in ("ode", "laplace", "beam", "heat_source", "plume", "conductivity", "reaction", "ode_experiments",
              "leaks"):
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


def test_tolerances_are_always_numbers():
    """The calibration probes used to ask a problem that reports only its residual for tol = nan."""
    seen = []

    class Records(Minimal):
        def solve_state(self, z, tol, s):
            seen.append(tol)
            return super().solve_state(z, tol, s)

        def solve_adjoint(self, z, tol, s):
            seen.append(tol)
            return super().solve_adjoint(z, tol, s).residual
    for z0 in (np.zeros(5), np.full(5, 0.3)):
        assert simopt.minimize(Records(), z0).converged
    assert np.all(np.array(seen) > 0)


def test_quickstart_example():
    import quickstart
    z_true = np.array([1.0, -0.5, 0.25, 0.8])
    r = simopt.minimize(quickstart.HeatSource(z_true), np.zeros(4), simopt.Options(grad_tol=1e-8))
    assert r.converged and np.allclose(r.z, z_true, atol=1e-4)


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


# ---- options: recommended values, shortcuts, printing, copies ----

def test_recommended_options_are_those_of_run():
    cfg = {"problem": {"type": "laplace"}, "output": {"iterations": False, "fields": False}}
    rec = simopt.run(cfg)["summary"]
    p, z0 = simopt.problem("laplace"), simopt.default_z0("laplace")
    for r in (simopt.minimize(p, z0), simopt.minimize(p, z0, simopt.recommended_options("laplace"))):
        assert r.converged and r.iterations == rec["iterations"]
        assert np.array_equal(r.z, rec["z"])                        # the same path, bit for bit
    raises(ValueError, simopt.recommended_options, "no_such_problem")
    raises(ValueError, simopt.recommended_options, "laplace", "newton")
    # a Python problem that happens to be called "laplace" keeps the library defaults
    class Named(HeatSourceRod):
        def name(self):
            return "laplace"
    assert simopt.minimize(Named(), np.zeros(5)).iterations == simopt.minimize(HeatSourceRod(), np.zeros(5)).iterations


def test_options_shortcuts_repr_copy_pickle():
    o = simopt.Options("igd", grad_tol=1e-8, max_iters=7, max_seconds=3.0)
    assert o.direction.kind == simopt.DirectionKind.SteepestDescent
    assert (o.stop.grad_tol, o.stop.max_iters, o.stop.max_seconds) == (1e-8, 7, 3.0)
    raises(ValueError, simopt.Options, "newton")
    assert repr(simopt.Options()) == "Options()" and "grad_tol=1e-08" in repr(o)
    o.direction.h8 = simopt.H8Params(0.5, 1.0)
    o.direction.h8.length = simopt.H8Length.Normalize
    for c in (o.copy(), copy.copy(o), copy.deepcopy(o), pickle.loads(pickle.dumps(o))):
        assert repr(c) == repr(o)
        c.stop.grad_tol = 1.0
        assert o.stop.grad_tol == 1e-8                              # independent


def test_result_repr_history_pickle():
    p, z0 = simopt.problem("conductivity"), simopt.default_z0("conductivity")
    plain = simopt.minimize(p, z0)
    assert plain.history is None
    r = simopt.minimize(p, z0, history=True)
    assert np.array_equal(r.z, plain.z) and r.iterations == plain.iterations
    h = r.history
    assert h["k"][0] == 0 and h["k"][-1] == r.iterations - 1 and h["grad_norm"][-1] == r.grad_norm
    assert len({len(v) for v in h.values()}) == 1 and np.all(np.diff(h["k"]) > 0)
    assert "objective=0.000000" not in repr(r) and "e-" in repr(r)
    q = pickle.loads(pickle.dumps(r))
    assert repr(q) == repr(r) and np.array_equal(q.z, r.z) and q.gamma == r.gamma
    assert all(np.array_equal(q.history[k], h[k]) for k in h)


# ---- parts of the method written in Python ----

def test_custom_direction():
    p, z0 = simopt.problem("conductivity"), simopt.default_z0("conductivity")
    igd = simopt.recommended_options("conductivity", "igd")
    ref = simopt.minimize(p, z0, igd)
    o = igd.copy()
    o.direction.custom = lambda k, z, g: -g
    assert o.direction.kind == simopt.DirectionKind.Custom and o.direction.custom is not None
    o.direction.h8 = simopt.H8Params(1.0, 1.0)
    r = simopt.minimize(p, z0, o)
    assert "python:" in r.direction
    assert r.converged and np.allclose(r.z, ref.z, atol=1e-5)

    class Bfgs:
        """The inverse BFGS update, in NumPy."""
        def reset(self, n):
            self.H, self.pairs = np.eye(n), 0

        def observe(self, s, y):
            sy = s @ y
            if sy > 1e-8 * np.linalg.norm(s) * np.linalg.norm(y):
                V = np.eye(len(s)) - np.outer(s, y) / sy
                self.H = V @ self.H @ V.T + np.outer(s, s) / sy
                self.pairs += 1

        def propose(self, k, z, g):
            return -self.H @ g

    rule = Bfgs()
    o = simopt.Options()
    o.direction.custom = rule
    r = simopt.minimize(p, z0, o)
    assert r.converged and rule.pairs > 10
    assert np.allclose(r.z, simopt.minimize(p, z0).z, atol=1e-4)

    o.direction.custom = lambda k, z, g: g                          # uphill: H.8 replaces it by -g
    o.stop.max_iters = 50
    r = simopt.minimize(p, z0, o)
    assert r.fallbacks == 49 and r.stop == "max_iterations"
    o.direction.custom = lambda k, z, g: g[:2]
    assert "5 entries" in raises(ValueError, simopt.minimize, p, z0, o)
    raises(TypeError, setattr, o.direction, "custom", 3)


def test_custom_gamma_and_lipschitz():
    p, z0 = simopt.problem("conductivity"), simopt.default_z0("conductivity")
    o = simopt.Options()
    o.oracle.gamma.custom = lambda k, g_prev, zeta: (1e-3, 1e-3)
    o.step.zeta = 0.1
    calls = []

    def lipschitz(z):
        calls.append(z)
        return 9.0
    o.step.lipschitz_at = lipschitz
    r = simopt.minimize(p, z0, o)
    assert r.converged and r.gamma.startswith("python:") and r.lipschitz_initial == 9.0 and calls
    o.oracle.gamma.custom = lambda k, g_prev, zeta: (1e-3, -1.0)
    raises(ValueError, simopt.minimize, p, z0, o)


def test_options_holding_python_functions_are_collected():
    import gc
    import weakref

    class Rule:
        def propose(self, k, z, g):
            return -g
    rule = Rule()
    o = simopt.Options()
    rule.options = o                                                # a cycle through C++
    o.direction.custom = rule
    copies = [o.copy(), o.copy()]
    assert copies[0].direction.custom is rule
    ref = weakref.ref(rule)
    gc.collect()
    assert ref() is not None and o.direction.custom is ref()
    del rule, o, copies
    gc.collect()
    assert ref() is None


# ---- messages, warnings, Ctrl-C ----

def test_messages():
    class NoReturn(HeatSourceRod):
        def solve_state(self, z, tol, s):
            super().solve_state(z, tol, s)
    msg = raises(TypeError, simopt.minimize, NoReturn(), np.zeros(5))
    assert "solve_state()" in msg and "missing return" in msg

    class NoObjective(HeatSourceRod):
        def objective(self, z, s):
            return "0"
    assert "objective()" in raises(TypeError, simopt.minimize, NoObjective(), np.zeros(5))

    class WrongKey(HeatSourceRod):
        def error_constants(self, z):
            return {"state": 1.0, "adjoint": 1.0, "dependsOnZ": False}
    assert "dependsOnZ" in raises(KeyError, simopt.minimize, WrongKey(), np.zeros(5))
    assert "not finite" in raises(ValueError, simopt.minimize, HeatSourceRod(), [np.nan] * 5)
    assert "order=2" in repr(simopt.taylor_test(HeatSourceRod(), np.zeros(5)))


def test_warnings_are_python_warnings():
    o = simopt.Options("igd", max_iters=20)
    o.step.kind, o.step.t, o.step.check_admissible = simopt.StepKind.Constant, 5.0, True
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        r = simopt.minimize(simopt.problem("conductivity"), [0.0] * 5, o)
    assert r.warnings and any("H.13" in str(x.message) for x in w)


def test_ctrl_c():
    if os.name == "nt":  # no way to send SIGINT to this process alone
        return
    p, z0 = simopt.problem("heat_source"), simopt.default_z0("heat_source")
    o = simopt.Options(grad_tol=1e-30)                              # never converges
    runs = (lambda: simopt.minimize(p, z0, o),
            lambda: simopt.run({"problem": {"type": "heat_source"}, "stop": {"grad_tol": 1e-30}}),
            lambda: simopt.discrepancy_principle(p, z0, 1e-9, options=o))
    for f in runs:
        timer = threading.Timer(0.5, os.kill, (os.getpid(), signal.SIGINT))
        timer.start()
        t = time.perf_counter()
        raises(KeyboardInterrupt, f)
        assert time.perf_counter() - t < 5.0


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
