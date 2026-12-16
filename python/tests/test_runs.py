"""End-to-end tests: run the simopt executable on small grids, then read the run directories and
draw every figure type (and a short animation when ffmpeg is present).

Skipped unless SIMOPT_EXE names the executable:

    SIMOPT_EXE=build/release/simopt python -m unittest discover -s python/tests"""
from __future__ import annotations

import importlib.util
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("SIMOPT_TEX", "0")
os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from simopt_analysis import animate, figures, style, sweep  # noqa: E402
from simopt_analysis.io import load_run, summary_table  # noqa: E402

EXE = os.environ.get("SIMOPT_EXE")


@unittest.skipUnless(EXE, "set SIMOPT_EXE to run the end-to-end tests")
class EndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        style.use()
        cls.runs = {}
        for prob in ("ode", "laplace"):
            cfg = {"preset": "recommended", "method": "ibfgs", "problem": {"type": prob, "M": 16},
                   "stop": {"max_time": 120},
                   "output": {"fields": True, "snapshots": 10, "check_h12_every": 1}}
            row = sweep.run_one(EXE, cfg, {}, cls.root, tag=f"{prob}_ibfgs_M16")
            cls.runs[prob] = load_run(row["path"])

    @classmethod
    def tearDownClass(cls):
        plt.close("all")
        cls.tmp.cleanup()

    def save(self, fig, name):
        paths = style.save(fig, self.root / "fig" / name)
        plt.close(fig)
        for p in paths:
            self.assertGreater(p.stat().st_size, 1000, p)

    def test_runs_converge_and_record(self):
        for prob, run in self.runs.items():
            self.assertTrue(run.summary["converged"], prob)
            self.assertLessEqual(run.reference_grad_norm, 1.05e-6, prob)
            self.assertIsNotNone(run.iterations)
            self.assertIn("u", run.fields)
        self.assertEqual(len(summary_table(list(self.runs.values()))), 2)

    def test_h12_holds_at_every_checked_iteration(self):
        for prob, run in self.runs.items():
            it = run.iterations
            ratio = it["h12_ratio"].dropna().to_numpy() / float(run.config["step"]["zeta_value"])
            self.assertGreater(len(ratio), 0, prob)
            self.assertTrue(np.all(ratio <= 1.0), f"{prob}: max {ratio.max():.3g}")

    def test_snapshots_match_the_run(self):
        for prob, run in self.runs.items():
            s = animate.read_snapshots(run.path)
            self.assertEqual(s.k[0], 0, prob)
            self.assertEqual(s.k[-1], run.summary["iterations"] - 1, prob)
            self.assertTrue(np.all(np.diff(s.k) > 0), prob)
            self.assertEqual(s.u[-1].size, np.asarray(run.fields["u"].values).size, prob)
            self.assertAlmostEqual(float(np.max(np.abs(s.u[-1]))),
                                   float(np.max(np.abs(run.fields["u"].values))), places=6, msg=prob)

    def test_every_figure_type_renders(self):
        runs = list(self.runs.values())
        self.save(figures.convergence(runs, tol=1e-6), "convergence")
        self.save(figures.convergence_grid([[(runs[0], runs[0]), (runs[1], runs[1])]],
                                           [["ODE", "Laplace"]], aspect=0.4), "grid")
        self.save(figures.cost_breakdown(runs), "cost")
        self.save(figures.h12_ratio([("both", [("certified", r) for r in runs])]), "h12")
        for prob, run in self.runs.items():
            self.save(figures.tolerances(run), f"tolerances_{prob}")
            self.save(figures.solution(run), f"solution_{prob}")

    @unittest.skipUnless(shutil.which("ffmpeg"), "ffmpeg not on PATH")
    def test_animation(self):
        out = animate.animate(self.runs["ode"].path, self.root / "anim" / "ode", seconds=1.0, fps=8,
                              hold=0.25, gif=True, gif_width=320, scale=0.5)
        self.assertEqual([p.suffix for p in out], [".mp4", ".gif"])
        for p in out:
            self.assertGreater(p.stat().st_size, 10_000, p)

    @unittest.skipUnless(importlib.util.find_spec("numba"), "numba not installed (simopt-analysis[volume])")
    def test_volume(self):
        cfg = {"problem": {"type": "leaks", "N": 8}, "stop": {"grad_tol": 1e-2}, "output": {"fields": True, "snapshots": 5}}
        run = load_run(sweep.run_one(Path(EXE), cfg, {}, self.root / "volume", tag="leaks")["path"])
        self.assertEqual(list(run.measurements.columns), ["index", "x", "y", "z", "target"])
        self.save(figures.solution(run), "solution_leaks")
        for p in animate.animate(run.path, self.root / "anim" / "leaks", stills=[0.0, 1.0], scale=0.5):
            self.assertGreater(p.stat().st_size, 10_000, p)


if __name__ == "__main__":
    unittest.main()
