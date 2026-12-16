"""Unit tests of the analysis package that need no simopt executable.

    python -m unittest discover -s python/tests      (or: pytest python/tests)"""
from __future__ import annotations

import importlib.util
import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("SIMOPT_TEX", "0")
os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib as mpl  # noqa: E402

from simopt_analysis import animate, style  # noqa: E402


class TexEscaping(unittest.TestCase):
    def test_specials_outside_math_are_escaped(self):
        self.assertEqual(style.tex("50% & #1_a"), r"50\% \& \#1\_a")

    def test_math_is_left_alone(self):
        self.assertEqual(style.tex("x_k in $x_k^{2}$ 5%"), r"x\_k in $x_k^{2}$ 5\%")

    def test_percent_follows_usetex(self):
        style.use()
        self.assertFalse(mpl.rcParams["text.usetex"])  # SIMOPT_TEX=0
        self.assertEqual(style.percent(0.0387, 1), "3.9%")
        mpl.rcParams["text.usetex"] = True
        try:
            self.assertEqual(style.percent(0.5), r"50\%")
        finally:
            mpl.rcParams["text.usetex"] = False


class Encoding(unittest.TestCase):
    def test_methods_keep_their_colour(self):
        self.assertEqual(style.encoding("IBFGS")["color"], style.PALETTE[2])
        self.assertEqual(style.encoding("gd")["color"], style.PALETTE[0])

    def test_unknown_keys_use_the_index(self):
        e = style.encoding("other", 4)
        self.assertEqual((e["color"], e["marker"]), (style.PALETTE[4], style.MARKERS[4]))


def _write_snapshots(path: Path, ks, rows=5, cols=1, nz=2):
    x = np.linspace(0.0, 1.0, rows)
    with open(path / "snapshots.csv", "w") as f:
        f.write(f"# rows={rows} cols={cols} nz={nz} column-major\n")
        f.write(",".join(f"{v:.6g}" for v in x) + "\n")
        for j, k in enumerate(ks):
            u = np.full(rows * cols, float(j))
            z = np.arange(nz) + k
            vals = [k, 1e-3 * (j + 1), 10.0 ** -j, 10.0 ** (-j - 1), *z, *u]
            f.write(",".join(f"{v:.10g}" for v in vals) + "\n")


class Snapshots(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_read_1d(self):
        _write_snapshots(self.dir, [0, 1, 2, 3, 6, 10])
        s = animate.read_snapshots(self.dir)
        self.assertEqual(list(s.k), [0, 1, 2, 3, 6, 10])
        self.assertEqual(s.u.shape, (6, 5))
        self.assertEqual(s.z.shape, (6, 2))
        np.testing.assert_allclose(s.u[3], 3.0)
        np.testing.assert_allclose(s.z[4], [6.0, 7.0])

    def test_read_2d_is_column_major(self):
        _write_snapshots(self.dir, [0, 4], rows=3, cols=4)
        s = animate.read_snapshots(self.dir)
        self.assertEqual(s.u.shape, (2, 4, 3))

    def test_timeline_is_monotone_and_spans_every_snapshot(self):
        _write_snapshots(self.dir, [0, 1, 2, 3, 6, 10, 18, 32])
        s = animate.read_snapshots(self.dir)
        t = animate.timeline(s, 90)
        self.assertEqual(len(t), 90)
        self.assertTrue(np.all(np.diff(t) >= -1e-12))
        self.assertAlmostEqual(t[0], 0.0)
        self.assertAlmostEqual(t[-1], len(s.k) - 1.0)

    def test_timeline_of_one_snapshot(self):
        _write_snapshots(self.dir, [0])
        s = animate.read_snapshots(self.dir)
        np.testing.assert_array_equal(animate.timeline(s, 5), np.zeros(5))


class Interpolation(unittest.TestCase):
    def test_ease_has_flat_ends(self):
        self.assertEqual(animate._ease(0.0), 0.0)
        self.assertEqual(animate._ease(1.0), 1.0)
        h = 1e-4
        self.assertLess(animate._ease(h) / h, 1e-6)
        self.assertLess((1 - animate._ease(1 - h)) / h, 1e-6)
        t = np.linspace(0, 1, 101)
        self.assertTrue(np.all(np.diff(animate._ease(t)) >= 0))

    def test_lerp(self):
        a = np.array([[0.0, 0.0], [2.0, 4.0], [3.0, 3.0]])
        np.testing.assert_allclose(animate._lerp(a, 0.5), [1.0, 2.0])
        np.testing.assert_allclose(animate._lerp(a, 2.0), [3.0, 3.0])
        self.assertAlmostEqual(float(animate._loglerp(np.array([1e-2, 1e-4]), 0.5)), 1e-3)

    def test_sci(self):
        self.assertEqual(animate._sci(9.996e-7), r"1.00\times 10^{-6}")
        self.assertEqual(animate._sci(3.78e-1), r"3.78\times 10^{-1}")
        self.assertEqual(animate._sci(0.0), "0")



@unittest.skipUnless(importlib.util.find_spec("numba"), "numba not installed (simopt-analysis[volume])")
class Volume(unittest.TestCase):
    def setUp(self):
        from simopt_analysis import volume
        self.v = volume
        self.camera = volume.Camera(np.array([1.0, 0.5, 0.5]), azimuth=-110.0, elevation=20.0, distance=4.5)
        self.lut = np.linspace([0.8, 0.9, 1.0], [0.0, 0.2, 0.6], 16)

    def render(self, u, **kw):
        return self.v.render(u, (2.0, 1.0, 1.0), self.camera, 160, 100, self.lut, 1.0, **kw)

    def test_empty_box_is_paper_and_ground(self):
        img = self.render(np.zeros((16, 8, 8)))
        colours = np.unique(np.round(img.reshape(-1, 3), 3), axis=0)
        self.assertEqual(len(colours), 2)

    def test_smoke_shows_where_it_is_and_shades_the_ground(self):
        u = np.zeros((16, 8, 8))
        u[4:6, 3:5, 5:7] = 1.0
        img, empty = self.render(u), self.render(np.zeros_like(u))
        (x, y, _), = self.camera.project([(0.625, 0.5, 0.75)], 160, 100)[0]
        self.assertLess(img[int(y), int(x)].mean(), empty[int(y), int(x)].mean() - 0.05)
        (x, y, _), = self.camera.project([(0.625, 0.5, 0.0)], 160, 100)[0]
        self.assertLess(img[int(y), int(x)].mean(), empty[int(y), int(x)].mean() - 0.02)

    def test_smoke_veils_only_the_markers_behind_it(self):
        u = np.ones((16, 8, 8))
        eye = self.camera.frame()[0]
        for p, veiled in (((1.0, 1.0, 0.5), True), (tuple(eye + 0.5 * (np.array([1.0, 0.5, 0.5]) - eye)), False)):
            m = self.v.Markers()
            m.sphere(p, (1.0, 0.0, 0.0), 6.0)
            (x, y, _), = self.camera.project([p], 160, 100)[0]
            red = self.render(u, markers=m)[int(y), int(x)]
            self.assertEqual(bool(red[0] - red[2] < 0.7), veiled, p)


if __name__ == "__main__":
    unittest.main()
