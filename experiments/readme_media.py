"""The images of the README and the documentation site, drawn from real runs:

* docs/media/banner_{light,dark}.png   the title banner (the identifiable thesis ODE converging)
* docs/media/workflow_{light,dark}.png how a problem of your own meets SimOpt

    python experiments/readme_media.py            # both
    python experiments/readme_media.py banner     # one of: banner, workflow

The banner reads the snapshots of the gallery run of `ode_experiments`
($SIMOPT_RUNS/gallery/problems/ode_experiments, made by experiments/problem_gallery.py)."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from common import ROOT
from simopt_analysis import style
from simopt_analysis.animate import read_snapshots
from simopt_analysis.io import load_run

RUNS = Path(os.environ.get("SIMOPT_RUNS", ROOT / "runs")) / "gallery" / "problems"
MEDIA = ROOT / "docs" / "media"
BLUE, VERMILION, GREEN, PURPLE, ORANGE, SKY = style.PALETTE[0], style.PALETTE[1], style.PALETTE[2], \
    style.PALETTE[3], style.PALETTE[4], style.PALETTE[5]
CURVES = (BLUE, GREEN, PURPLE)
# GitHub's page colours, so the banner sits on the page in either theme
THEMES = {
    "light": dict(ink="#1f2328", muted="#59636e", faint="#d1d9e0", card="#f6f8fa", edge="#d1d9e0"),
    "dark": dict(ink="#f0f6fc", muted="#9198a1", faint="#3d444d", card="#151b23", edge="#3d444d"),
}


def _run_dir(problem: str) -> Path:
    found = sorted(RUNS.glob(f"{problem}/**/snapshots.csv"))
    if not found:
        sys.exit(f"no snapshots for {problem} under {RUNS}: run experiments/problem_gallery.py first")
    return found[-1].parent


def banner():
    run_dir = _run_dir("ode_experiments")
    s, run = read_snapshots(run_dir), load_run(run_dir)
    m = run.measurements
    x = s.x[:s.rows]
    style.use(base=15)
    mpl.rcParams["savefig.bbox"] = None  # keep the designed margins
    for theme, c in THEMES.items():
        fig = plt.figure(figsize=(14, 3.9), dpi=100)
        fig.patch.set_alpha(0.0)
        fig.text(0.03, 0.86, r"\textbf{SimOpt}", fontsize=62, color=c["ink"], va="top")
        fig.text(0.032, 0.45, "Optimization constrained by differential equations,", fontsize=21,
                 color=c["ink"], va="top")
        fig.text(0.032, 0.32, "with gradients that are never exact, and provably good enough.", fontsize=21,
                 color=c["ink"], va="top")
        fig.text(0.032, 0.14, r"ARTEA oracle $\cdot$ certified tolerances $\cdot$ IGDM-D descent $\cdot$ Python and C++",
                 fontsize=15.5, color=c["muted"], va="top")
        ax = fig.add_axes([0.625, 0.08, 0.35, 0.84])
        ax.set_axis_off()
        ax.patch.set_alpha(0.0)
        n = len(s.k)
        # the run as a fan of curves (the later iterates, fading in) closing on the measurements
        first = n // 5
        for i in range(first, n - 1):
            a = 0.05 + 0.35 * ((i - first) / (n - 1 - first)) ** 1.5
            for e in range(s.cols):
                ax.plot(x, s.u[i, e], color=CURVES[e], linewidth=1.1, alpha=a, zorder=1)
        for e in range(s.cols):
            ax.plot(x, s.u[-1, e], color=CURVES[e], linewidth=3.4, zorder=3, solid_capstyle="round")
        bg = "#ffffff" if theme == "light" else "#0d1117"
        ax.plot(m["x"], m["target"], "o", color=VERMILION, markersize=8, markeredgecolor=bg,
                markeredgewidth=1.5, zorder=4)
        lo, hi = min(s.u.min(), m["target"].min()), max(s.u.max(), m["target"].max())
        ax.set_xlim(x[0] - 0.01, x[-1] + 0.01)
        ax.set_ylim(lo - 0.04 * (hi - lo), hi + 0.04 * (hi - lo))
        out = MEDIA / f"banner_{theme}.png"
        fig.savefig(out, dpi=200, transparent=True)
        plt.close(fig)
        print(out)


def _card(ax, x0, y0, w, h, c, accent, num, title):
    ax.add_patch(FancyBboxPatch((x0, y0), w, h, boxstyle="round,pad=0,rounding_size=0.02",
                                facecolor=c["card"], edgecolor=accent, linewidth=2.0, zorder=1))
    ax.plot([x0 + 0.032], [y0 + h - 0.105], "o", markersize=25, color=accent, zorder=2)
    ax.text(x0 + 0.032, y0 + h - 0.108, rf"\textbf{{{num}}}", fontsize=16, color="white", ha="center",
            va="center", zorder=3)
    ax.text(x0 + 0.062, y0 + h - 0.105, title, fontsize=20, color=c["ink"], va="center", zorder=3)


def workflow():
    style.use(base=15)
    mpl.rcParams["savefig.bbox"] = None  # keep the designed margins
    for theme, c in THEMES.items():
        fig = plt.figure(figsize=(12, 4.3), dpi=100)
        fig.patch.set_alpha(0.0)
        ax = fig.add_axes([0, 0, 1, 1])
        ax.set_axis_off()
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        y, h = 0.05, 0.90
        cards = [(0.01, 0.255, BLUE, 1, "Your equations"), (0.30, 0.255, GREEN, 2, "Check the adjoint"),
                 (0.59, 0.40, VERMILION, 3, r"\texttt{simopt::minimize}")]
        for x0, w, col, num, title in cards:
            _card(ax, x0, y, w, h, c, col, num, title)
        body = {
            0: [r"state $\;\mathbf{A}(\mathbf{z})\,\mathbf{u}(\mathbf{z}) = \mathbf{b}(\mathbf{z})$",
                r"adjoint $\;\mathbf{A}(\mathbf{z})^{\top}\boldsymbol{\psi}(\mathbf{z})$",
                r"$\qquad\quad = \nabla_{\mathbf{y}} F\big(\mathbf{z}, \mathbf{u}(\mathbf{z})\big)$",
                r"objective, gradient, solvers"],
            1: [r"\texttt{simopt::checkGradient}", r"vs finite differences", r"\texttt{simopt::taylorTest}",
                r"remainder $O(\varepsilon^2)$"],
        }
        for k, (x0, w, *_rest) in enumerate(cards[:2]):
            for j, ln in enumerate(body[k]):
                ax.text(x0 + 0.02, y + h - 0.28 - 0.15 * j, ln, fontsize=15.5, color=c["muted"], va="top")
        x0 = cards[2][0]
        rows = [(r"\textbf{ARTEA}", r"tolerance of each solve"), (r"\textbf{certified} $\gamma$", r"gradient error $\le \zeta\,\|\nabla\widetilde{F}(\mathbf{z}_k)\|$"),
                (r"\textbf{IGDM-D}", r"IGD, BFGS or yours"), (r"\textbf{result}", r"$\mathbf{z}^*$, records, figures, videos")]
        for j, (a, b) in enumerate(rows):
            yy = y + h - 0.28 - 0.15 * j
            ax.text(x0 + 0.02, yy, a, fontsize=15.5, color=c["ink"], va="top")
            ax.text(x0 + 0.155, yy, b, fontsize=15.5, color=c["muted"], va="top")
        for xa, xb in ((0.265, 0.30), (0.555, 0.59)):
            ax.add_patch(FancyArrowPatch((xa + 0.003, y + h / 2), (xb - 0.003, y + h / 2), arrowstyle="-|>",
                                         mutation_scale=20, color=c["muted"], linewidth=1.8, zorder=4))
        out = MEDIA / f"workflow_{theme}.png"
        fig.savefig(out, dpi=200, transparent=True)
        plt.close(fig)
        print(out)


if __name__ == "__main__":
    which = sys.argv[1:] or ["banner", "workflow"]
    for w in which:
        globals()[w]()
