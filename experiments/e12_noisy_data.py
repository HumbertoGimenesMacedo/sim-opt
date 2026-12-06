"""E12 - noisy data: no regularization, early stopping and Tikhonov, both by the discrepancy principle.

The data of each gallery problem get Gaussian noise of relative level sigma (data.noise: each datum
plus sigma * max|d| * N(0, 1)), whose norm delta the run records. Four ways to solve, IBFGS with
certified gamma as in configs/gallery:

    none          minimize the misfit to the gradient tolerance (fits the noise)
    early         stop at the first iterate with ||P u(z_k) - d|| <= tau delta (stop.discrepancy)
    tikhonov_I    F~(z) + alpha ||z - z0||^2, alpha by Morozov (the largest of 1, 1/2, 1/4, ... whose
                  minimizer satisfies the same inequality; regularization.alpha = "discrepancy")
    tikhonov_D    the same with first differences, alpha ||D (z - z0)||^2 (penalizes oscillation)

tau = 1.1. Part 1: the six gallery problems as designed (small, identifiable) at sigma = 1 %, one noise
sample. Part 2: an ill-posed variant, the conductivity of a bar with log k on 9 hat nodes instead of
5, for sigma = 0.1 % ... 5 %, SEEDS samples each, and the alpha path of one sample.
Error: ||z - z_true|| / ||z_true||.

    python experiments/e12_noisy_data.py [--quick | --figure]
writes runs/experiments/e12_noisy_data/{gallery.csv, conductivity.csv, path.csv} and docs/figures/noisy_data.{pdf,png}."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from common import ROOT, executable, out_dir, style, sweep
from simopt_analysis.io import load_run

QUICK = "--quick" in sys.argv
GALLERY = ["beam", "heat_source", "plume", "conductivity", "reaction", "ode_experiments"]
VARIANTS = {
    "none": {},
    "early": {"stop.discrepancy": True},
    "tikhonov_I": {"regularization.alpha": "discrepancy"},
    "tikhonov_D": {"regularization.alpha": "discrepancy", "regularization.operator": "first_difference"},
}
LABEL = {"none": "no regularization", "early": "early stopping (discrepancy)",
         "tikhonov_I": r"Tikhonov, $\mathbf{L} = \mathbf{I}$", "tikhonov_D": r"Tikhonov, $\mathbf{L} = \mathbf{D}$"}
LEVELS = [0.001, 0.0025, 0.005, 0.01, 0.02, 0.05]
SEEDS = 3 if QUICK else 10
FIGS = Path(os.environ.get("SIMOPT_FIGURES", ROOT / "docs" / "figures"))


def fine_conductivity() -> dict:
    """conductivity with 9 hat nodes: a smooth log k the data no longer determine stably"""
    n = 9
    zt = [round(0.6 * np.sin(2 * np.pi * j / (n - 1)) * np.exp(-j / (n - 1)) + 0.2 * np.cos(np.pi * j / (n - 1)), 6)
          for j in range(n)]
    cfg = gallery_cfg("conductivity")
    cfg["problem"] = dict(cfg["problem"], z_true=zt)
    cfg["z0"] = [0.0] * n
    return cfg


def gallery_cfg(name: str) -> dict:
    cfg = json.loads((ROOT / "configs" / "gallery" / f"{name}.json").read_text())
    cfg.pop("output", None)
    cfg["stop"] = dict(cfg.get("stop", {}), max_time=600)
    cfg["output"] = {"fields": False, "iterations": False, "reference_gradient": False}
    return cfg


def z_true(run) -> np.ndarray:
    v = dict(run.record["problem"]) if isinstance(run.record["problem"], list) else run.record["problem"]
    z = v["z_true"]
    return np.asarray(json.loads(z) if isinstance(z, str) else z, float)


def row_of(r: dict, **extra) -> dict:
    run = load_run(r["path"])
    z = np.asarray(run.summary["z"], float)
    zt = z_true(run)
    reg = run.record["config"].get("regularization", {})
    return dict(extra, error=float(np.linalg.norm(z - zt) / np.linalg.norm(zt)), iterations=r["iterations"],
                seconds=r["seconds"], stop=r["stop"], alpha=reg.get("alpha_value"),
                residual=run.record.get("data_residual"), delta=run.record.get("data", {}).get("delta"),
                steps=len(run.record.get("discrepancy", {}).get("path", [])), path=r["path"])


def run_all(exe, root):
    rows = []
    for g in GALLERY if not QUICK else ["conductivity", "reaction"]:
        cfg = gallery_cfg(g)
        for v, params in VARIANTS.items():
            r = sweep.run_one(exe, cfg, dict(params, **{"data.noise": 0.01, "data.seed": 1}), root / "gallery" / g, tag=v)
            rows.append(row_of(r, problem=g, variant=v))
            print(f"{g:16s} {v:12s} error {rows[-1]['error']:.3g}  {r['iterations']} it  {r['seconds']:.3g} s", flush=True)
    gal = pd.DataFrame(rows)
    gal.to_csv(root / "gallery.csv", index=False)

    rows = []
    cfg = fine_conductivity()
    for level in LEVELS:
        for seed in range(1, SEEDS + 1):
            for v, params in VARIANTS.items():
                r = sweep.run_one(exe, cfg, dict(params, **{"data.noise": level, "data.seed": seed}),
                                  root / "conductivity9", tag=f"{v}_s{level:g}_seed{seed}")
                rows.append(row_of(r, level=level, seed=seed, variant=v))
        print(f"conductivity sigma = {level:g}: done", flush=True)
    cond = pd.DataFrame(rows)
    cond.to_csv(root / "conductivity.csv", index=False)

    # the alpha path of one sample at 1 %: every alpha of the sequence down to 2^-24, minimized
    # with continuation, to show where Morozov's alpha falls
    path = []
    for v in ("tikhonov_I", "tikhonov_D"):
        params = dict(VARIANTS[v], **{"data.noise": 0.01, "data.seed": 1, "regularization.alpha0": 1.0})
        sel = sweep.run_one(exe, cfg, params, root / "path9", tag=f"{v}_selected")
        chosen = load_run(sel["path"]).record["config"]["regularization"]["alpha_value"]
        for j in range(0, 25):
            a = 2.0 ** -j
            fixed = {k: val for k, val in params.items() if k != "regularization.alpha"}
            r = sweep.run_one(exe, cfg, dict(fixed, **{"regularization.alpha": a}), root / "path9", tag=f"{v}_a{j}")
            path.append(row_of(r, variant=v, j=j, alpha_fixed=a, chosen=chosen))
    pth = pd.DataFrame(path)
    pth.to_csv(root / "path.csv", index=False)
    return gal, cond, pth


def figure(cond: pd.DataFrame, pth: pd.DataFrame):
    import matplotlib.pyplot as plt

    style.use()
    fig, axes = style.figure("double", aspect=0.36, ncols=3)
    colours = {v: style.PALETTE[i] for i, v in enumerate(VARIANTS)}
    markers = {v: style.MARKERS[i] for i, v in enumerate(VARIANTS)}

    ax = axes[0]
    for v in VARIANTS:
        d = cond[cond.variant == v].groupby("level")["error"]
        med, lo, hi = d.median(), d.quantile(0.25), d.quantile(0.75)
        ax.fill_between(med.index, lo, hi, color=colours[v], alpha=0.15, linewidth=0)
        ax.plot(med.index, med, color=colours[v], marker=markers[v], markersize=3.6, markerfacecolor="white",
                markeredgewidth=0.9, linewidth=1.0, label=LABEL[v])
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"noise level $\sigma$")
    ax.set_ylabel(r"$\|\mathbf{z} - \mathbf{z}_{\mathrm{true}}\|_2 / \|\mathbf{z}_{\mathrm{true}}\|_2$")
    ax.set_title(f"conductivity, 9 hats: median of {SEEDS} samples", loc="left", fontsize="medium")
    ax.legend(loc="upper left", fontsize="x-small", frameon=False)

    for ax, col, ylab in ((axes[1], "residual", r"$\|\mathbf{P}\mathbf{u}(\mathbf{z}_\alpha) - \mathbf{d}^\delta\|_2$"),
                          (axes[2], "error", r"$\|\mathbf{z}_\alpha - \mathbf{z}_{\mathrm{true}}\|_2 / \|\mathbf{z}_{\mathrm{true}}\|_2$")):
        for v in ("tikhonov_I", "tikhonov_D"):
            d = pth[pth.variant == v].sort_values("alpha_fixed")
            ax.plot(d.alpha_fixed, d[col], color=colours[v], linewidth=1.0, marker=markers[v], markersize=2.8,
                    markerfacecolor="white", markeredgewidth=0.8, label=LABEL[v])
            a = d.chosen.iloc[0]
            sel = d[np.isclose(d.alpha_fixed, a)]
            ax.plot(sel.alpha_fixed, sel[col], linestyle="none", marker=markers[v], markersize=6, color=colours[v])
        if col == "residual":
            t = 1.1 * pth.delta.iloc[0]
            ax.axhline(t, color=style.INK, linewidth=0.7)
            ax.annotate(r"$\tau\delta$", (0.02, t), xycoords=("axes fraction", "data"), xytext=(0, 3),
                        textcoords="offset points", fontsize="x-small", color=style.INK_MUTED)
            ax.set_title(r"discrepancy, $\sigma = 1\,\%$", loc="left", fontsize="medium")
        else:
            ax.set_title(r"error, $\sigma = 1\,\%$", loc="left", fontsize="medium")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel(r"$\alpha$")
        ax.set_ylabel(ylab)
    from matplotlib.lines import Line2D
    handles, labels = axes[1].get_legend_handles_labels()
    handles.append(Line2D([], [], linestyle="none", marker="o", markersize=6, color=style.INK_MUTED))
    labels.append(r"Morozov's $\alpha$ (filled)")
    axes[1].legend(handles, labels, loc="upper left", fontsize="x-small", frameon=False)
    out = style.save(fig, FIGS / "noisy_data")
    plt.close(fig)
    return out


def summary(gal: pd.DataFrame, cond: pd.DataFrame):
    t = gal.pivot_table(index="problem", columns="variant", values="error", sort=False)[list(VARIANTS)]
    it = gal.pivot_table(index="problem", columns="variant", values="iterations", sort=False)[list(VARIANTS)]
    with pd.option_context("display.width", 200, "display.float_format", "{:.3g}".format):
        print(t.to_string())
        print(it.to_string())
        print(cond.groupby(["level", "variant"])["error"].median().unstack()[list(VARIANTS)].to_string())


if __name__ == "__main__":
    root = out_dir("e12_noisy_data")
    if "--figure" in sys.argv:  # redraw from the CSV files
        gal, cond, pth = (pd.read_csv(root / f) for f in ("gallery.csv", "conductivity.csv", "path.csv"))
    else:
        gal, cond, pth = run_all(executable(), root)
    summary(gal, cond)
    for p in figure(cond, pth):
        print(p)
