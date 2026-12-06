"""E11 - inexact vs exact gradients, with the exact gradient computed two ways.

The thesis compares the inexact methods (ARTEA) with the exact ones whose gradient comes from the
same iterative solvers run to a fixed tight tolerance: that models a problem too large to be
factorized, where an "exact" gradient means expensive solves. A fair question: on problems that
CAN be factorized, is it cheaper to compute the exact gradient by a direct solver at every iterate
than to run the inexact method? Three oracles, the same descent direction and stopping rule:

    inexact          ARTEA with the certified gamma (the recommended preset)
    exact_iterative  fixed tolerance tau_R = tau_psi (the thesis GD baseline)
    exact_direct     the problem's direct solver at every iterate (Problem::solveExact:
                     Thomas / pivoted LU for 1-D, banded LU or the sine transform for 2-D)

for BFGS-type directions on every problem (IBFGS / BFGS) and for steepest descent (IGD / GD) on the
two thesis problems. The theory step t = factor(zeta) / L depends on the zeta of H.12: an exact
oracle (zeta = 0) takes a longer step than the inexact one, which changes the path (for IBFGS, how
often its direction is rejected). So each exact oracle also runs with the inexact run's zeta in
the step rule (`*_same_step`): the same steps, so the difference is the cost of the gradients.
Short cases are run `REPEATS` times and the fastest wall time is kept. Every run records the exact
gradient norm at its final point (by the direct solver), so all are checked against the same
criterion.

    python experiments/e11_exact_vs_inexact.py [--quick | --figure]
writes runs/experiments/e11_exact_vs_inexact/{results.csv, speedups.csv, e11_times.png}."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

from common import ROOT, base, executable, out_dir, style, sweep

REPEATS = 3
QUICK = "--quick" in sys.argv

# (case name, configuration, direction methods); thesis problems at the thesis grid sizes
THESIS = [(f"{p}_M{M}", base(p, "ibfgs", M, max_time=600)) for p in ("ode", "laplace") for M in (32, 64)]
GALLERY = ["beam", "heat_source", "plume", "conductivity", "reaction", "ode_experiments"]


def gallery_cfg(name: str) -> dict:
    cfg = json.loads((ROOT / "configs" / "gallery" / f"{name}.json").read_text())
    cfg.pop("output", None)
    cfg["stop"] = dict(cfg.get("stop", {}), max_time=600)
    cfg["output"] = {"fields": False, "every": 0}
    return cfg


def variants(cfg: dict, steepest: bool, zeta: float | None = None) -> dict[str, dict]:
    """The oracles over the same direction and stop rule; with `zeta`, the exact ones with that
    zeta in the step rule (the steps of the inexact run)."""
    floor = cfg.get("oracle", {}).get("floor_R", 1e-9)
    copy = lambda: json.loads(json.dumps(cfg))  # noqa: E731
    exact = "gd" if steepest else "ibfgs"
    if zeta is None:
        inexact = copy()
        inexact["method"] = "igd" if steepest else "ibfgs"
        return {"inexact": inexact}
    out = {}
    for suffix, z in (("", None), ("_same_step", zeta)):
        it, di = copy(), copy()
        for c in (it, di):
            c["method"] = exact
            if z is not None:
                c["step"] = dict(c.get("step", {}), zeta=z)
        it["oracle"] = {"type": "fixed_tolerance", "tau_R": floor, "tau_psi": floor}
        di["oracle"] = {"type": "direct"}
        out["exact_iterative" + suffix] = it
        out["exact_direct" + suffix] = di
    return out


def cases():
    out = []
    for name, cfg in THESIS:
        out.append((name, "bfgs", cfg))
        out.append((name, "steepest", cfg))
    for g in GALLERY:
        out.append((g, "bfgs", gallery_cfg(g)))
    if QUICK:
        out = [c for c in out if c[0] in ("ode_M32", "laplace_M32", "reaction", "beam")]
    return out


def run():
    exe = executable()
    root = out_dir("e11_exact_vs_inexact")
    rows = []
    for name, direction, cfg in cases():
        steep = direction == "steepest"
        todo = list(variants(cfg, steep).items())
        zeta = None
        while todo:
            oracle, c = todo.pop(0)
            best = None
            for rep in range(REPEATS):
                r = sweep.run_one(exe, c, {}, root / f"{name}_{direction}", repeat=rep, tag=oracle)
                if best is None or r["seconds"] < best["seconds"]:
                    best = r
                if r["seconds"] > 20:  # long runs: one is enough
                    break
            if oracle == "inexact":
                run = json.loads((Path(best["path"]) / "run.json").read_text())
                zeta = run["config"]["step"].get("zeta_value")
                todo += list(variants(cfg, steep, zeta if zeta is not None else 0.0).items())
            best.update(case=name, direction=direction, oracle=oracle)
            rows.append(best)
            print(f"{name:16s} {direction:8s} {oracle:16s} {best['stop']:12s} {best['iterations']:7d} it "
                  f"{best['seconds']:9.4g} s  |grad F| = {best['ref_grad_norm']:.2e}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(root / "results.csv", index=False)
    return df, root


def summarize(df: pd.DataFrame, root):
    t = df.pivot_table(index=["case", "direction"], columns="oracle", values="seconds", sort=False)
    for col in [c for c in t.columns if c.startswith("exact")]:
        t[col + "/inexact"] = t[col] / t["inexact"]
    t.to_csv(root / "speedups.csv")
    with pd.option_context("display.width", 200, "display.float_format", "{:.3g}".format):
        print(t.to_string())
    return t


PRETTY = {"ode": "ODE", "laplace": "Laplace", "beam": "beam", "heat_source": "heat source", "plume": "plume",
          "conductivity": "conductivity", "reaction": "reaction", "ode_experiments": "ODE, 3 experiments"}


def label(case: str, direction: str) -> str:
    head, _, m = case.rpartition("_M")
    name = f"{PRETTY[head]}, $M = {m}$" if head in ("ode", "laplace") else PRETTY[case]
    return f"{name} ({'BFGS' if direction == 'bfgs' else 'GD'})"


def figure(df: pd.DataFrame, t: pd.DataFrame, root):
    import matplotlib.pyplot as plt
    import numpy as np

    style.use()
    y = np.arange(len(t))
    fig, ax = plt.subplots(figsize=(7.2, 0.46 * len(t) + 1.4))
    cols = [("inexact", r"inexact (ARTEA, certified $\gamma$)", style.PALETTE[0]),
            ("exact_iterative", "exact, iterative solvers at a fixed tolerance (thesis)", style.PALETTE[1]),
            ("exact_direct", "exact, direct solver", style.PALETTE[2]),
            ("exact_direct_same_step", "exact, direct solver, steps of the inexact run", style.PALETTE[3])]
    h = 0.2
    stopped = df[df["stop"] != "converged"].set_index(["case", "direction", "oracle"]).index
    for k, (col, lab, colour) in enumerate(cols):
        ax.barh(y + (k - 1.5) * h, t[col], height=h * 0.92, color=colour, label=lab)
        for i, key in enumerate(t.index):
            if (*key, col) in stopped:
                ax.annotate("time limit", (t[col].iloc[i], y[i] + (k - 1.5) * h), xytext=(3, 0),
                            textcoords="offset points", va="center", fontsize="x-small")
    ax.set_xscale("log")
    ax.set_yticks(y, [label(c, d) for c, d in t.index])
    ax.invert_yaxis()
    ax.set_ylim(len(t) - 0.5, -0.5)
    ax.set_xlabel("wall time to the stopping criterion (s)")
    fig.legend(*ax.get_legend_handles_labels(), loc="outside upper center", ncol=2, frameon=False,
               fontsize="small")
    fig.savefig(root / "e11_times.png")
    plt.close(fig)


if __name__ == "__main__":
    if "--figure" in sys.argv:  # redraw from results.csv
        root = out_dir("e11_exact_vs_inexact")
        df = pd.read_csv(root / "results.csv")
    else:
        df, root = run()
    t = summarize(df, root)
    figure(df, t, root)
