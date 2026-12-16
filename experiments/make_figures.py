"""The figures of README.md and docs/: run what is missing, then draw everything into docs/figures.

    python experiments/validate.py     # thesis vs recommended, 24 runs (needed first)
    python experiments/make_figures.py      # H.12 check runs + every figure
    python experiments/make_figures.py --videos   # also the animations (docs/media, needs ffmpeg)

Inputs: $SIMOPT_RUNS/validation (validate.py), $SIMOPT_RUNS/gallery (made here) and, for the
parameter-study figure, $SIMOPT_RUNS/experiments/e09d_certified_grid/results_laplace_ode.csv (e09d, optional)."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pandas as pd

from common import ROOT, base, executable, style, sweep
from simopt_analysis import figures as F  # noqa: E402
from simopt_analysis.io import load_run  # noqa: E402

RUNS = Path(os.environ.get("SIMOPT_RUNS", ROOT / "runs"))
FIGS = Path(os.environ.get("SIMOPT_FIGURES", ROOT / "docs" / "figures"))
NAME = {"ode": "ODE", "laplace": "Laplace"}


def val(preset, prob, meth, M):
    return load_run(RUNS / "validation" / preset / f"{prob}_{meth}_M{M}")


def labelled(run, label):
    run.record["config"]["label"] = label
    return run


def h12_runs(exe):
    """Same case and the same zeta: the calibrated controller (probes + feedback) against the
    certified one (exact error constants), checking ||g~ - grad F|| at every recorded iteration."""
    groups = []
    for prob, meth in (("laplace", "igd"), ("laplace", "ibfgs"), ("ode", "igd")):
        cfg = base(prob, meth, 32, max_time=600)
        cfg["output"] = {"fields": False, "every": "auto", "check_h12_every": 1}
        d = RUNS / "gallery" / "h12" / f"{prob}_{meth}_M32"
        cert = sweep.run_one(exe, cfg, {}, d, tag="certified")
        safety = load_run(cert["path"]).config["oracle"]["gamma"]["zeta_safety"]
        cal = dict(cfg, oracle={"gamma": {"type": "calibrated", "zeta_safety": safety}})
        cal = sweep.run_one(exe, cal, {}, d, tag="calibrated")
        groups.append((f"{NAME[prob]} {meth.upper()}, $M = 32$",
                       [("calibrated " + style.GAMMA, load_run(cal["path"])), ("certified " + style.GAMMA, load_run(cert["path"]))]))
    return groups


GALLERY = {"beam": "beam", "heat_source": "heat source", "plume": "plume",
           "conductivity": "conductivity", "reaction": "reaction", "ode_experiments": "ODE, 3 experiments"}


def h12_gallery_runs(exe):
    """The gallery problems, IBFGS as in configs/gallery: calibrated vs certified gamma at the
    same zeta, H.12 checked at every iteration against the exact gradient of the direct solver."""
    import json
    groups = []
    for prob, title in GALLERY.items():
        cfg = json.loads((ROOT / "configs" / "gallery" / f"{prob}.json").read_text())
        cfg["output"] = {"fields": False, "every": "auto", "check_h12_every": 1}
        d = RUNS / "gallery" / "h12_gallery" / prob
        cert = sweep.run_one(exe, cfg, {}, d, tag="certified")
        safety = load_run(cert["path"]).config["oracle"]["gamma"]["zeta_safety"]
        oracle = dict(cfg.get("oracle", {}), gamma={"type": "calibrated", "zeta_safety": safety})
        cal = sweep.run_one(exe, dict(cfg, oracle=oracle), {}, d, tag="calibrated")
        groups.append((title, [("calibrated " + style.GAMMA, load_run(cal["path"])),
                               ("certified " + style.GAMMA, load_run(cert["path"]))]))
    return groups


def videos(exe):
    """Snapshot runs (output.snapshots = 40 per decade of k) and their animations, MP4 + GIF."""
    from simopt_analysis.animate import animate
    media = Path(os.environ.get("SIMOPT_MEDIA", ROOT / "docs" / "media"))
    out = []
    for prob in ("ode", "laplace"):
        cfg = base(prob, "ibfgs", 32, max_time=600)
        cfg["output"] = {"fields": True, "snapshots": 40, "reference_gradient": False}
        row = sweep.run_one(exe, cfg, {}, RUNS / "gallery" / "videos", tag=f"{prob}_ibfgs_M32")
        out += animate(row["path"], media / f"{prob}_ibfgs")
    return out


def main():
    exe = executable()
    style.use()
    out = []
    save = lambda fig, name: out.extend(style.save(fig, FIGS / name))

    # speed-up dot plot and convergence small multiples (validate.py runs)
    df = pd.read_csv(RUNS / "validation" / "results.csv")
    import validate
    save(validate.speedup_figure(df), "speedup")
    for M in (32, 64):
        pairs = [[(val("recommended", p, m, M), val("thesis", p, m, M)) for m in ("gd", "igd", "ibfgs")]
                 for p in ("ode", "laplace")]
        titles = [[f"{NAME[p]} {style.CDOT} {m.upper()}" for m in ("gd", "igd", "ibfgs")] for p in ("ode", "laplace")]
        save(F.convergence_grid(pairs, titles, x="time", aspect=0.56), f"convergence_M{M}")

    # where the time goes (recommended, M = 64)
    runs = [labelled(val("recommended", p, m, 64), f"{NAME[p]} {m.upper()}")
            for p in ("ode", "laplace") for m in ("gd", "igd", "ibfgs")]
    save(F.cost_breakdown(runs, width="onehalf"), "cost_M64")

    # anatomy of a run: tolerances, residuals and gammas of ARTEA
    save(F.tolerances(val("recommended", "ode", "ibfgs", 32)), "artea_ode_ibfgs_M32")
    save(F.tolerances(val("recommended", "laplace", "igd", 32)), "artea_laplace_igd_M32")

    # final states with the measurements
    save(F.solution(val("recommended", "ode", "ibfgs", 64)), "solution_ode")
    save(F.solution(val("recommended", "laplace", "ibfgs", 64)), "solution_laplace")

    # H.12 at every iteration: certified vs calibrated gamma
    save(F.h12_ratio(h12_runs(exe), aspect=0.3), "h12")
    save(F.h12_ratio(h12_gallery_runs(exe), aspect=0.3, ncols=3), "h12_gallery")

    # parameter study E09d: zeta for certified gamma
    e09d = RUNS / "experiments" / "e09d_certified_grid" / "results_laplace_ode.csv"
    if e09d.exists():
        d = pd.read_csv(e09d)
        d["M"] = d["case"].str.extract(r"_M(\d+)").astype(int)
        d["kind"] = d["case"].str.replace(r"_M\d+", "", regex=True)
        z = "oracle.gamma.zeta_safety"
        igd = d[d.kind.str.endswith("_igd")].copy()
        igd["panel"] = igd.kind.map({"ode_igd": "ODE, IGD", "laplace_igd": "Laplace, IGD"})
        save(F.sweep_lines(igd, z, "M", panels="panel", xlabel=r"safety $s$ in $\zeta = s\,c_1'/c_2'$",
                           best={"ODE, IGD": 0.15, "Laplace, IGD": 0.3}, logx=True), "study_e09d_igd")
        ib = d[d.kind.str.endswith("_ibfgs") & (d.M == 64)].copy()
        ib["panel"] = ib.kind.map({"ode_ibfgs": "ODE, IBFGS, $M = 64$", "laplace_ibfgs": "Laplace, IBFGS, $M = 64$"})
        ib["$c_1'$"] = ib["direction.h8.c1p"]
        save(F.sweep_lines(ib, z, "$c_1'$", panels="panel", xlabel=r"safety $s$ in $\zeta = s\,c_1'/c_2'$", logx=True),
             "study_e09d_ibfgs")

    import matplotlib.pyplot as plt
    plt.close("all")
    if "--videos" in sys.argv:
        out += videos(exe)
    for p in out:
        print(p)


if __name__ == "__main__":
    main()
