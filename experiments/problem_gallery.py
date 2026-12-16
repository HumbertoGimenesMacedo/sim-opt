"""The gallery of inverse problems (examples/gallery): one IBFGS run per problem with snapshots,
its animation (docs/media/gallery/<problem>.mp4 and .gif) and a results table.

    python experiments/problem_gallery.py              # runs + videos (needs ffmpeg)
    python experiments/problem_gallery.py --no-videos  # runs and table only
    python experiments/problem_gallery.py leaks        # one problem (the table keeps the others)

Output: $SIMOPT_RUNS/gallery/problems/<problem>/ and docs/media/gallery/results.md."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

from common import ROOT, executable, sweep
from simopt_analysis.io import load_run  # noqa: E402

RUNS = Path(os.environ.get("SIMOPT_RUNS", ROOT / "runs")) / "gallery" / "problems"
MEDIA = Path(os.environ.get("SIMOPT_MEDIA", ROOT / "docs" / "media")) / "gallery"
PROBLEMS = ("beam", "heat_source", "plume", "conductivity", "reaction", "ode_experiments", "leaks")
# ARTEA floors about ten times the rounding level of each problem's residual (as configs/gallery)
FLOOR = {"heat_source": 1e-11}
# the 3-D problem: its own floors (the preset's), a finer grid for the video and fewer snapshots
EXTRA = {"leaks": {"problem": {"N": 48}, "stop": {"grad_tol": 1e-7, "max_time": 3600.0}, "output": {"snapshots": 30}}}


def main():
    exe = executable()
    videos = "--no-videos" not in sys.argv
    chosen = [a for a in sys.argv[1:] if not a.startswith("-")] or PROBLEMS
    rows = []
    for prob in chosen:
        cfg = {"preset": "recommended", "method": "ibfgs", "problem": {"type": prob},
               "oracle": {"floor_R": FLOOR.get(prob, 1e-12), "floor_psi": FLOOR.get(prob, 1e-12)},
               "stop": {"grad_tol": 1e-9, "max_time": 600.0},
               "output": {"fields": True, "snapshots": 40, "reference_gradient": False}}
        if prob in EXTRA:
            del cfg["oracle"]
            for section, values in EXTRA[prob].items():
                cfg[section].update(values)
        row = sweep.run_one(exe, cfg, {}, RUNS, tag=prob)
        run = load_run(row["path"])
        z = np.asarray(run.summary["z"], dtype=float) if "z" in run.summary else None
        zt = run.z_true
        err = float(np.max(np.abs(z - zt))) if z is not None and zt is not None else float("nan")
        rows.append((prob, run.title, run.record.get("tolerance_controller", ""), row, err))
        if videos:
            from simopt_analysis.animate import animate
            for p in animate(row["path"], MEDIA / prob, gif_width=800 if prob == "leaks" else 640):
                print(p)

    MEDIA.mkdir(parents=True, exist_ok=True)
    lines = ["| problem | gamma | stop | iterations | time (s) | solver sweeps | max abs(z - z_true) |",
             "|---|---|---|---:|---:|---:|---:|"]
    for prob, title, ctl, r, err in rows:
        gamma = "certified" if ctl.startswith("certified") else "calibrated"
        lines.append(f"| {title} (`{prob}`) | {gamma} | {r['stop']} | {r['iterations']:,} | {r['seconds']:.2f} | "
                     f"{r['state_iters'] + r['adjoint_iters']:,} | {err:.1e} |")
    table = MEDIA / "results.md"
    if len(chosen) < len(PROBLEMS) and table.exists():  # keep the rows of the other problems
        new = {prob: line for (prob, *_), line in zip(rows, lines[2:])}
        kept = {p: ln for p in PROBLEMS for ln in table.read_text().splitlines() if f"(`{p}`)" in ln}
        lines[2:] = [(kept | new)[p] for p in PROBLEMS if p in kept or p in new]
    (MEDIA / "results.md").write_text("\n".join(lines) + "\n", newline="\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
