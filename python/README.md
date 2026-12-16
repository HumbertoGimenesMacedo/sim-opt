# simopt-analysis

Reads SimOpt run directories (`run.json`, `iterations.csv`, `measurements.csv`, `field_u.csv`,
`snapshots.csv`) and produces publication-quality figures and animations.

* Every label is typeset by LaTeX (`text.usetex`, Latin Modern, amsmath) when `latex` and `dvipng`
  are installed (TeX Live or MiKTeX are found even when not on `PATH`); otherwise mathtext with
  Computer Modern. `SIMOPT_TEX=0` selects mathtext on purpose.
* Vector PDF with embedded fonts plus 600 dpi PNG; Okabe-Ito colours with redundant markers and
  dashes (safe for colour-vision deficiency and greyscale print).
* 3-D states are volume-rendered (`pip install -e "python[volume]"`, which adds numba): the gas and
  its shadow, the sensors, the parameters on their way to the solution. `animate(..., stills=[0, 0.5,
  1])` writes a few frames for a quick look.
* Animations of a run written with `output.snapshots > 0`: 1080p MP4 and a size-budgeted GIF
  (needs `ffmpeg`).

```bash
pip install -e python
simopt-analysis summary runs/thesis/*
simopt-analysis plot runs/thesis/ode_* --out figures/
simopt-analysis animate runs/laplace_ibfgs_M64 --seconds 12
```

```python
from simopt_analysis import figures, style
from simopt_analysis.io import load_runs

style.use()
runs = load_runs("runs/thesis/ode_*")
fig = figures.convergence(runs, x="time")
style.save(fig, "figures/ode_convergence")
```

`simopt_analysis.sweep` runs parameter grids through the `simopt` executable (sequentially, so
timings are comparable) and collects one row per run.

Tests: `python -m unittest discover -s python/tests` (set `SIMOPT_EXE` to the built executable to
include the end-to-end tests, which run small problems and draw every figure type).
