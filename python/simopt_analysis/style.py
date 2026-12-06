"""Publication style shared by every figure and animation.

* Every label is typeset by LaTeX (text.usetex; Latin Modern with amsmath, the look of the thesis'
  mathematics). Without a LaTeX installation the figures fall back to mathtext with Computer Modern
  and a warning; SIMOPT_TEX=0 selects mathtext on purpose (continuous integration, quick drafts).
* Okabe-Ito colours in a fixed order validated for colour-vision deficiency (OKLab dE >= 7.6 for
  every pair under protan, deutan and tritan simulation), and a redundant marker/line style per
  series, so identity never relies on colour alone (print, greyscale, CVD).
* Vector PDF plus a 600 dpi PNG for every figure."""
from __future__ import annotations

import os
import shutil
import warnings
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt

# fixed categorical order; colour follows the entity, never its rank
PALETTE = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9"]
MARKERS = ["o", "s", "^", "D", "v", "P"]
DASHES = ["-", "--", "-.", ":", (0, (5, 1)), (0, (3, 1, 1, 1, 1, 1))]
INK, INK_MUTED, GRID = "#1a1a1a", "#555555", "#e3e3e3"

# methods keep the same colour in every figure
METHOD_INDEX = {"gd": 0, "igd": 1, "ibfgs": 2}

# widths in inches for common layouts
WIDTH = {"single": 3.4, "onehalf": 5.0, "double": 7.0, "thesis": 6.1}

TEX_PREAMBLE = (r"\usepackage[T1]{fontenc}\usepackage{lmodern}\usepackage{amsmath}"
                r"\usepackage{amssymb}")

# typographic symbols that work with and without LaTeX
TIMES, CDOT, GAMMA = r"$\times$", r"$\cdot$", r"$\gamma$"
# Notation shared by every label (figures, animations, README): vectors in bold (the iterate
# z_k, the initial guess z_0, the optimum z^*; its scalar components z_0 ... z_7 stay upright
# italic), every function written with its arguments, Euclidean norms with subscript 2 and
# delimiters sized to their content. Inexact quantities carry the thesis' marks: the computed
# objective \widetilde{F}(z_k) and the inexact gradient \overline{\nabla}\widetilde{F}(z_k); the
# exact gradient of the reduced objective \widetilde{F}(z) = F(z, u(z)) is \nabla\widetilde{F}(z_k).
ZK, Z0, ZSTAR = r"\mathbf{z}_k", r"\mathbf{z}_0", r"\mathbf{z}^*"
GRAD_NORM = r"$\left\|\overline{\nabla}\widetilde{F}(\mathbf{z}_k)\right\|_2$"
OBJECTIVE = r"$\widetilde{F}(\mathbf{z}_k)$"
H12_RATIO = (r"$\dfrac{\left\|\overline{\nabla}\widetilde{F}(\mathbf{z}_k) - \nabla\widetilde{F}(\mathbf{z}_k)\right\|_2}"
             r"{\zeta \left\|\nabla\widetilde{F}(\mathbf{z}_k)\right\|_2}$")


def encoding(key, index: int | None = None) -> dict:
    """Colour, marker and dash for a series. Known methods have fixed slots."""
    i = METHOD_INDEX.get(str(key).lower(), index if index is not None else 0) % len(PALETTE)
    return dict(color=PALETTE[i], marker=MARKERS[i], linestyle=DASHES[i])


def find_tex() -> bool:
    """True if latex and dvipng are reachable; puts an installed TeX Live / MiKTeX bin directory
    on PATH when they are installed but not on it (or the one named by SIMOPT_TEX_BIN)."""
    if shutil.which("latex") and shutil.which("dvipng"):
        return True
    cands = [os.environ.get("SIMOPT_TEX_BIN", "")]
    for root in ("C:/texlive", "/usr/local/texlive", os.path.expanduser("~/texlive")):
        if os.path.isdir(root):
            for year in sorted(os.listdir(root), reverse=True):
                b = os.path.join(root, year, "bin")
                if os.path.isdir(b):
                    cands += [os.path.join(b, d) for d in sorted(os.listdir(b))]
    cands += [os.path.expandvars(os.path.join("%LOCALAPPDATA%", "Programs", "MiKTeX", "miktex", "bin", "x64")),
              os.path.join("C:/Program Files", "MiKTeX", "miktex", "bin", "x64")]
    exe = "latex.exe" if os.name == "nt" else "latex"
    for c in cands:
        if c and (Path(c) / exe).exists():
            os.environ["PATH"] = c + os.pathsep + os.environ["PATH"]
            return bool(shutil.which("dvipng"))
    return False


def use(context: str = "paper", base: float | None = None, serif: bool = True) -> bool:
    """context "paper" (8 pt at the widths of WIDTH) or "slides" (10 pt); base overrides the size.
    Returns whether LaTeX is used. (serif is kept for compatibility: LaTeX text is always serif.)"""
    base = base or (8.0 if context == "paper" else 10.0)
    forced_off = os.environ.get("SIMOPT_TEX", "").strip() == "0"  # mathtext on purpose (CI, drafts)
    tex_ok = not forced_off and find_tex()
    if not tex_ok and not forced_off:
        warnings.warn("LaTeX (latex + dvipng) not found: figures use mathtext instead of LaTeX")
    mpl.rcParams.update({
        "text.usetex": tex_ok, "text.latex.preamble": TEX_PREAMBLE,
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
        "font.family": "serif", "font.serif": ["Latin Modern Roman", "CMU Serif", "DejaVu Serif"],
        "mathtext.fontset": "cm",
        "font.size": base, "axes.titlesize": base, "axes.labelsize": base,
        "xtick.labelsize": base - 1, "ytick.labelsize": base - 1, "legend.fontsize": base - 1,
        "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": INK_MUTED,
        "xtick.color": INK_MUTED, "ytick.color": INK_MUTED,
        "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.minor.width": 0.4, "ytick.minor.width": 0.4,
        "xtick.direction": "out", "ytick.direction": "out",
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "axes.axisbelow": True,
        "axes.prop_cycle": mpl.cycler(color=PALETTE),
        "lines.linewidth": 1.2, "lines.markersize": 4,
        "legend.frameon": False, "legend.handlelength": 2.4,
        "figure.dpi": 150, "savefig.dpi": 600, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
        "figure.constrained_layout.use": True,
    })
    return tex_ok


def tex(s) -> str:
    """Escapes LaTeX special characters in plain text, leaving $math$ untouched."""
    out, math = [], False
    for ch in str(s):
        if ch == "$":
            math = not math
            out.append(ch)
        elif not math and ch in "%&#_":
            out.append("\\" + ch)
        else:
            out.append(ch)
    return "".join(out)


def percent(v: float, digits: int = 0) -> str:
    return f"{100 * v:.{digits}f}" + (r"\%" if mpl.rcParams["text.usetex"] else "%")


def figure(width: str | float = "single", aspect: float = 0.72, **kw):
    w = WIDTH.get(width, width) if isinstance(width, str) else width
    return plt.subplots(figsize=(w, w * aspect), **kw)


def save(fig, path, formats=("pdf", "png")) -> list[Path]:
    """Writes path.pdf (vector) and path.png (600 dpi)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    out = []
    for ext in formats:
        p = path.with_suffix("." + ext)
        fig.savefig(p, metadata={"Creator": "simopt-analysis"} if ext == "pdf" else None)
        out.append(p)
    return out
