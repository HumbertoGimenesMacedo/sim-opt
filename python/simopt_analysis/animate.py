"""Animation of an optimization run: the state approaching the measurements, iteration by iteration.

Input: a run directory written with ``output.snapshots = n`` (snapshots.csv: the state field at
n log-spaced iterations per decade). Output: an H.264 MP4 and, optionally, a palette-optimized GIF
(GitHub renders GIFs inline in a README).

Smoothness. The snapshots are log-spaced in k, but the state changes very unevenly: most of the
visible motion happens in a few early iterations, the last decades only polish digits. Video time
is therefore mapped to snapshots by a blend of the field's arc length (constant visual speed, so
nothing jumps) and log k (so the late phase still takes some time and the convergence panel moves
on), with an ease-in/ease-out at both ends; between two snapshots the field is interpolated
linearly. The iteration counter, F and the gradient norm are interpolated in log scale."""
from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter
from matplotlib.legend_handler import HandlerBase
from matplotlib.patches import Rectangle

from . import style
from .io import load_run

# palette (Okabe-Ito order as in style.py)
BLUE, VERMILION, GREEN, SKY = "#0072B2", "#D55E00", "#009E73", "#56B4E9"
PURPLE, ORANGE = "#CC79A7", "#E69F00"
CURVES = (BLUE, GREEN, PURPLE, ORANGE, SKY)  # one per experiment, in this order
SMOKE = ("#c9dcec", "#8fb8da", "#5f93c4", "#e9b949", "#ffd54a")  # thin gas blue, the dense core golden
INK, MUTED, GRID, PAPER = "#1d1d1f", "#6e6e73", "#e5e5ea", "#ffffff"


@dataclass
class Snapshots:
    k: np.ndarray
    elapsed: np.ndarray
    objective: np.ndarray
    grad_norm: np.ndarray
    z: np.ndarray        # (n, nz)
    u: np.ndarray        # (n, rows) or (n, cols, rows)
    x: np.ndarray        # node coordinates (per axis)
    rows: int
    cols: int


def read_snapshots(run_dir) -> Snapshots:
    path = Path(run_dir) / "snapshots.csv"
    with open(path) as f:
        head = f.readline()
        x = np.array([float(v) for v in f.readline().split(",")])
        data = np.loadtxt(f, delimiter=",", ndmin=2)
    meta = dict(kv.split("=") for kv in head[1:].split() if "=" in kv)
    rows, cols, nz = int(meta["rows"]), int(meta["cols"]), int(meta["nz"])
    u = data[:, 4 + nz:]
    u = u.reshape(len(data), cols, rows) if cols > 1 else u
    return Snapshots(k=data[:, 0].astype(int), elapsed=data[:, 1], objective=data[:, 2],
                     grad_norm=data[:, 3], z=data[:, 4:4 + nz], u=u, x=x, rows=rows, cols=cols)


def _ease(t):
    """Smootherstep: zero velocity and acceleration at both ends."""
    return t * t * t * (t * (6 * t - 15) + 10)


def timeline(s: Snapshots, frames: int, w_arc: float = 0.55) -> np.ndarray:
    """Fractional snapshot index for each video frame (monotone, eased)."""
    n = len(s.k)
    if n == 1:
        return np.zeros(frames)
    flat = s.u.reshape(n, -1)
    step = np.linalg.norm(np.diff(flat, axis=0), axis=1)
    arc = np.concatenate([[0.0], np.cumsum(step)])
    arc = arc / arc[-1] if arc[-1] > 0 else np.linspace(0, 1, n)
    lk = np.log10(s.k + 1.0)
    lk = (lk - lk[0]) / (lk[-1] - lk[0]) if lk[-1] > lk[0] else np.linspace(0, 1, n)
    prog = w_arc * arc + (1 - w_arc) * lk
    prog = np.maximum.accumulate(prog)
    target = _ease(np.linspace(0.0, 1.0, frames))
    return np.interp(target, prog, np.arange(n, dtype=float))


def _lerp(a, i):
    i0 = int(np.floor(i))
    i1 = min(i0 + 1, len(a) - 1)
    t = i - i0
    return (1 - t) * a[i0] + t * a[i1]


def _loglerp(a, i):
    return 10 ** _lerp(np.log10(np.maximum(a, 1e-300)), i)


def _rc(scale=1.0):
    """The figures' style (style.py: LaTeX, Latin Modern) at video sizes."""
    base = 15 * scale
    tex_ok = style.use(base=base)
    mpl.rcParams.update({
        "figure.constrained_layout.use": False, "savefig.bbox": None,
        "axes.labelsize": base, "xtick.labelsize": base * 0.8, "ytick.labelsize": base * 0.8,
        "legend.fontsize": base * 0.85, "text.color": INK, "axes.labelcolor": INK,
        "axes.edgecolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
        "grid.color": GRID, "grid.linewidth": 0.8, "axes.linewidth": 0.9,
        "xtick.major.width": 0.9, "ytick.major.width": 0.9,
        "figure.facecolor": PAPER, "axes.facecolor": PAPER, "savefig.facecolor": PAPER,
        "lines.solid_capstyle": "round", "figure.dpi": 100,
    })
    return tex_ok


def _sci(v: float, digits: int = 2) -> str:
    """v in LaTeX scientific notation, e.g. 1.23\\times 10^{-6}."""
    if not np.isfinite(v) or v == 0:
        return "0"
    e = int(np.floor(np.log10(abs(v))))
    m = v / 10 ** e
    if round(m, digits) >= 10:
        m, e = m / 10, e + 1
    return f"{m:.{digits}f}" + r"\times 10^{" + str(e) + "}"


def _history_axes(fig, rect_g, rect_f, s: Snapshots, tol):
    """Right-hand panels: gradient norm and objective vs k + 1, full path pale, travelled path bold."""
    k1 = s.k + 1.0
    axg = fig.add_axes(rect_g)
    axf = fig.add_axes(rect_f, sharex=axg)
    for ax, y, lab in ((axg, s.grad_norm, style.GRAD_NORM), (axf, s.objective, style.OBJECTIVE)):
        ax.plot(k1, y, color=GRID, linewidth=2.2, zorder=1)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_ylabel(lab)
        ax.minorticks_off()
    if tol:
        axg.axhline(tol, color=MUTED, linewidth=1.0, linestyle=(0, (2, 3)), zorder=0)
        axg.annotate("tolerance", (k1[0], tol), xytext=(2, 4), textcoords="offset points",
                     fontsize="x-small", color=MUTED)
    axf.set_xlabel("iteration $k + 1$")
    plt.setp(axg.get_xticklabels(), visible=False)
    lg, = axg.plot([], [], color=VERMILION, linewidth=2.4, zorder=2)
    dg, = axg.plot([], [], "o", color=VERMILION, markersize=8, markeredgecolor="white", markeredgewidth=1.5, zorder=3)
    lf, = axf.plot([], [], color=BLUE, linewidth=2.4, zorder=2)
    df_, = axf.plot([], [], "o", color=BLUE, markersize=8, markeredgecolor="white", markeredgewidth=1.5, zorder=3)

    def update(i):
        j = int(np.floor(i))
        kk = _loglerp(k1, i)
        g, F = _loglerp(s.grad_norm, i), _loglerp(s.objective, i)
        lg.set_data(np.append(k1[:j + 1], kk), np.append(s.grad_norm[:j + 1], g))
        lf.set_data(np.append(k1[:j + 1], kk), np.append(s.objective[:j + 1], F))
        dg.set_data([kk], [g])
        df_.set_data([kk], [F])
        return kk - 1, g, F

    return update


def _z_axes(fig, rect, s: Snapshots, z_true: np.ndarray, label: str, names=None):
    """Right-hand top panel: the design z_k (bars) against the parameters that generated the data
    (markers), when the problem reports them."""
    ax = fig.add_axes(rect)
    n = len(z_true)
    j = np.arange(n)
    lo = min(s.z.min(), z_true.min(), 0.0)
    hi = max(s.z.max(), z_true.max(), 0.0)
    pad = 0.12 * (hi - lo if hi > lo else 1.0)
    ax.set_xlim(-0.6, n - 0.4)
    ax.set_ylim(lo - pad, hi + pad)
    ax.axhline(0.0, color=GRID, linewidth=1.0, zorder=0)
    if names is not None and len(names) == n:
        ticks = [rf"${v}$" for v in names]
    else:
        ticks = [rf"$z_{{{i}}}$" for i in j] if n <= 10 else [str(i) for i in j]
    ax.set_xticks(j, ticks)
    ax.tick_params(axis="x", length=0)
    if label:
        ax.set_title(label, fontsize="small", color=MUTED, loc="left", pad=4)
    bars = ax.bar(j, s.z[0], width=0.62, color=SKY, edgecolor=BLUE, linewidth=1.0, zorder=2,
                  label=r"$\mathbf{z}_k$")
    ax.plot(j, z_true, "D", color=VERMILION, markersize=7, markeredgecolor="white", markeredgewidth=1.2,
            zorder=3, label=r"$\mathbf{z}_{\mathrm{true}}$")
    # the legend gets a line of its own above the panel title, right-aligned (a long title and the
    # legend never share a line)
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower right", bbox_to_anchor=(rect[0] + rect[2], rect[1] + rect[3] + 0.04),
               bbox_transform=fig.transFigure, ncol=2, fontsize="x-small", handlelength=1.0, borderaxespad=0.0,
               columnspacing=1.2, frameon=False)

    def update(i):
        z = _lerp(s.z, i)
        for b, v in zip(bars, z):
            b.set_height(v)

    return update


def _title(fig, run, certified: bool):
    fig.text(0.04, 0.95, r"\textbf{SimOpt} $\cdot$ " + run.title, fontsize=23, color=INK, va="top")
    sub = rf"{run.method.upper()} with ARTEA" if run.method != "gd" else "GD (exact gradients)"
    if certified:
        sub += r" and certified $\gamma$ (H.12 at every iteration)"
    elif run.method != "gd":
        sub += r" and calibrated $\gamma$"
    if run.size_label:
        sub += rf" $\cdot$ ${run.size_label}$"
    if "unknowns" in run.description:
        sub += rf" $\cdot$ ${int(run.description['unknowns']):,}$ unknowns".replace(",", r"\,")
    fig.text(0.04, 0.885, sub, fontsize=15, color=MUTED, va="top")


class _Hud:
    """Bottom line: iteration, gradient norm, objective, wall time, each at a fixed position."""
    X = (0.04, 0.24, 0.47, 0.68)

    def __init__(self, fig):
        # the numbers change in every frame: typeset by mathtext in Computer Modern (the font of
        # the LaTeX labels) instead of one LaTeX run per frame and field
        self.t = [fig.text(x, 0.025, "", fontsize=15, color=INK, va="bottom", usetex=False) for x in self.X]

    def set(self, k, g, F, t):
        kk = f"{int(round(k)):,}".replace(",", r"\,")
        self.t[0].set_text(rf"$\mathrm{{iteration}}\ k = {kk}$")
        self.t[1].set_text(rf"$\left\|\overline{{\nabla}}\widetilde{{F}}(\mathbf{{z}}_k)\right\|_2 = {_sci(g)}$")
        self.t[2].set_text(rf"$\widetilde{{F}}(\mathbf{{z}}_k) = {_sci(F)}$")
        self.t[3].set_text(rf"$\mathrm{{wall\ time}}\ {t:.3f}\ \mathrm{{s}}$")


def _wind_lines(wind, box, starts, steps: int = 260):
    """Streamlines of the steady wind of the `leaks` problem (examples/gallery/leaks.hpp)."""
    shear, swirl, meander = wind
    L, pi = box[0], np.pi

    def w(p):
        x, y, z = p
        c, sn = np.cos(2 * pi * x / L), np.sin(2 * pi * x / L)
        return np.array([1 + shear * (z - 0.5) + meander * np.cos(pi * y) * sn,
                         swirl * np.sin(pi * y) * np.cos(pi * z) * c - 2 * meander / L * np.sin(pi * y) * c,
                         -swirl * np.cos(pi * y) * np.sin(pi * z) * c])

    lines, dt = [], 1.25 * L / steps
    for p in starts:
        p, pts = np.array(p, float), []
        while p[0] < L and len(pts) < 2 * steps:
            pts.append(p.copy())
            p = p + dt * w(p + 0.5 * dt * w(p))
        lines.append(np.array(pts))
    return lines


def _volume(fig, rect, run, s: Snapshots, scale: float):
    """The main panel of a 3-D run: the gas as smoke, the sensors on their masts (a halo as large as
    the misfit), the two leaks with the path they followed, and where the leaks really are."""
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from .volume import Camera, Markers, render

    d = run.description
    shape = [int(v) for v in d["field_shape"]]
    box = np.array([shape[0] / shape[2], shape[1] / shape[2], 1.0])
    unit = np.asarray(d["unit"], float)
    m = run.measurements
    sensors = m[["x", "y", "z"]].to_numpy()
    cells = np.minimum((sensors * shape[2]).astype(int), np.array(shape) - 1)
    target = m["target"].to_numpy()
    ax = fig.add_axes(rect, zorder=-1)  # below the tick labels of the panels on the right
    ax.set_axis_off()
    W, H = (int(round(v * scale)) for v in (rect[2] * fig.bbox.width, rect[3] * fig.bbox.height))
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    rgb = lambda c: np.array(mpl.colors.to_rgb(c))
    blue, verm, ink = rgb(BLUE), rgb(VERMILION), rgb(INK)
    smoke = mpl.colors.LinearSegmentedColormap.from_list("smoke", SMOKE)
    lut = smoke(np.linspace(0.0, 1.0, 128))[:, :3]
    vmax = 0.7 * s.u[-1].max()  # only the core of a leak reaches the top of the colour scale
    truth = run.z_true.reshape(-1, 4)[:, 1:] * unit
    centre = np.array([0.5 * box[0], 0.5, 0.40])
    lines = _wind_lines(d["wind"], box, [(0.0, a, b) for a in (0.15, 0.5, 0.85) for b in (0.2, 0.5, 0.8)])
    corners = [(i * box[0], j * box[1], k * box[2]) for i in (0, 1) for j in (0, 1) for k in (0, 1)]
    edges = [(a, b) for i, a in enumerate(corners) for b in corners[i + 1:] if sum(x != y for x, y in zip(a, b)) == 1]
    image = ax.imshow(np.ones((H, W, 3)), extent=(0, W, H, 0), interpolation="none", zorder=0)
    names = [ax.text(0, 0, rf"\textbf{{{j + 1}}}" if mpl.rcParams["text.usetex"] else str(j + 1), fontsize=11,
                     color="white", ha="center", va="center", zorder=3) for j in range(len(truth))]
    wind_label = ax.text(0, 0, "wind", fontsize=13, color=MUTED, ha="center", va="top", zorder=3)
    wind_arrow = ax.annotate("", (0, 0), (0, 0), arrowprops=dict(arrowstyle="-|>", color=MUTED, linewidth=1.6), zorder=3)

    class Smoke(Patch):
        pass

    dot = dict(linestyle="none", markeredgecolor="white", markeredgewidth=1.0)
    key = [Smoke(facecolor=lut[70]), Line2D([], [], marker="o", color=VERMILION, markersize=7, **dot),
           Line2D([], [], marker="o", color=BLUE, markersize=10, **dot),
           Line2D([], [], marker="D", linestyle="none", markerfacecolor="none", markeredgecolor=INK, markersize=8,
                  markeredgewidth=1.6)]
    leg = fig.legend(key, [r"gas $u(\cdot\,; \mathbf{z}_k)$", r"sensors (halo: misfit)", r"leaks at $\mathbf{z}_k$",
                           "true leaks"], loc="upper left", bbox_to_anchor=(0.035, 0.845), ncol=4, fontsize=12.5,
                     handler_map={Smoke: _GradientHandle(smoke)}, handletextpad=0.5,
                     columnspacing=1.6, borderaxespad=0.0)
    leg.set_frame_on(False)

    def draw(i):
        U = _lerp(s.u, i).reshape(shape)
        z = _lerp(s.z, i).reshape(-1, 4)
        now = z[:, 1:] * unit
        j = int(np.floor(i))
        path = np.concatenate([s.z[:j + 1].reshape(j + 1, -1, 4)[:, :, 1:] * unit, now[None]])
        f = i / max(len(s.k) - 1, 1)
        cam = Camera(centre, azimuth=-124.0 + 30.0 * f, elevation=22.0, distance=4.45, shift=(0.0, 0.01))
        mk, top = Markers(), Markers()
        for a, b in edges:
            mk.rod(a, b, rgb("#b8bcc4"), 0.55 * scale, 0.75)
        for ln in lines:
            mk.path(ln[::4], rgb("#8fa3b8"), 0.5 * scale, 0.35)
        misfit = np.abs(U[tuple(cells.T)] - target) / target.max()
        for p, e in zip(sensors, misfit):
            if p[2] > 0.7:
                mk.rod((p[0], p[1], 0.0), p, rgb("#8a8f98"), 0.45 * scale, 0.6)
            if e > 2e-3:
                mk.sphere(p, verm, scale * (2.6 + 26.0 * np.sqrt(min(e, 1.0))), 0.20)
            mk.sphere(p, verm, 2.6 * scale)
        for q in range(len(truth)):
            top.path(path[:, q], blue, 1.2 * scale, 0.8)
            mk.rod(now[q], (now[q, 0], now[q, 1], 0.0), blue, 0.6 * scale, 0.7)
            mk.sphere((now[q, 0], now[q, 1], 0.0), blue, 2.2 * scale, 0.7)
            # the true leak: a diamond outline, always facing the viewer
            _, right, up, _ = cam.frame()
            tips = [truth[q] + 0.05 * v for v in (right, up, -right, -up, right)]
            top.path(tips, ink, 0.95 * scale)
        for q in range(len(truth)):
            top.sphere(now[q], rgb(PAPER), 9.2 * scale)
            top.sphere(now[q], blue, 8.0 * scale)
        image.set_data(render(U, box, cam, W, H, lut, vmax, mk, top))
        at, _ = cam.project(now, W, H)
        for t, (px, py, _) in zip(names, at):
            t.set_position((px, py))
        ends, _ = cam.project([(-0.02, -0.10, 0.0), (0.42, -0.10, 0.0)], W, H)
        wind_arrow.xy, wind_arrow.xyann = ends[1, :2], ends[0, :2]
        wind_label.set_position((ends[:, 0].mean(), ends[:, 1].mean() + 4 * scale))

    return draw


class _GradientHandle(HandlerBase):
    """Legend key of a colour-mapped surface: a small strip of its colormap."""

    def __init__(self, cmap, n: int = 24):
        super().__init__()
        self.cmap, self.n = cmap, n

    def create_artists(self, legend, orig, x0, y0, width, height, fontsize, trans):
        w = width / self.n
        return [Rectangle((x0 + j * w, y0), w * 1.02, height, facecolor=self.cmap(j / (self.n - 1)),
                          edgecolor="none", transform=trans) for j in range(self.n)]


def gif_from_mp4(mp4, gif=None, width: int = 640, fps: int = 12, budget_mb: float = 3.0) -> Path:
    """Palette-optimised GIF of an MP4 (for README pages, which cannot embed repository videos).
    Steps width and frame rate down until the file fits budget_mb."""
    mp4 = Path(mp4)
    gif = Path(gif) if gif else mp4.with_suffix(".gif")
    for w, f in ((width, fps), (width, 10), (int(width * 0.875), 10), (int(width * 0.75), 10)):
        # video compression leaves the paper a shade off white, which shows on a white page
        white = ":".join(f"{c}='if(gt(val,247),255,val)'" for c in "rgb")
        vf = f"fps={f},scale={w}:-1:flags=lanczos,format=rgb24,lutrgb={white}"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(mp4), "-vf",
                        f"{vf},split[a][b];[a]palettegen=max_colors=96:stats_mode=diff[p];"
                        f"[b][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle", str(gif)], check=True)
        if gif.stat().st_size <= budget_mb * 2**20:
            break
    return gif


def animate(run_dir, out, seconds: float = 12.0, fps: int = 30, hold: float = 2.5, size=(1280, 720),
            gif: bool = True, gif_width: int = 640, gif_fps: int = 12, azimuth=(-128.0, -100.0),
            scale: float = 1.5, stills=None):
    """Writes out.mp4 (and out.gif). The layout is designed at ``size`` pixels and rendered at
    ``scale`` times that resolution (default 1920 x 1080, every element sharper, same layout).
    With ``stills`` (fractions of the way through the run), writes these frames as PNG files instead
    (out_0.png, ...): a quick look before rendering the video. Returns the written paths."""
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg not found on PATH")
    run = load_run(run_dir)
    s = read_snapshots(run_dir)
    m = run.measurements
    tol = run.config["stop"].get("grad_tol")
    _rc()
    dpi = 100
    fig = plt.figure(figsize=(size[0] / dpi, size[1] / dpi), dpi=dpi)
    frames = int(round(seconds * fps))
    idx = np.concatenate([timeline(s, frames), np.full(int(round(hold * fps)), len(s.k) - 1.0)])
    z_true = run.z_true
    if z_true is not None and len(z_true) == s.z.shape[1]:  # three panels: z, gradient norm, objective
        names = run.description.get("z_names")
        names = json.loads(names) if isinstance(names, str) else names
        z_panel = _z_axes(fig, [0.70, 0.60, 0.27, 0.17], s, z_true, run.description.get("z_label", ""), names)
        history = _history_axes(fig, [0.70, 0.36, 0.27, 0.18], [0.70, 0.14, 0.27, 0.18], s, tol)
    else:
        z_panel = None
        history = _history_axes(fig, [0.70, 0.50, 0.27, 0.32], [0.70, 0.14, 0.27, 0.32], s, tol)
    _title(fig, run, run.record.get("tolerance_controller", "").startswith("certified"))
    hud = _Hud(fig)

    if run.description.get("field_layout") == "volume":  # -------------------------- 3-D volume
        draw = _volume(fig, [0.0, 0.085, 0.68, 0.765], run, s, scale)
    elif s.cols == 1:  # -------------------------------------------------------- 1-D curve
        ax = fig.add_axes([0.07, 0.17, 0.56, 0.63])
        x = s.x
        lo = min(s.u.min(), m["target"].min()) if m is not None else s.u.min()
        hi = max(s.u.max(), m["target"].max()) if m is not None else s.u.max()
        pad = 0.06 * (hi - lo)
        ax.set_xlim(x[0], x[-1])
        ax.set_ylim(lo - pad, hi + pad)
        ax.set_xlabel("$x$")
        ax.set_ylabel(r"$u(x; \mathbf{z}_k)$")
        ax.plot(x, s.u[0], color=MUTED, linewidth=1.2, linestyle=(0, (4, 3)), label=r"initial state $u(x; \mathbf{z}_0)$", zorder=1)
        ghosts = [ax.plot([], [], color=SKY, linewidth=1.2, alpha=a, zorder=2)[0] for a in (0.15, 0.3, 0.5)]
        line, = ax.plot([], [], color=BLUE, linewidth=3.0, label=r"state $u(x; \mathbf{z}_k)$", zorder=4)
        mi = np.searchsorted(x, m["x"].to_numpy()) if m is not None else []
        stems = ax.vlines(m["x"], m["target"], m["target"], color=VERMILION, linewidth=1.4, alpha=0.8, zorder=3)
        ax.plot(m["x"], m["target"], "o", color=VERMILION, markersize=9, markeredgecolor="white",
                markeredgewidth=1.6, label=r"measurements $u^*_i$", zorder=5)
        ax.legend(loc="upper left", ncol=3, bbox_to_anchor=(0.0, 1.08), handlelength=1.6)
        trail = []

        def draw(i):
            u = _lerp(s.u, i)
            line.set_data(x, u)
            trail.append(u)
            for gi, g in enumerate(ghosts):
                lag = (len(ghosts) - gi) * 4
                if len(trail) > lag:
                    g.set_data(x, trail[-1 - lag])
            segs = [[(xi, ti), (xi, u[j])] for xi, ti, j in zip(m["x"], m["target"], mi)]
            stems.set_segments(segs)
    elif run.description.get("field_layout") == "curves":  # --------- 1-D, one curve per column
        # several experiments of one problem: s.u is (n, cols, rows), measurement index = col * rows + row
        ax = fig.add_axes([0.07, 0.17, 0.56, 0.63])
        x = s.x[:s.rows]
        mx, mt = m["x"].to_numpy(), m["target"].to_numpy()
        mc = m["index"].to_numpy() // s.rows
        mr = m["index"].to_numpy() % s.rows
        lo, hi = min(s.u.min(), mt.min()), max(s.u.max(), mt.max())
        pad = 0.06 * (hi - lo)
        ax.set_xlim(x[0], x[-1])
        ax.set_ylim(lo - pad, hi + pad)
        ax.set_xlabel("$x$")
        ax.set_ylabel(r"$u_e(x; \mathbf{z}_k)$")
        bcs = run.description.get("boundary")
        bcs = json.loads(bcs) if isinstance(bcs, str) else bcs
        lines = []
        for c in range(s.cols):
            col = CURVES[c % len(CURVES)]
            ax.plot(x, s.u[0, c], color=col, linewidth=1.1, linestyle=(0, (4, 3)), alpha=0.55, zorder=1,
                    label=r"initial states $u_e(x; \mathbf{z}_0)$" if c == 0 else None)
            lines.append(ax.plot([], [], color=col, linewidth=3.0, zorder=4,
                                 label=r"states $u_e(x; \mathbf{z}_k)$" if c == 0 else None)[0])
        stems = ax.vlines(mx, mt, mt, color=VERMILION, linewidth=1.4, alpha=0.8, zorder=3)
        ax.plot(mx, mt, "o", color=VERMILION, markersize=8, markeredgecolor="white", markeredgewidth=1.5,
                label=r"measurements $u^*_{e,i}$", zorder=5)
        leg = ax.legend(loc="upper left", ncol=3, bbox_to_anchor=(0.0, 1.08), handlelength=1.6)
        for h in leg.legend_handles[:2]:
            h.set_color(INK)
        # which experiment is which: a key of its own, placed where it covers the fewest curve points
        # and measurements over the whole run (the first and last states and the data)
        ax.add_artist(leg)
        hs = [plt.Line2D([], [], color=CURVES[c % len(CURVES)], linewidth=3.0) for c in range(s.cols)]
        labs = [rf"$e = {c + 1}$" + (rf": $u(0) = {bcs[c][0]:g},\ u(1) = {bcs[c][1]:g}$" if bcs is not None else "")
                for c in range(s.cols)]
        pts = np.concatenate([np.column_stack([np.tile(x, 2 * s.cols), np.concatenate([s.u[0].ravel(), s.u[-1].ravel()])]),
                              np.column_stack([mx, mt])])
        best = None
        for loc in ("upper center", "lower left", "lower right", "upper right", "lower center", "center"):
            key = ax.legend(hs, labs, loc=loc, fontsize="small", handlelength=1.6, framealpha=0.9,
                            edgecolor="none", borderaxespad=0.8)
            fig.canvas.draw()
            bb = key.get_window_extent().transformed(ax.transData.inverted())
            inside = int(np.sum((pts[:, 0] >= bb.x0) & (pts[:, 0] <= bb.x1) & (pts[:, 1] >= bb.y0) & (pts[:, 1] <= bb.y1)))
            key.remove()
            if best is None or inside < best[0]:
                best = (inside, loc)
        ax.legend(hs, labs, loc=best[1], fontsize="small", handlelength=1.6, framealpha=0.9, edgecolor="none",
                  borderaxespad=0.8)

        def draw(i):
            U = _lerp(s.u, i)
            for c, ln in enumerate(lines):
                ln.set_data(x, U[c])
            stems.set_segments([[(a, t), (a, U[c, r])] for a, t, c, r in zip(mx, mt, mc, mr)])
    else:  # ------------------------------------------------------------------- 2-D surface
        from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
        ax = fig.add_axes([0.0, 0.06, 0.68, 0.82], projection="3d", computed_zorder=False)
        X, Y = np.meshgrid(s.x, s.x, indexing="ij")
        lo = min(s.u.min(), m["target"].min())
        # the z axis (and the colour scale) follows the surface: the initial guess can be ten times
        # higher than the data, the final fit would look flat on that scale. The per-frame top is
        # smoothed forwards and backwards (zero lag), so the zoom is as smooth as the motion.
        raw = np.array([max(_lerp(s.u, i).max(), m["target"].max()) for i in idx])
        top = raw.copy()
        for _ in range(2):
            for rng in (range(1, len(top)), range(len(top) - 2, -1, -1)):
                for j in rng:
                    top[j] = 0.92 * top[j - 1 if rng.step == 1 else j + 1] + 0.08 * top[j]
        top = np.maximum(top, raw) * 1.08
        cmap = mpl.colormaps["cividis"]
        frame = {"n": 0}
        ax.set_xlabel("$x$", labelpad=6)
        ax.set_ylabel("$y$", labelpad=6)
        ax.zaxis.set_rotate_label(False)  # keep it reading bottom-up while the view turns
        ax.set_zlabel(r"$u(x, y; \mathbf{z}_k)$", labelpad=14, rotation=90)
        for a in (ax.xaxis, ax.yaxis, ax.zaxis):
            a.pane.set_facecolor("#f5f5f7")
            a.pane.set_edgecolor(GRID)
            a._axinfo["grid"]["color"] = GRID
        ax.tick_params(labelsize=11, colors=MUTED)
        mx, my, mt = m["x"].to_numpy(), m["y"].to_numpy(), m["target"].to_numpy()
        h = s.x[1] - s.x[0]
        ci, ri = np.rint(mx / h).astype(int), np.rint(my / h).astype(int)
        state = {"surf": None, "stems": None}
        ax.scatter(mx, my, mt, s=16, color=VERMILION, edgecolor="white", linewidth=0.5, depthshade=False,
                   zorder=10, label=r"measurements $u^*_i$")
        from matplotlib.patches import Patch
        h0, l0 = ax.get_legend_handles_labels()
        surf_handle = Patch(facecolor=cmap(0.55), edgecolor="none")
        ax.legend(h0 + [surf_handle], l0 + [r"state $u(x, y; \mathbf{z}_k)$"], loc="upper left",
                  bbox_to_anchor=(0.08, 0.98), handler_map={surf_handle: _GradientHandle(cmap)})

        def draw(i):
            U = _lerp(s.u, i)
            zt = top[min(frame["n"], len(top) - 1)]
            frame["n"] += 1
            ax.set_zlim(lo, zt)
            norm = mpl.colors.Normalize(lo, zt)
            if state["surf"] is not None:
                state["surf"].remove()
                state["stems"].remove()
            state["surf"] = ax.plot_surface(X, Y, U, facecolors=cmap(norm(U)), rstride=1, cstride=1,
                                            linewidth=0.15, edgecolor=(1, 1, 1, 0.25), antialiased=True,
                                            shade=False, zorder=1)
            from mpl_toolkits.mplot3d.art3d import Line3DCollection
            segs = [[(a, b, t), (a, b, U[c, r])] for a, b, t, c, r in zip(mx, my, mt, ci, ri)]
            state["stems"] = ax.add_collection3d(Line3DCollection(segs, colors=VERMILION, linewidths=1.0,
                                                                  alpha=0.7, zorder=9))
            f = (i / max(len(s.k) - 1, 1))
            ax.view_init(elev=24, azim=azimuth[0] + (azimuth[1] - azimuth[0]) * f)

    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)

    def frame(i):
        draw(i)
        if z_panel is not None:
            z_panel(i)
        k, g, F = history(i)
        hud.set(k, g, F, _loglerp(np.maximum(s.elapsed, 1e-6), i))

    if stills is not None:
        paths = []
        for j, at in enumerate(stills):
            frame(idx[min(int(at * frames), frames - 1)])
            paths.append(out.with_name(f"{out.name}_{j}.png"))
            fig.savefig(paths[-1], dpi=dpi * scale)
        plt.close(fig)
        return paths
    mp4 = out.with_suffix(".mp4")
    writer = FFMpegWriter(fps=fps, codec="libx264", bitrate=-1,
                          extra_args=["-pix_fmt", "yuv420p", "-crf", "18", "-preset", "slow", "-movflags", "+faststart"])
    with writer.saving(fig, str(mp4), dpi=dpi * scale):
        prev = None
        for fi, i in enumerate(idx):
            if fi > 0 and i == prev and fi > frames:  # hold: repeat the last frame
                writer.grab_frame()
                continue
            frame(i)
            writer.grab_frame()
            prev = i
    plt.close(fig)
    written = [mp4]
    if gif:
        written.append(gif_from_mp4(mp4, width=gif_width, fps=gif_fps))
    return written
