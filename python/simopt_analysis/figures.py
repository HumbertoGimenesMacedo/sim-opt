"""Figure functions. Each returns a matplotlib Figure; save with ``style.save``.

Conventions: iterations are drawn on a log axis as k + 1 (so k = 0 is visible and not stacked on
k = 1); wall time starts at the first recorded iterate; a method keeps its colour, marker and dash
in every figure (style.encoding); legends list only series that are drawn."""
from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.ticker import LogLocator, NullFormatter

from . import style

GRAD_LABEL = style.GRAD_NORM


def _markevery(n: int, count: int = 8):
    return max(1, n // count)


def _series_style(run, i):
    return style.encoding(run.method if run.config.get("label") is None else None, i)


def _xdata(it, x: str):
    if x == "iterations":
        return it["k"].to_numpy(float) + 1.0
    if x == "time":
        return it["elapsed"].to_numpy(float)
    return np.cumsum(it["state_solves"].to_numpy(float))


def _log_axis(ax, which="y", numticks=8):
    axis = ax.yaxis if which == "y" else ax.xaxis
    axis.set_major_locator(LogLocator(numticks=numticks))
    axis.set_minor_locator(LogLocator(subs=np.arange(2, 10) * 0.1, numticks=99))
    axis.set_minor_formatter(NullFormatter())


def _tolerance_line(ax, tol):
    ax.axhline(tol, color=style.INK_MUTED, linewidth=0.6, linestyle=(0, (2, 2)), zorder=0)
    ax.annotate(r"$\varepsilon$", (1.0, tol), xycoords=("axes fraction", "data"), xytext=(2, 0),
                textcoords="offset points", va="center", fontsize="small", color=style.INK_MUTED)


XLABEL = {"iterations": "Iteration $k + 1$", "time": "Wall time (s)", "solves": "Cumulative state solves"}


def convergence(runs, x: str = "iterations", y: str = "grad_norm", tol: float | None = None,
                width="single", ax=None):
    """Inexact gradient norm (or objective) vs iterations / wall time / state solves, log-log."""
    ylabel = {"grad_norm": GRAD_LABEL, "objective": style.OBJECTIVE}[y]
    fig, ax = (ax.figure, ax) if ax is not None else style.figure(width)
    drawn = 0
    for i, r in enumerate(runs):
        it = r.iterations
        if it is None or it.empty:
            continue
        xs, ys = _xdata(it, x), it[y].to_numpy(float)
        keep = xs > 0
        enc = _series_style(r, i)
        ax.plot(xs[keep], ys[keep], label=style.tex(r.label), color=enc["color"], linestyle=enc["linestyle"],
                marker=enc["marker"], markevery=_markevery(int(keep.sum())), markersize=3.5,
                markerfacecolor="white", markeredgewidth=0.9)
        drawn += 1
    ax.set_xscale("log")
    ax.set_yscale("log")
    _log_axis(ax)
    tol = tol if tol is not None else (runs[0].config["stop"]["grad_tol"] if runs and y == "grad_norm" else None)
    if tol:
        _tolerance_line(ax, tol)
    ax.set_xlabel(XLABEL[x])
    ax.set_ylabel(ylabel)
    if drawn > 1:
        ax.legend(loc="best")
    return fig


def convergence_grid(pairs, titles, x="time", width="double", aspect=None, tol=1e-6,
                     labels=("recommended", "thesis")):
    """Small multiples, one panel per case: ``pairs[r][c] = (run_a, run_b)`` drawn solid (in the
    method's colour) / dashed grey, with a dot where each run stops; y shared per row. A flat list
    gives one row."""
    if pairs and not isinstance(pairs[0], list):
        pairs, titles = [pairs], [titles]
    nr, nc = len(pairs), len(pairs[0])
    fig, axes = style.figure(width, aspect=aspect or 0.33 * nr, nrows=nr, ncols=nc, sharey="row",
                             squeeze=False)
    for ri in range(nr):
        for ci in range(nc):
            ax, (ra, rb), title = axes[ri][ci], pairs[ri][ci], titles[ri][ci]
            for r, ls, lab, lw in ((rb, (0, (3, 2)), labels[1], 0.9), (ra, "-", labels[0], 1.3)):
                if r is None or r.iterations is None or r.iterations.empty:
                    continue
                xs, ys = _xdata(r.iterations, x), r.iterations["grad_norm"].to_numpy(float)
                keep = xs > 0
                col = style.encoding(r.method)["color"] if ls == "-" else style.INK_MUTED
                ax.plot(xs[keep], ys[keep], color=col, linestyle=ls, linewidth=lw, label=lab)
                ax.plot(xs[keep][-1], ys[keep][-1], marker="o", markersize=3.6, color=col,
                        markerfacecolor=col if ls == "-" else "white", markeredgewidth=0.9, linestyle="none")
                if ls == "-" and rb is not None and rb.iterations is not None and not rb.iterations.empty:
                    tb = _xdata(rb.iterations, x)[-1]
                    sp = tb / xs[keep][-1]
                    if sp >= 1.05:
                        txt = (f"{sp:.1f}" if sp < 10 else f"{sp:.0f}") + style.TIMES + " faster"
                    elif sp > 1 / 1.05:  # within 5 %: timing noise
                        txt = "same time"
                    else:
                        txt = f"{1 / sp:.1f}" + style.TIMES + " slower"
                    ax.annotate(txt,
                                (0.97, 0.93), xycoords="axes fraction", ha="right", va="top",
                                fontsize="small", color=col)
            ax.set_xscale("log")
            ax.set_yscale("log")
            _log_axis(ax)
            _log_axis(ax, "x", numticks=5)
            ax.set_title(title, loc="left", fontsize="medium", color=style.INK)
            ax.axhline(tol, color=style.INK_MUTED, linewidth=0.5, linestyle=(0, (1, 2)), zorder=0)
            if ri == nr - 1:
                ax.set_xlabel(XLABEL[x])
        axes[ri][0].set_ylabel(GRAD_LABEL)
    axes[0][0].legend(loc="lower left", handlelength=1.8)
    return fig


def tolerances(run, width="single"):
    """Anatomy of an ARTEA run: requested tolerance and attained residual for the state and the
    adjoint, and the controller's gamma_1, gamma_2, per iteration."""
    it = run.iterations
    fig, axes = style.figure(width, aspect=1.25, nrows=3, sharex=True)
    k = it["k"].to_numpy(float) + 1.0
    for ax, tau, res, name, ci, sym in (
            (axes[0], "tau_R", "state_residual", "State equation", 0, (r"\tau_{R,k}", r"R_k")),
            (axes[1], "tau_psi", "adjoint_residual", "Adjoint equation", 5, (r"\tau_{\psi,k}", r"r_{\psi,k}"))):
        ax.plot(k, it[tau], color=style.INK_MUTED, linestyle=(0, (3, 2)), linewidth=0.8,
                label=rf"tolerance ${sym[0]}$")
        ax.plot(k, it[res], color=style.PALETTE[ci], linewidth=1.0,
                label=rf"residual $\left\|{sym[1]}\right\|_2$")
        ax.set_yscale("log")
        _log_axis(ax, numticks=5)
        ax.set_ylabel(name)
        ax.legend(loc="upper right", ncol=2, fontsize="x-small")
    if "gamma1" in it and it["gamma1"].notna().any():
        axes[2].plot(k, it["gamma1"], color=style.PALETTE[0], linewidth=1.0, label=r"$\gamma_{1,k}$ (state)")
        axes[2].plot(k, it["gamma2"], color=style.PALETTE[5], linewidth=1.0, linestyle="--",
                     label=r"$\gamma_{2,k}$ (adjoint)")
        axes[2].set_yscale("log")
        _log_axis(axes[2], numticks=5)
        axes[2].legend(loc="best", ncol=2, fontsize="x-small")
    axes[2].set_ylabel(r"Error budget $\gamma_{i,k}$")
    axes[2].set_xscale("log")
    axes[2].set_xlabel(XLABEL["iterations"])
    return fig


COST_PARTS = (("state_seconds", "State solves", 0), ("adjoint_seconds", "Adjoint solves", 5),
              ("probe_seconds", r"$\gamma$ control", 4), (None, r"Optimizer \& bookkeeping", None))


def cost_breakdown(runs, width="single", min_share=0.005):
    """Share of the wall time spent in each part, per run (100 % bars), total time at the right.
    A part below min_share in every run is left out of the bars and the legend."""
    labels = [style.tex(r.label) for r in runs]
    totals = np.array([r.summary["seconds"] for r in runs], dtype=float)
    shares = {}
    for key, name, _ in COST_PARTS:
        if key is None:
            v = totals - sum(np.array([r.summary.get(k, 0.0) for r in runs]) for k, _, _ in COST_PARTS if k)
        else:
            v = np.array([r.summary.get(key, 0.0) for r in runs], dtype=float)
        shares[name] = np.clip(v, 0, None) / np.where(totals > 0, totals, 1)
    fig, ax = style.figure(width, aspect=0.16 + 0.075 * len(runs))
    left = np.zeros(len(runs))
    for key, name, ci in COST_PARTS:
        v = shares[name]
        if not (v >= min_share).any():
            continue
        color = style.PALETTE[ci] if ci is not None else "#c8c8c8"
        ax.barh(labels, v, left=left, color=color, label=name, height=0.62, edgecolor="white", linewidth=1.5)
        left += v
    for yi, t in enumerate(totals):
        ax.annotate(f"{t:.3g} s", (1.0, yi), xytext=(4, 0), textcoords="offset points", va="center",
                    fontsize="small", color=style.INK)
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: style.percent(v)))
    ax.invert_yaxis()
    ax.set_xlabel("Share of wall time")
    ax.grid(axis="y", visible=False)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=2, handlelength=1.0, columnspacing=1.0)
    return fig


def _volume_solution(run, f, width):
    """A 3-D state seen from above and from the side: the largest value along the line of sight."""
    shape = [int(n) for n in run.description["field_shape"]]
    u, m = f.values.reshape(shape), run.measurements
    L = shape[0] / shape[2]
    fig, axes = style.figure(width, aspect=1.12, nrows=2, sharex=True)
    for ax, axis, y, lab in ((axes[0], 2, "y", "$y$"), (axes[1], 1, "z", "height")):
        im = ax.imshow(u.max(axis=axis).T, origin="lower", extent=(0, L, 0, 1), cmap="cividis", rasterized=True)
        ax.plot(m["x"], m[y], linestyle="none", marker="o", markersize=1.6, color=style.PALETTE[1], clip_on=False)
        ax.set_ylabel(lab)
        ax.grid(False)
    axes[1].set_xlabel("$x$ (along the wind)")
    cb = fig.colorbar(im, ax=axes, shrink=0.8, pad=0.02)
    cb.set_label(r"largest $u(\cdot\,; \mathbf{z}^*)$ along the view")
    cb.outline.set_linewidth(0.4)
    return fig


def solution(run, width="single"):
    """Final state with the measurements: a curve with the measured values for 1-D problems; for
    2-D problems a map with the measured sensor patches outlined; for 3-D ones two projections."""
    f = run.fields.get("u")
    m = run.measurements
    if f is None:
        raise ValueError(f"{run.path}: no field_u.csv (output.fields was false)")
    if run.description.get("field_layout") == "volume":
        return _volume_solution(run, f, width)
    if not f.is_2d:
        fig, ax = style.figure(width)
        ax.plot(f.x, f.values, color=style.PALETTE[0], label=r"optimized state $u(x; \mathbf{z}^*)$")
        if m is not None:
            ax.plot(m["x"], m["target"], linestyle="none", marker="o", markersize=4,
                    markerfacecolor="white", markeredgecolor=style.PALETTE[1], markeredgewidth=1.0,
                    label=r"measurements $u^*_i$")
        ax.set_xlabel("$x$")
        ax.set_ylabel(r"$u(x; \mathbf{z}^*)$")
        ax.legend(loc="best")
        return fig
    fig, ax = style.figure(width, aspect=0.86)
    X, Y = np.meshgrid(f.x, f.x, indexing="ij")
    pcm = ax.pcolormesh(X, Y, f.values, shading="gouraud", cmap="cividis", rasterized=True)
    ax.contour(X, Y, f.values, levels=8, colors="white", linewidths=0.4, alpha=0.7)
    if m is not None and len(m):
        # each measured node as a grid cell filled with its measured value u*, in the colour scale
        # of the map: where the fit is good the cell vanishes into the field
        h = float(f.x[1] - f.x[0])
        for x, y, t in zip(m["x"], m["y"], m["target"]):
            x0, y0 = max(x - h / 2, 0.0), max(y - h / 2, 0.0)
            ax.add_patch(Rectangle((x0, y0), min(x + h / 2, 1.0) - x0, min(y + h / 2, 1.0) - y0,
                                   facecolor=pcm.cmap(pcm.norm(t)), edgecolor="white", linewidth=0.4))
        ax.plot([], [], marker="s", linestyle="none", markerfacecolor="none", markeredgecolor=style.INK,
                label=r"measured nodes (filled with $u^*_i$)")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=1)
    ax.set_aspect("equal")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("$x$")
    ax.set_ylabel("$y$")
    ax.grid(False)
    cb = fig.colorbar(pcm, ax=ax, shrink=0.9, pad=0.02)
    cb.set_label(r"$u(x, y; \mathbf{z}^*)$")
    cb.outline.set_linewidth(0.4)
    return fig


def h12_ratio(groups, width="double", aspect=0.34, ncols=None):
    """H.12 check: ||g~ - grad F|| / (zeta ||grad F||) per iteration (iterations.csv column
    h12_ratio, written with output.check_h12_every). ``groups``: list of (title, [(label, run)]),
    one panel each, ``ncols`` panels per row (default: one row).
    Values above 1 violate H.12; the share of violating iterations is given in the legend."""
    ncols = ncols or len(groups)
    nrows = -(-len(groups) // ncols)
    fig, axes = style.figure(width, aspect=aspect * nrows, nrows=nrows, ncols=ncols, sharey=True)
    axes = np.atleast_1d(axes).ravel()
    for ax in axes[len(groups):]:
        ax.set_visible(False)
    for ax, (title, series) in zip(axes, groups):
        for i, (lab, r) in enumerate(series):
            it = r.iterations
            d = it[it["h12_ratio"].notna()]
            zeta = float(r.config["step"]["zeta_value"])  # the column holds ||e|| / ||grad F||
            k, v = d["k"].to_numpy(float) + 1, d["h12_ratio"].to_numpy(float) / zeta
            frac = float((v > 1).mean()) if len(v) else np.nan
            share = style.percent(0) if frac == 0 else ("$<$" + style.percent(0.001, 1) if frac < 0.001 else style.percent(frac, 1))
            col = style.PALETTE[[1, 0, 2][i % 3]]
            ax.plot(k, np.maximum(v, 1e-4), color=col, linewidth=0.8 if i == 0 else 1.1,
                    alpha=0.85 if i == 0 else 1.0, label=f"{lab}  ({share} $> 1$)")
        ax.axhspan(1, 1e3, color="#d55e00", alpha=0.06, linewidth=0, zorder=0)
        ax.axhline(1, color=style.INK, linewidth=0.7)
        ax.annotate("H.12 violated", (0.98, 1), xycoords=("axes fraction", "data"), xytext=(0, 4),
                    textcoords="offset points", ha="right", fontsize="x-small", color=style.INK_MUTED, zorder=5,
                    bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=1.0))
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_ylim(1e-3, 1e2)
        _log_axis(ax, numticks=6)
        ax.set_xlabel(XLABEL["iterations"])
        ax.legend(loc="upper left", ncol=1, fontsize="x-small", frameon=True, facecolor="white",
                  edgecolor="none", framealpha=0.9)
        ax.set_title(title, loc="left", fontsize="medium")
    for r in range(nrows):
        axes[r * ncols].set_ylabel(style.H12_RATIO)
    return fig


def sweep_lines(df, x: str, group: str, value: str = "seconds", panels: str | None = None,
                width="double", aspect=0.3, xlabel=None, best=None, logx=False):
    """value vs a swept parameter, one line per ``group`` (e.g. mesh size), one panel per ``panels``
    value; failed runs (converged == False) are drawn as open markers at the top of the axis."""
    keys = list(dict.fromkeys(df[panels])) if panels else [None]
    fig, axes = style.figure(width, aspect=aspect, ncols=len(keys))
    axes = np.atleast_1d(axes)
    gvals = sorted(df[group].unique())
    for ax, key in zip(axes, keys):
        d = df if key is None else df[df[panels] == key]
        for gi, g in enumerate(gvals):
            dd = d[d[group] == g].sort_values(x)
            ok = dd[dd.converged.astype(bool)]
            enc = dict(color=style.PALETTE[[0, 2, 1, 3][gi % 4]], marker=style.MARKERS[gi % 6])
            ax.plot(ok[x], ok[value], color=enc["color"], marker=enc["marker"], markersize=3.6,
                    markerfacecolor="white", markeredgewidth=0.9, linewidth=1.0, label=rf"${group.strip(chr(36))} = {g:g}$")
        if best and key in best:
            ax.axvline(best[key], color=style.INK_MUTED, linewidth=0.6, linestyle=(0, (2, 2)), zorder=0)
        ax.set_yscale("log")
        plain = plt.FuncFormatter(lambda v, _: f"{v:g}")
        ax.yaxis.set_major_formatter(plain)
        ax.yaxis.set_minor_locator(LogLocator(subs=(2.0, 3.0, 5.0), numticks=20))
        ax.yaxis.set_minor_formatter(plain)
        if logx:
            ax.set_xscale("log")
        xs = sorted(d[x].unique())  # ticks at the swept values, written plainly
        ax.set_xticks(xs, [f"{v:g}" for v in xs])
        ax.xaxis.set_minor_locator(plt.NullLocator())
        if key is not None:
            ax.set_title(style.tex(key), loc="left", fontsize="medium")
        ax.set_xlabel(style.tex(xlabel or x))
    axes[0].set_ylabel("Wall time (s)" if value == "seconds" else value)
    axes[0].legend(loc="best", fontsize="x-small")
    return fig


def sweep_heatmap(df, x: str, y: str, value: str = "seconds", fail_col: str = "converged",
                  log=True, width="single", cmap="viridis_r"):
    """Value of a 2-parameter sweep on a grid; failed runs are hatched (not coloured)."""
    piv = df.pivot_table(index=y, columns=x, values=value, aggfunc="median")
    ok = df.pivot_table(index=y, columns=x, values=fail_col, aggfunc="min").reindex_like(piv)
    fig, ax = style.figure(width, aspect=0.85)
    data = np.where(ok.to_numpy(dtype=float) > 0, piv.to_numpy(dtype=float), np.nan)
    norm = plt.matplotlib.colors.LogNorm() if log else None
    im = ax.imshow(data, origin="lower", aspect="auto", cmap=cmap, norm=norm)
    bad = ~(ok.to_numpy(dtype=float) > 0)
    for (r, c) in zip(*np.nonzero(bad)):
        ax.add_patch(plt.Rectangle((c - 0.5, r - 0.5), 1, 1, fill=False, hatch="////",
                                   edgecolor=style.INK_MUTED, linewidth=0))
    for (r, c), v in np.ndenumerate(data):
        if np.isfinite(v):
            ax.text(c, r, f"{v:.2g}", ha="center", va="center", fontsize="x-small",
                    color="white" if im.norm(v) > 0.55 else style.INK)
    ax.set_xticks(range(len(piv.columns)), [f"{v:g}" for v in piv.columns])
    ax.set_yticks(range(len(piv.index)), [f"{v:g}" for v in piv.index])
    ax.set_xlabel(style.tex(x))
    ax.set_ylabel(style.tex(y))
    ax.grid(False)
    cb = fig.colorbar(im, ax=ax, pad=0.02)
    cb.set_label(style.tex(value))
    cb.outline.set_linewidth(0.4)
    return fig
