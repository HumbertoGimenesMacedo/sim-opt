"""A small volume renderer for 3-D states (numba): smoke, its shadow, and opaque markers.

The state is a scalar field on the cells of a box. Every pixel marches a ray through it and
accumulates emission and absorption (front to back); the light comes from above and is attenuated
by the gas it crosses, so a plume shades itself and the ground. Markers (spheres, rods) are drawn
first, with their depth, so that smoke in front of them veils them and smoke behind does not.

Needs numba (``pip install simopt-analysis[volume]``)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numba import njit, prange


@dataclass
class Camera:
    """Perspective camera looking at ``target``; angles in degrees, as in matplotlib."""
    target: np.ndarray
    azimuth: float
    elevation: float
    distance: float
    fov: float = 26.0
    shift: tuple = (0.0, 0.0)  # moves the picture (fractions of its height)

    def frame(self):
        a, e = np.radians(self.azimuth), np.radians(self.elevation)
        back = np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
        right = np.array([-np.sin(a), np.cos(a), 0.0])
        return np.asarray(self.target, float) + self.distance * back, right, np.cross(back, right), -back

    def project(self, p, width: int, height: int):
        """Pixel coordinates (x to the right, y downwards) and depth of points (n, 3)."""
        eye, right, up, fwd = self.frame()
        d = np.atleast_2d(np.asarray(p, float)) - eye
        depth = d @ fwd
        f = 0.5 * height / np.tan(np.radians(0.5 * self.fov))
        return np.column_stack([width * 0.5 + f * (d @ right) / depth + self.shift[0] * height,
                                height * 0.5 - f * (d @ up) / depth - self.shift[1] * height, depth]), f


class Markers:
    """Rods (constant radius in pixels) and spheres, with colours and opacity."""

    def __init__(self):
        self.rows = []

    def rod(self, a, b, color, px: float = 1.0, alpha: float = 1.0):
        self.rows.append((*a, *b, *color, px, alpha, 0.0))

    def sphere(self, p, color, px: float, alpha: float = 1.0):
        self.rows.append((*p, *p, *color, px, alpha, 1.0))

    def path(self, pts, color, px: float = 1.0, alpha: float = 1.0):
        for a, b in zip(pts[:-1], pts[1:]):
            self.rod(a, b, color, px, alpha)

    def array(self):
        return np.array(self.rows, dtype=float).reshape(-1, 12)


@njit(cache=True)
def _draw(rows, pa, pb, order, rgb, alpha, depth):
    """Draws the markers over (rgb, alpha) in the given order; depth keeps the last one per pixel."""
    H, W = alpha.shape
    for q in order:
        ax, ay, az = pa[q]
        bx, by, bz = pb[q]
        r, op, ball = rows[q, 9], rows[q, 10], rows[q, 11] > 0
        dx, dy = bx - ax, by - ay
        L2 = dx * dx + dy * dy
        for j in range(max(0, int(min(ay, by) - r - 1)), min(H, int(max(ay, by) + r + 3))):
            for i in range(max(0, int(min(ax, bx) - r - 1)), min(W, int(max(ax, bx) + r + 3))):
                x, y = i + 0.5 - ax, j + 0.5 - ay
                t = 0.0 if L2 == 0 else min(1.0, max(0.0, (x * dx + y * dy) / L2))
                ex, ey = x - t * dx, y - t * dy
                d = np.sqrt(ex * ex + ey * ey)
                cov = min(1.0, max(0.0, r + 0.5 - d)) * op
                if cov <= 0:
                    continue
                light = 1.0
                if ball and op > 0.8:  # a soft highlight towards the upper left
                    light = 1.12 - 0.45 * min(1.0, np.sqrt((ex + 0.35 * r) ** 2 + (ey + 0.4 * r) ** 2) / (1.5 * r))
                for c in range(3):
                    v = min(1.0, rows[q, 6 + c] * light + (0.10 if light > 1.0 else 0.0))
                    rgb[j, i, c] = rgb[j, i, c] * (1 - cov) + v * cov  # premultiplied
                alpha[j, i] = alpha[j, i] * (1 - cov) + cov
                if cov > 0.3 * op:
                    depth[j, i] = (1 - t) * az + t * bz


@njit(cache=True)
def _sample(u, x, y, z):
    """Trilinear interpolation at cell coordinates, constant beyond the outer cell centres."""
    nx, ny, nz = u.shape
    x = min(max(x - 0.5, 0.0), nx - 1.001)
    y = min(max(y - 0.5, 0.0), ny - 1.001)
    z = min(max(z - 0.5, 0.0), nz - 1.001)
    i, j, k = int(x), int(y), int(z)
    a, b, c = x - i, y - j, z - k
    return ((1 - a) * ((1 - b) * ((1 - c) * u[i, j, k] + c * u[i, j, k + 1])
                       + b * ((1 - c) * u[i, j + 1, k] + c * u[i, j + 1, k + 1]))
            + a * ((1 - b) * ((1 - c) * u[i + 1, j, k] + c * u[i + 1, j, k + 1])
                   + b * ((1 - c) * u[i + 1, j + 1, k] + c * u[i + 1, j + 1, k + 1])))


@njit(parallel=True, cache=True)
def _march(tau, shade, lut, box, eye, right, up, fwd, f, sx, sy, mrgb, malpha, mdepth, paper, ground, out, step, absorb,
           lift):
    H, W = malpha.shape
    nx = tau.shape[0]
    scale = nx / box[0]
    for j in prange(H):
        d = np.empty(3)
        col = np.empty(3)
        for i in range(W):
            px, py = (i + 0.5 - 0.5 * W - sx) / f, -(j + 0.5 - 0.5 * H + sy) / f
            for c in range(3):
                d[c] = fwd[c] + px * right[c] + py * up[c]  # unit depth per unit t
            t0, t1 = 0.0, 1e30
            for c in range(3):
                if abs(d[c]) < 1e-12:
                    if eye[c] < 0 or eye[c] > box[c]:
                        t0, t1 = 1.0, 0.0
                    continue
                a, b = -eye[c] / d[c], (box[c] - eye[c]) / d[c]
                t0, t1 = max(t0, min(a, b)), min(t1, max(a, b))
            col[:] = 0.0
            trans = 1.0
            ma, md = malpha[j, i], mdepth[j, i]
            drawn = ma <= 0
            if t1 > t0:
                norm = np.sqrt(d[0] ** 2 + d[1] ** 2 + d[2] ** 2)
                dt = step / norm
                # a fixed pseudo-random offset per pixel turns slicing rings into fine grain
                h = np.sin(12.9898 * i + 78.233 * j) * 43758.5453
                t = t0 + dt * (h - np.floor(h))
                while t < t1 and trans > 0.004:
                    if not drawn and t >= md:
                        for c in range(3):
                            col[c] += trans * mrgb[j, i, c]
                        trans *= 1 - ma
                        drawn = True
                    x, y, z = (eye[0] + t * d[0]) * scale, (eye[1] + t * d[1]) * scale, (eye[2] + t * d[2]) * scale
                    v = _sample(tau, x, y, z)
                    if v > 1e-3:
                        a = 1 - np.exp(-absorb * v * v * step)
                        s = lift + (1 - lift) * _sample(shade, x, y, z)
                        g = min(v, 1.0) * (lut.shape[0] - 1)
                        k = min(int(g), lut.shape[0] - 2)
                        for c in range(3):
                            col[c] += trans * a * s * (lut[k, c] + (g - k) * (lut[k + 1, c] - lut[k, c]))
                        trans *= 1 - a
                    t += dt
            if not drawn:
                for c in range(3):
                    col[c] += trans * mrgb[j, i, c]
                trans *= 1 - ma
            back = 0.0
            if t1 > t0 and d[2] < 0 and abs(eye[2] + t1 * d[2]) < 1e-6:  # the ray ends on the ground
                x, y = (eye[0] + t1 * d[0]) * scale, (eye[1] + t1 * d[1]) * scale
                back = 1.0 - 0.45 * (1 - _sample(shade, x, y, 0.0))
            for c in range(3):
                out[j, i, c] = col[c] + trans * (ground[c] * back if back > 0 else paper[c])


def _rasterize(markers, camera, width, height, sort=True):
    rgb, alpha = np.zeros((height, width, 3)), np.zeros((height, width))
    depth = np.full((height, width), 1e30)
    if markers is not None and markers.rows:
        rows = markers.array()
        pa, _ = camera.project(rows[:, 0:3], width, height)
        pb, _ = camera.project(rows[:, 3:6], width, height)
        far = -(pa[:, 2] + pb[:, 2])
        _draw(rows, pa, pb, np.argsort(far, kind="stable") if sort else np.arange(len(rows)), rgb, alpha, depth)
    return rgb, alpha, depth


def render(u, box, camera: Camera, width: int, height: int, lut, vmax: float, markers: Markers | None = None,
           overlay: Markers | None = None,
           paper=(1.0, 1.0, 1.0), ground=(0.955, 0.958, 0.965), absorb: float = 9.0, shadow: float = 2.5,
           gamma: float = 0.5, lift: float = 0.55) -> np.ndarray:
    """Image (height, width, 3) in [0, 1] of the field u >= 0, shape (nx, ny, nz), in the box
    (0, box[0]) x (0, box[1]) x (0, box[2]) of cubic cells. ``(u / vmax) ** gamma`` picks the colour
    in ``lut`` (n, 3); its square times ``absorb`` is the opacity per unit length. ``markers`` sit in
    the gas (smoke in front veils them), ``overlay`` is drawn over the picture."""
    v = np.clip(np.asarray(u, float) / vmax, 0.0, None) ** gamma
    cell = box[2] / v.shape[2]
    # light from straight above: what is left of it at the bottom of each cell
    above = np.cumsum((v ** 2)[:, :, ::-1], axis=2)[:, :, ::-1] * cell
    shade = np.exp(-shadow * above)
    rgb, alpha, depth = _rasterize(markers, camera, width, height)
    eye, right, up, fwd = camera.frame()
    f = 0.5 * height / np.tan(np.radians(0.5 * camera.fov))
    out = np.empty((height, width, 3))
    _march(v, shade, np.asarray(lut, float), np.asarray(box, float), eye, right, up, fwd, f, camera.shift[0] * height,
           camera.shift[1] * height, rgb, alpha, depth, np.asarray(paper, float), np.asarray(ground, float), out,
           0.5 * cell, absorb, lift)
    if overlay is not None and overlay.rows:
        rgb, alpha, _ = _rasterize(overlay, camera, width, height, sort=False)
        out = out * (1 - alpha[..., None]) + rgb
    return np.clip(out, 0.0, 1.0)
