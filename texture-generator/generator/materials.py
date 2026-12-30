"""Seamless tiles and relief from estimated material maps. numpy, scipy and Pillow only.

Conner Ward via Claude Code 2026

Conventions: arrays are [row, col]; heights are in pixels, larger = towards the viewer;
normals are unit vectors in the OpenGL convention (+Y towards row 0), as three.js expects.
Everything here is periodic: the last row and column meet the first.
"""

import io
from dataclasses import dataclass

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

# Below this agreement between the height estimate and the integrated normals, the height
# estimate is following the colours and not the surface, so it is ignored.
MIN_AGREEMENT = 0.4
# Relief shallower than this share of the tile is not stretched to the full range, so a flat
# painted surface stays flat and its noise is not blown up.
MIN_RELIEF = 0.005


@dataclass
class Maps:
    """height 0..1 (0.5 = middle), normal unit vectors, roughness 0..1"""

    height: np.ndarray
    normal: np.ndarray
    roughness: np.ndarray


def _blur(a: np.ndarray, sigma: float, mode: str = "wrap") -> np.ndarray:
    return gaussian_filter(a, [sigma, sigma] + [0] * (a.ndim - 2), mode=mode)


# ── Seam cut ───────────────────────────────────────────────────────────────


def _cheapest_cut(cost: np.ndarray, closed: bool) -> np.ndarray:
    """Column of the cheapest path down cost[n, w], one step at a time.

    closed: the last row has to meet the first.
    """

    def run(c):
        total = c.copy()
        for i in range(1, len(c)):
            p = np.pad(total[i - 1], 1, constant_values=1e18)
            total[i] += np.minimum(np.minimum(p[:-2], p[1:-1]), p[2:])
        j = int(total[-1].argmin())
        out = [j]
        for i in range(len(c) - 2, -1, -1):
            a = max(0, j - 1)
            j = a + int(total[i, a : j + 2].argmin())
            out.append(j)
        return np.array(out[::-1])

    if not closed:
        return run(cost)
    start = run(np.vstack([cost, cost]))[len(cost)]
    c = cost.copy()
    away = np.abs(np.arange(cost.shape[1]) - start)
    c[0, away > 0] = 1e9
    c[-1, away > 1] = 1e9
    return run(c)


def _wrap_x(im: np.ndarray, over: int, closed: bool, feather: float = 3.0) -> np.ndarray:
    """[h, w, c] -> [h, w - over, c]: the right margin is laid over the left one."""
    w = im.shape[1] - over
    a, b = im[:, w:], im[:, :over]  # a runs on past the right edge, b is the true left edge
    d = gaussian_filter(((a - b) ** 2).sum(-1), 2.0)
    d = d + 0.02 * d.mean()
    x = np.arange(over)
    d = d + 1e3 * ((x < 12) | (x > over - 13))
    cut = _cheapest_cut(d, closed)
    m = 1 / (1 + np.exp(-(x[None] - cut[:, None]) / feather))[..., None]
    out = im[:, :w].copy()
    out[:, :over] = a * (1 - m) + b * m
    return out


def _crop_cost(im: np.ndarray, over: int, closed: bool) -> float:
    w = im.shape[1] - over
    d = gaussian_filter(((im[:, w:] - im[:, :over]) ** 2).sum(-1), 0.7)
    d[:, :2] += 1e4
    d[:, -2:] += 1e4
    along = d[np.arange(len(d)), _cheapest_cut(d, closed)]
    return float(along.mean() + 0.5 * np.percentile(along, 95))


def _best_crop(image: Image.Image, aspect: float) -> tuple[int, int, int, int, int, int]:
    """x, y, width, height, overlap x, overlap y of the crop whose two cuts show least."""
    s = 8
    w, h = image.width // s, image.height // s
    im = np.asarray(image.resize((w, h), Image.LANCZOS), dtype=np.float64)
    full = min(w, h * aspect)
    best = None
    for share in np.arange(0.76, 0.93, 0.02):
        tw, th = int(full * share), int(full * share / aspect)
        ox, oy = min(w - tw, tw // 5), min(h - th, th // 5)
        for x in sorted({0, (w - tw - ox) // 2, w - tw - ox}):
            for y in sorted({0, (h - th - oy) // 2, h - th - oy}):
                a = im[y : y + th + oy, x : x + tw + ox]
                cost = _crop_cost(a, ox, False)
                cost += _crop_cost(np.swapaxes(a[:, :tw], 0, 1), oy, True)
                if best is None or cost < best[0]:
                    best = (cost, x, y, tw, th, ox, oy)
    return tuple(v * s for v in best[1:])


def seamless_tile(image: Image.Image, width: int, height: int) -> Image.Image:
    """Cut a picture to a tile of width x height whose opposite edges meet."""
    image = image.convert("RGB")
    x, y, tw, th, ox, oy = _best_crop(image, width / height)
    im = np.asarray(image, dtype=np.float64)[y : y + th + oy, x : x + tw + ox]
    im = _wrap_x(im, ox, closed=False)
    im = np.swapaxes(_wrap_x(np.swapaxes(im, 0, 1), oy, closed=True), 0, 1)
    tile = Image.fromarray(im.clip(0, 255).round().astype(np.uint8))
    return resize_periodic(tile, width, height)


def pad_periodic(image: Image.Image, pad: int) -> Image.Image:
    a = np.asarray(image)
    widths = ((pad, pad), (pad, pad)) + ((0, 0),) * (a.ndim - 2)
    return Image.fromarray(np.pad(a, widths, mode="wrap"))


def resize_periodic(image: Image.Image, width: int, height: int) -> Image.Image:
    """Resize without breaking the edges: the filter sees the other side of the tile."""
    if image.size == (width, height):
        return image
    w, h, pad = *image.size, 32
    return pad_periodic(image, pad).resize(
        (width, height), Image.LANCZOS, box=(pad, pad, pad + w, pad + h)
    )


# ── Relief ─────────────────────────────────────────────────────────────────


def integrate(normal: np.ndarray) -> np.ndarray:
    """Periodic least-squares surface of a normal map; height in pixels, mean 0."""
    z = np.clip(normal[..., 2], 0.12, 1)
    p, q = -normal[..., 0] / z, normal[..., 1] / z  # dh/dcol, dh/drow
    h, w = p.shape
    fx, fy = np.meshgrid(2 * np.pi * np.fft.fftfreq(w), 2 * np.pi * np.fft.fftfreq(h))
    d = fx * fx + fy * fy
    d[0, 0] = 1
    spectrum = (-1j * fx * np.fft.fft2(p) - 1j * fy * np.fft.fft2(q)) / d
    spectrum[0, 0] = 0
    return np.real(np.fft.ifft2(spectrum))


def fuse(normal: np.ndarray, height: np.ndarray) -> tuple[np.ndarray, float]:
    """Broad form from the height estimate, everything finer from the normals.

    Returns the relief in pixels and how well the two estimates agree (-1..1). If they do
    not agree, the height estimate is dropped and the normals give the form at every size.
    """
    fine = integrate(normal)
    sigma = max(2.0, 0.005 * normal.shape[1])
    a = _blur(fine, 2) - _blur(fine, 2 * sigma)
    b = _blur(height, 2) - _blur(height, 2 * sigma)
    power = np.sqrt((a * a).sum() * (b * b).sum())
    agreement = float((a * b).sum() / power) if power > 1e-9 else 0.0
    if agreement < MIN_AGREEMENT:
        return fine, agreement
    per_pixel = (a * b).sum() / (a * a).sum()  # height units per pixel of relief
    return _blur(height, sigma) / per_pixel + fine - _blur(fine, sigma), agreement


def normals(relief: np.ndarray) -> np.ndarray:
    dx = (np.roll(relief, -1, 1) - np.roll(relief, 1, 1)) / 2
    dy = (np.roll(relief, -1, 0) - np.roll(relief, 1, 0)) / 2
    n = np.stack([-dx, dy, np.ones_like(dx)], -1)
    return n / np.linalg.norm(n, axis=-1, keepdims=True)


def scale_slopes(normal: np.ndarray, strength: float) -> np.ndarray:
    n = normal * np.array([strength, strength, 1.0])
    return n / np.linalg.norm(n, axis=-1, keepdims=True)


def to_unit(relief: np.ndarray) -> np.ndarray:
    """Relief in pixels -> 0..1 around 0.5."""
    lo, hi = np.percentile(relief, [0.05, 99.95])
    span = max(hi - lo, MIN_RELIEF * relief.shape[1])
    return np.clip(0.5 + (relief - (lo + hi) / 2) / span, 0, 1)


# ── PNG ────────────────────────────────────────────────────────────────────


def png(image: Image.Image) -> bytes:
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


def png_gray16(a: np.ndarray) -> bytes:
    return png(Image.fromarray((np.clip(a, 0, 1) * 65535).round().astype(np.uint16)))


def png_gray8(a: np.ndarray) -> bytes:
    return png(Image.fromarray((np.clip(a, 0, 1) * 255).round().astype(np.uint8)))


def png_normal(n: np.ndarray) -> bytes:
    return png(Image.fromarray(((n + 1) * 127.5).round().clip(0, 255).astype(np.uint8)))
