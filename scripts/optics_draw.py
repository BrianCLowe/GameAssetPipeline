"""
GameAssetPipeline — Shared pure-NumPy drawing primitives for Data Optics strips.

Zero PIL dependency so it works inside Blender's bundled Python as well as plain CPython.
All canvases are top-down float32 arrays shaped (H, W, 3) or (H, W, 4) holding sRGB [0..1].
"""

from __future__ import annotations

import math

import numpy as np

# ---------------------------------------------------------------------------
# Minimal 5x7 bitmap font (superset of mesh_qa_inspect.py's glyph table)
# ---------------------------------------------------------------------------
FONT_5X7: dict[str, list[str]] = {
    " ": ["00000", "00000", "00000", "00000", "00000", "00000", "00000"],
    "A": ["01110", "10001", "10001", "11111", "10001", "10001", "10001"],
    "B": ["11110", "10001", "10001", "11110", "10001", "10001", "11110"],
    "C": ["01111", "10000", "10000", "10000", "10000", "10000", "01111"],
    "D": ["11110", "10001", "10001", "10001", "10001", "10001", "11110"],
    "E": ["11111", "10000", "10000", "11110", "10000", "10000", "11111"],
    "F": ["11111", "10000", "10000", "11110", "10000", "10000", "10000"],
    "G": ["01111", "10000", "10000", "10011", "10001", "10001", "01111"],
    "H": ["10001", "10001", "10001", "11111", "10001", "10001", "10001"],
    "I": ["01110", "00100", "00100", "00100", "00100", "00100", "01110"],
    "J": ["00111", "00010", "00010", "00010", "10010", "10010", "01100"],
    "K": ["10001", "10010", "10100", "11000", "10100", "10010", "10001"],
    "L": ["10000", "10000", "10000", "10000", "10000", "10000", "11111"],
    "M": ["10001", "11011", "10101", "10101", "10001", "10001", "10001"],
    "N": ["10001", "11001", "10101", "10011", "10001", "10001", "10001"],
    "O": ["01110", "10001", "10001", "10001", "10001", "10001", "01110"],
    "P": ["11110", "10001", "10001", "11110", "10000", "10000", "10000"],
    "Q": ["01110", "10001", "10001", "10001", "10101", "10010", "01101"],
    "R": ["11110", "10001", "10001", "11110", "10100", "10010", "10001"],
    "S": ["01111", "10000", "10000", "01110", "00001", "00001", "11110"],
    "T": ["11111", "00100", "00100", "00100", "00100", "00100", "00100"],
    "U": ["10001", "10001", "10001", "10001", "10001", "10001", "01110"],
    "V": ["10001", "10001", "10001", "10001", "10001", "01010", "00100"],
    "W": ["10001", "10001", "10001", "10101", "10101", "11011", "10001"],
    "X": ["10001", "10001", "01010", "00100", "01010", "10001", "10001"],
    "Y": ["10001", "10001", "01010", "00100", "00100", "00100", "00100"],
    "Z": ["11111", "00001", "00010", "00100", "01000", "10000", "11111"],
    "0": ["01110", "10011", "10101", "10101", "11001", "10001", "01110"],
    "1": ["00100", "01100", "00100", "00100", "00100", "00100", "01110"],
    "2": ["01110", "10001", "00001", "00110", "01000", "10000", "11111"],
    "3": ["11110", "00001", "00001", "01110", "00001", "00001", "11110"],
    "4": ["00010", "00110", "01010", "10010", "11111", "00010", "00010"],
    "5": ["11111", "10000", "11110", "00001", "00001", "10001", "01110"],
    "6": ["01110", "10000", "11110", "10001", "10001", "10001", "01110"],
    "7": ["11111", "00001", "00010", "00100", "01000", "01000", "01000"],
    "8": ["01110", "10001", "10001", "01110", "10001", "10001", "01110"],
    "9": ["01110", "10001", "10001", "01111", "00001", "00001", "01110"],
    ":": ["00000", "00100", "00100", "00000", "00100", "00100", "00000"],
    ".": ["00000", "00000", "00000", "00000", "00000", "00110", "00110"],
    ",": ["00000", "00000", "00000", "00000", "00000", "00100", "01000"],
    "-": ["00000", "00000", "00000", "11111", "00000", "00000", "00000"],
    "+": ["00000", "00100", "00100", "11111", "00100", "00100", "00000"],
    "/": ["00001", "00010", "00100", "00100", "01000", "10000", "00000"],
    "|": ["00100", "00100", "00100", "00100", "00100", "00100", "00100"],
    "(": ["00010", "00100", "01000", "01000", "01000", "00100", "00010"],
    ")": ["01000", "00100", "00010", "00010", "00010", "00100", "01000"],
    "[": ["01110", "01000", "01000", "01000", "01000", "01000", "01110"],
    "]": ["01110", "00010", "00010", "00010", "00010", "00010", "01110"],
    "%": ["11001", "11010", "00100", "00100", "01011", "10011", "00000"],
    "_": ["00000", "00000", "00000", "00000", "00000", "00000", "11111"],
    "=": ["00000", "00000", "11111", "00000", "11111", "00000", "00000"],
    "&": ["01100", "10010", "10100", "01000", "10101", "10010", "01101"],
    ">": ["10000", "01000", "00100", "00010", "00100", "01000", "10000"],
    "<": ["00001", "00010", "00100", "01000", "00100", "00010", "00001"],
    "#": ["01010", "11111", "01010", "01010", "01010", "11111", "01010"],
    "*": ["00000", "10101", "01110", "11111", "01110", "10101", "00000"],
    "!": ["00100", "00100", "00100", "00100", "00100", "00000", "00100"],
    "?": ["01110", "10001", "00001", "00110", "00100", "00000", "00100"],
    "'": ["00100", "00100", "00000", "00000", "00000", "00000", "00000"],
    "~": ["00000", "00000", "01000", "10101", "00010", "00000", "00000"],
}


def draw_text(canvas: np.ndarray, text: str, x0: int, y0: int, color=(0.94, 0.95, 0.97), scale: int = 2) -> int:
    """Draw crisp bitmap text onto a top-down canvas. Returns the x cursor after the text."""
    h, w = canvas.shape[:2]
    col = np.array(color[:3], dtype=np.float32)
    cx = x0
    for ch in text.upper():
        glyph = FONT_5X7.get(ch, FONT_5X7[" "])
        for gy, row in enumerate(glyph):
            for gx, bit in enumerate(row):
                if bit == "1":
                    py0 = y0 + gy * scale
                    px0 = cx + gx * scale
                    if 0 <= py0 < h and 0 <= px0 < w:
                        canvas[py0 : min(h, py0 + scale), px0 : min(w, px0 + scale), :3] = col
        cx += 6 * scale
    return cx


def text_width(text: str, scale: int = 2) -> int:
    return len(text) * 6 * scale


def draw_text_boxed(canvas: np.ndarray, text: str, x0: int, y0: int, color, scale: int = 2, bg=(0.05, 0.05, 0.06)) -> None:
    h, w = canvas.shape[:2]
    tw = text_width(text, scale)
    th = 7 * scale
    x0 = int(max(0, min(w - tw - 4, x0)))
    y0 = int(max(0, min(h - th - 4, y0)))
    canvas[y0 : y0 + th + 4, x0 : x0 + tw + 4, :3] = np.array(bg[:3], dtype=np.float32)
    draw_text(canvas, text, x0 + 2, y0 + 2, color, scale)


def _clip_segment_to_rect(
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    xmin: float,
    ymin: float,
    xmax: float,
    ymax: float,
) -> tuple[float, float, float, float] | None:
    """Liang-Barsky segment clipping against axis-aligned bounds."""
    dx = x1 - x0
    dy = y1 - y0
    t0, t1 = 0.0, 1.0
    for p, q in (
        (-dx, x0 - xmin),
        (dx, xmax - x0),
        (-dy, y0 - ymin),
        (dy, ymax - y0),
    ):
        if p == 0.0:
            if q < 0.0:
                return None
        else:
            r = q / p
            if p < 0.0:
                if r > t1:
                    return None
                if r > t0:
                    t0 = r
            else:
                if r < t0:
                    return None
                if r < t1:
                    t1 = r
    return (x0 + t0 * dx, y0 + t0 * dy, x0 + t1 * dx, y0 + t1 * dy)


def draw_line(canvas: np.ndarray, p0, p1, color, thickness: int = 1) -> None:
    """Anti-gap line rasterizer (dense sampling + square brush)."""
    h, w = canvas.shape[:2]
    if h <= 0 or w <= 0:
        return
    x0, y0 = float(p0[0]), float(p0[1])
    x1, y1 = float(p1[0]), float(p1[1])
    if not (math.isfinite(x0) and math.isfinite(y0) and math.isfinite(x1) and math.isfinite(y1)):
        return
    margin = float(max(1, thickness))
    clipped = _clip_segment_to_rect(x0, y0, x1, y1, -margin, -margin, (w - 1) + margin, (h - 1) + margin)
    if clipped is None:
        return
    x0, y0, x1, y1 = clipped
    max_n = max(w, h) * 4
    n = min(max_n, int(max(abs(x1 - x0), abs(y1 - y0)) * 2.0) + 2)
    xs = np.linspace(x0, x1, n)
    ys = np.linspace(y0, y1, n)
    col = np.array(color[:3], dtype=np.float32)
    r = max(0, thickness // 2)
    lo = -r
    hi = thickness - r
    for dy in range(lo, hi):
        for dx in range(lo, hi):
            xi = np.round(xs).astype(np.int64) + dx
            yi = np.round(ys).astype(np.int64) + dy
            ok = (xi >= 0) & (xi < w) & (yi >= 0) & (yi < h)
            canvas[yi[ok], xi[ok], :3] = col


def draw_segments(canvas: np.ndarray, seg_px: np.ndarray, seg_colors: np.ndarray, thickness: int = 2) -> None:
    """Vectorized multi-segment rasterizer. seg_px: (S, 2, 2) pixel coords, seg_colors: (S, 3)."""
    if len(seg_px) == 0:
        return
    h, w = canvas.shape[:2]
    if h <= 0 or w <= 0:
        return
    seg_px = np.asarray(seg_px, dtype=np.float64)
    seg_colors = np.asarray(seg_colors, dtype=np.float32)[:, :3]
    finite = np.all(np.isfinite(seg_px), axis=(1, 2))
    if not np.any(finite):
        return
    seg_px = seg_px[finite]
    seg_colors = seg_colors[finite]

    margin = float(max(1, thickness))
    in_bounds = (
        (np.maximum(seg_px[:, 0, 0], seg_px[:, 1, 0]) >= -margin)
        & (np.minimum(seg_px[:, 0, 0], seg_px[:, 1, 0]) <= (w - 1) + margin)
        & (np.maximum(seg_px[:, 0, 1], seg_px[:, 1, 1]) >= -margin)
        & (np.minimum(seg_px[:, 0, 1], seg_px[:, 1, 1]) <= (h - 1) + margin)
    )
    if not np.any(in_bounds):
        return
    seg_px = seg_px[in_bounds]
    seg_colors = seg_colors[in_bounds]

    lens = np.max(np.abs(seg_px[:, 1, :] - seg_px[:, 0, :]), axis=1)
    r = max(0, thickness // 2)
    max_points_per_batch = 2_000_000

    # Bucket by segment length so a few long segments never trigger O(S * max_len) allocations
    buckets = ((0.0, 8.0), (8.0, 64.0), (64.0, 512.0))
    for lo_len, hi_len in buckets:
        if lo_len == 0.0:
            mask = lens <= hi_len
        else:
            mask = (lens > lo_len) & (lens <= hi_len)
        if not np.any(mask):
            continue
        sub_px = seg_px[mask]
        sub_col = seg_colors[mask]
        sub_max = float(np.max(lens[mask]))
        n_samp = int(np.clip(sub_max * 2.0 + 2, 2, 1026))
        t = np.linspace(0.0, 1.0, n_samp)[None, :, None]
        chunk_sz = max(1, max_points_per_batch // n_samp)
        for start in range(0, len(sub_px), chunk_sz):
            c_px = sub_px[start : start + chunk_sz]
            c_col = sub_col[start : start + chunk_sz]
            pts = (c_px[:, 0:1, :] * (1.0 - t) + c_px[:, 1:2, :] * t).reshape(-1, 2)
            cols = np.repeat(c_col[:, None, :], n_samp, axis=1).reshape(-1, 3)
            for dy in range(-r, thickness - r):
                for dx in range(-r, thickness - r):
                    xi = np.round(pts[:, 0]).astype(np.int64) + dx
                    yi = np.round(pts[:, 1]).astype(np.int64) + dy
                    ok = (xi >= 0) & (xi < w) & (yi >= 0) & (yi < h)
                    canvas[yi[ok], xi[ok], :3] = cols[ok]

    # Very long segments clip cleanly via draw_line (prevents huge off-canvas sampling)
    long_idx = np.flatnonzero(lens > 512.0)
    for idx in long_idx:
        draw_line(canvas, seg_px[idx, 0], seg_px[idx, 1], seg_colors[idx], thickness=thickness)


def fill_even_odd(canvas: np.ndarray, seg_px: np.ndarray, color, alpha: float = 1.0) -> None:
    """Scanline even-odd polygon fill from an unordered soup of closed-loop boundary segments."""
    h, w = canvas.shape[:2]
    seg_px = np.asarray(seg_px, dtype=np.float64)
    if h <= 0 or w <= 0 or seg_px.size == 0:
        return
    if seg_px.ndim != 3 or seg_px.shape[1:] != (2, 2):
        return
    finite = np.all(np.isfinite(seg_px), axis=(1, 2))
    if not np.any(finite):
        return
    seg_px = seg_px[finite]
    y0s = seg_px[:, 0, 1]
    y1s = seg_px[:, 1, 1]
    x0s = seg_px[:, 0, 0]
    x1s = seg_px[:, 1, 0]
    y_lo = min(float(y0s.min()), float(y1s.min()))
    y_hi = max(float(y0s.max()), float(y1s.max()))
    if y_hi < 0.0 or y_lo > (h - 1):
        return
    ymin = int(max(0, math.floor(y_lo)))
    ymax = int(min(h - 1, math.ceil(y_hi)))
    col = np.array(color[:3], dtype=np.float32)
    for row in range(ymin, ymax + 1):
        yc = row + 0.5
        crosses = ((y0s <= yc) & (y1s > yc)) | ((y1s <= yc) & (y0s > yc))
        if not np.any(crosses):
            continue
        ya = y0s[crosses]
        yb = y1s[crosses]
        xa = x0s[crosses]
        xb = x1s[crosses]
        xs = xa + (yc - ya) * (xb - xa) / (yb - ya)
        xs = np.sort(xs[np.isfinite(xs)])
        for i in range(0, len(xs) - 1, 2):
            x_lo = float(xs[i])
            x_hi = float(xs[i + 1])
            if not (math.isfinite(x_lo) and math.isfinite(x_hi)):
                continue
            c0 = int(max(0, math.ceil(x_lo - 0.5)))
            c1 = int(min(w - 1, math.floor(x_hi - 0.5)))
            if c1 >= c0:
                if alpha >= 1.0:
                    canvas[row, c0 : c1 + 1, :3] = col
                else:
                    canvas[row, c0 : c1 + 1, :3] = canvas[row, c0 : c1 + 1, :3] * (1.0 - alpha) + col * alpha


def draw_ring(canvas: np.ndarray, cx: float, cy: float, radius: float, color, thickness: int = 2) -> None:
    h, w = canvas.shape[:2]
    if (
        h <= 0
        or w <= 0
        or thickness <= 0
        or not (math.isfinite(cx) and math.isfinite(cy) and math.isfinite(radius))
        or radius <= 0.0
    ):
        return
    max_r = radius + thickness - 1
    cap_n = max(w, h) * 8
    n = cap_n if (max_r * 8.0 >= cap_n) else min(cap_n, int(max(24, max_r * 8.0)))
    ang = np.linspace(0.0, 2.0 * np.pi, n)
    col = np.array(color[:3], dtype=np.float32)
    for tr in range(thickness):
        rr = radius + tr
        xf = np.round(cx + rr * np.cos(ang))
        yf = np.round(cy + rr * np.sin(ang))
        ok = np.isfinite(xf) & np.isfinite(yf) & (xf >= 0) & (xf < w) & (yf >= 0) & (yf < h)
        if np.any(ok):
            canvas[yf[ok].astype(np.int64), xf[ok].astype(np.int64), :3] = col


def srgb_to_linear(c: np.ndarray) -> np.ndarray:
    c = np.clip(c, 0.0, 1.0)
    return np.where(c <= 0.04045, c / 12.92, np.power((c + 0.055) / 1.055, 2.4))


def linear_to_srgb(c: np.ndarray) -> np.ndarray:
    c = np.clip(c, 0.0, 1.0)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * np.power(c, 1.0 / 2.4) - 0.055)
