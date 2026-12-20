"""
GameAssetPipeline — Shared pure-NumPy drawing primitives for Data Optics strips.

Zero PIL dependency so it works inside Blender's bundled Python as well as plain CPython.
All canvases are top-down float32 arrays shaped (H, W, 3) or (H, W, 4) holding sRGB [0..1].
"""

from __future__ import annotations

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
    canvas[y0 : y0 + th + 4, x0 : x0 + tw + 4, :3] = np.array(bg, dtype=np.float32)
    draw_text(canvas, text, x0 + 2, y0 + 2, color, scale)


def draw_line(canvas: np.ndarray, p0, p1, color, thickness: int = 1) -> None:
    """Anti-gap line rasterizer (dense sampling + square brush)."""
    h, w = canvas.shape[:2]
    x0, y0 = float(p0[0]), float(p0[1])
    x1, y1 = float(p1[0]), float(p1[1])
    n = int(max(abs(x1 - x0), abs(y1 - y0)) * 2.0) + 2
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
    lens = np.max(np.abs(seg_px[:, 1, :] - seg_px[:, 0, :]), axis=1)
    n_samp = int(np.clip(np.max(lens) * 2.0 + 2, 2, 4096))
    t = np.linspace(0.0, 1.0, n_samp)[None, :, None]
    pts = seg_px[:, 0:1, :] * (1.0 - t) + seg_px[:, 1:2, :] * t  # (S, n, 2)
    cols = np.repeat(seg_colors[:, None, :], n_samp, axis=1).reshape(-1, 3)
    pts = pts.reshape(-1, 2)
    r = max(0, thickness // 2)
    for dy in range(-r, thickness - r):
        for dx in range(-r, thickness - r):
            xi = np.round(pts[:, 0]).astype(np.int64) + dx
            yi = np.round(pts[:, 1]).astype(np.int64) + dy
            ok = (xi >= 0) & (xi < w) & (yi >= 0) & (yi < h)
            canvas[yi[ok], xi[ok], :3] = cols[ok]


def fill_even_odd(canvas: np.ndarray, seg_px: np.ndarray, color, alpha: float = 1.0) -> None:
    """Scanline even-odd polygon fill from an unordered soup of closed-loop boundary segments."""
    if len(seg_px) == 0:
        return
    h, w = canvas.shape[:2]
    y0s = seg_px[:, 0, 1]
    y1s = seg_px[:, 1, 1]
    x0s = seg_px[:, 0, 0]
    x1s = seg_px[:, 1, 0]
    ymin = int(max(0, np.floor(min(y0s.min(), y1s.min()))))
    ymax = int(min(h - 1, np.ceil(max(y0s.max(), y1s.max()))))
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
        xs = np.sort(xa + (yc - ya) * (xb - xa) / (yb - ya))
        for i in range(0, len(xs) - 1, 2):
            c0 = int(max(0, np.ceil(xs[i] - 0.5)))
            c1 = int(min(w - 1, np.floor(xs[i + 1] - 0.5)))
            if c1 >= c0:
                if alpha >= 1.0:
                    canvas[row, c0 : c1 + 1, :3] = col
                else:
                    canvas[row, c0 : c1 + 1, :3] = canvas[row, c0 : c1 + 1, :3] * (1.0 - alpha) + col * alpha


def draw_ring(canvas: np.ndarray, cx: float, cy: float, radius: float, color, thickness: int = 2) -> None:
    h, w = canvas.shape[:2]
    n = int(max(24, radius * 8))
    ang = np.linspace(0.0, 2.0 * np.pi, n)
    col = np.array(color[:3], dtype=np.float32)
    for tr in range(thickness):
        rr = radius + tr
        xi = np.round(cx + rr * np.cos(ang)).astype(np.int64)
        yi = np.round(cy + rr * np.sin(ang)).astype(np.int64)
        ok = (xi >= 0) & (xi < w) & (yi >= 0) & (yi < h)
        canvas[yi[ok], xi[ok], :3] = col


def srgb_to_linear(c: np.ndarray) -> np.ndarray:
    c = np.clip(c, 0.0, 1.0)
    return np.where(c <= 0.04045, c / 12.92, np.power((c + 0.055) / 1.055, 2.4))


def linear_to_srgb(c: np.ndarray) -> np.ndarray:
    c = np.clip(c, 0.0, 1.0)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * np.power(c, 1.0 / 2.4) - 0.055)
