"""
GameAssetPipeline — Gate 1 reference pose: find the camera behind an angled reference picture (NumPy only).

Used by scripts/mesh_qa_inspect.py for --ref-front-three-quarter, --ref-rear-three-quarter and --ref-top. The model's surface
points are seen from many cameras, and the camera whose outline overlaps the picture's outline best is kept.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

FRAME_H, FRAME_W = 64, 320


@dataclass
class Pose:
    yaw_deg: float = 0.0        # from the model's front, positive towards the same side as the contact sheet's OBLIQUE 35
    pitch_deg: float = 0.0      # camera above the model
    distance: float = 0.0       # camera distance over the model's bounding radius; 0 = the lens of the straight views
    picture_turns: int = 0      # quarter turns anticlockwise that bring the picture upright
    outline_iou: float = 0.0


def _close(mask: np.ndarray, steps: int = 2) -> np.ndarray:
    for grow in (True, False):
        for _ in range(steps):
            p = np.pad(mask, 1, constant_values=not grow)
            near = (p[:-2, 1:-1], p[2:, 1:-1], p[1:-1, :-2], p[1:-1, 2:])
            mask = np.logical_or.reduce((mask, *near)) if grow else np.logical_and.reduce((mask, *near))
    return mask


def _frame_outline(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Points (x right, y down) as a filled outline, scaled to the frame's height and centred like the reference panels."""
    w, h = np.ptp(x), max(np.ptp(y), 1e-9)
    scale = min((FRAME_H - 1) / h, (FRAME_W - 1) / max(w, 1e-9))
    m = np.zeros((FRAME_H + 8, FRAME_W + 8), dtype=bool)
    m[((y - y.min()) * scale + 4 + (FRAME_H - 1 - h * scale) / 2).astype(int), ((x - x.min()) * scale + 4 + (FRAME_W - 1 - w * scale) / 2).astype(int)] = True
    return _close(m)


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    return float((a & b).sum()) / max(1, int((a | b).sum()))


def camera_axes(yaw_rad: float, pitch_rad: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(towards the camera, picture right, picture up) for world yaw 0 = camera on -Y. Straight down, up is the model's front."""
    cy, sy, cp, sp = math.cos(yaw_rad), math.sin(yaw_rad), math.cos(pitch_rad), math.sin(pitch_rad)
    to_cam = np.array([cp * sy, -cp * cy, sp])
    right = np.array([cy, sy, 0.0])
    return to_cam, right, np.cross(to_cam, right)


def _outline_from(points: np.ndarray, yaw_rad: float, pitch_rad: float, distance: float) -> np.ndarray:
    to_cam, right, up = camera_axes(yaw_rad, pitch_rad)
    depth = distance - points @ to_cam
    return _frame_outline(points @ right / depth, -(points @ up) / depth)


def _picture_outline(mask: np.ndarray, turns: int = 0) -> np.ndarray:
    ys, xs = np.nonzero(np.rot90(mask, turns))
    return _frame_outline(xs.astype(float), ys.astype(float))


def find_three_quarter(points: np.ndarray, mask: np.ndarray, base_yaw_deg: float, rear: bool) -> Pose:
    """`points` are centred and divided by the bounding radius. A mirrored outline fits front and rear alike, hence `rear`."""
    want = _picture_outline(mask)
    middle = 180.0 if rear else 0.0

    def best(yaws, pitches, distances) -> Pose:
        found = Pose()
        for yaw in yaws:
            for pitch in pitches:
                for dist in distances:
                    iou = _iou(want, _outline_from(points, math.radians(base_yaw_deg + yaw), math.radians(pitch), dist))
                    if iou > found.outline_iou:
                        found = Pose(float(yaw), float(pitch), float(dist), 0, iou)
        return found

    p = best(middle + np.arange(-80, 81, 10), np.arange(0, 51, 10), (3.0, 7.0))
    for step in (5.0, 2.0, 1.0):
        p = max(p, best(p.yaw_deg + step * np.arange(-1, 2), np.clip(p.pitch_deg + step * np.arange(-1, 2), -10, 80),
                        np.unique(np.clip(p.distance * np.array([0.8, 1.0, 1.25]), 2.2, 20.0))), key=lambda q: q.outline_iou)
    p.yaw_deg = (p.yaw_deg + 180.0) % 360.0 - 180.0
    return p


def find_top(points: np.ndarray, mask: np.ndarray, base_yaw_deg: float, nose: str) -> Pose:
    """Straight-down picture. `nose` is the side of the picture the front points to, or auto to try all four."""
    turns = {"up": [0], "right": [1], "down": [2], "left": [3]}.get(nose, [0, 1, 2, 3])
    # Seen from above with the front up, the camera stands behind the model
    yaw = base_yaw_deg + 180.0
    seen = _outline_from(points, math.radians(yaw), math.radians(90.0), 20.0)
    iou, turn = max((_iou(seen, _picture_outline(mask, t)), -t) for t in turns)
    return Pose(180.0, 90.0, 20.0, -turn, iou)
