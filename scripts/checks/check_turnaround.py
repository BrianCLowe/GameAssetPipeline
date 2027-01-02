#!/usr/bin/env python3
"""Fail when the turnaround lens misses mismatched views, or faults views that agree.

Fix: run_turnaround_optics or _compare_mirrored in scripts/artcraft_qa_inspect.py.
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from artcraft_qa_inspect import run_turnaround_optics  # noqa: E402

BODY = (150, 60, 50, 255)


def front(bag_right: bool | None = None, top: int = 120) -> Image.Image:
    img = Image.new("RGBA", (400, 400))
    draw = ImageDraw.Draw(img)
    draw.rectangle((120, top, 280, 320), fill=BODY)
    if bag_right is not None:
        draw.rectangle((280, 180, 370, 300) if bag_right else (30, 180, 120, 300), fill=BODY)
    return img


def side(nose_px: int = 60, top: int = 120) -> Image.Image:
    """A cart seen from its left: cabin behind, low nose in front, so the nose points left."""
    img = Image.new("RGBA", (700, 400))
    draw = ImageDraw.Draw(img)
    draw.rectangle((220, top, 600, 320), fill=BODY)
    draw.rectangle((100, 320 - nose_px, 220, 320), fill=BODY)
    return img


def framed(img: Image.Image) -> Image.Image:
    """The same outline with a large real hole in it."""
    ImageDraw.Draw(img).rectangle((150, 190, 250, 300), fill=(0, 0, 0, 0))
    return img


def holed_background(img: Image.Image) -> Image.Image:
    """A background that is still opaque, with only a patch erased."""
    full = Image.new("RGBA", img.size, (90, 90, 95, 255))
    full.alpha_composite(img)
    ImageDraw.Draw(full).rectangle((150, 190, 250, 300), fill=(0, 0, 0, 0))
    return full


def mirrored(img: Image.Image) -> Image.Image:
    return img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)


def reflected(img: Image.Image) -> Image.Image:
    """An opaque picture on a dark floor with broken-up reflections below and a dark middle that melts into the background."""
    arr = np.zeros((img.height, img.width, 3), np.uint8) + np.uint8([14, 15, 18])
    mask = np.array(img)[:, :, 3] > 0
    stripes = (np.arange(img.width) // 9) % 2 == 0
    arr[mask & stripes] = BODY[:3]
    floor = np.roll(mask, 90, axis=0)
    floor[:325] = False
    arr[floor & stripes] = (70, 40, 30)
    return Image.fromarray(arr)


def main() -> int:
    cases = [
        ("views that agree", (front(), side(), front(), mirrored(side())), "", ""),
        ("same-shaped views that agree", (front(), front(), front(), None), "", ""),
        ("bag on the wrong side from behind", (front(bag_right=True), side(), front(bag_right=True), None), "FRONT_BACK_ASYMMETRY_FLIP_SUSPECT", "FAIL"),
        ("bag on the right side from behind", (front(bag_right=True), side(), front(bag_right=False), None), "", ""),
        ("same-shaped views at different sizes", (front(), front(top=170), front(), None), "TURNAROUND_BASELINE_OR_SCALE_MISMATCH", "FAIL"),
        ("wide side view framed smaller", (front(), side(top=170), front(), None), "VIEWS_FRAMED_DIFFERENTLY", "WARN"),
        ("right view with a taller nose", (front(), side(), front(), mirrored(side(nose_px=120))), "LEFT_RIGHT_DIFFER", "WARN"),
        ("right view facing the wrong way", (front(), side(), front(), side()), "LEFT_RIGHT_DIFFER", "WARN"),
        ("ready cut-outs with real holes", (framed(front()), framed(front()), framed(front()), None), "", ""),
        ("holed cut-outs at different sizes", (framed(front()), framed(front(top=170)), framed(front()), None), "TURNAROUND_BASELINE_OR_SCALE_MISMATCH", "FAIL"),
        ("opaque pictures with an erased patch", (holed_background(front()),) * 3 + (None,), "RAGGED_CUTOUT", "WARN"),
        ("dark pictures with floor reflections", (reflected(front()), reflected(front(top=170)), reflected(front(bag_right=True)), None), "SUBJECT_NOT_SEPARATED", "FAIL"),
    ]
    shape_names = ("FRONT_BACK_ASYMMETRY", "TURNAROUND_BASELINE", "VIEWS_FRAMED", "LEFT_RIGHT", "SUBJECT_NOT", "RAGGED_CUTOUT")
    errors = []
    with tempfile.TemporaryDirectory() as tmp:
        for title, views, want, status in cases:
            paths: list[Path | None] = []
            for i, img in enumerate(views):
                paths.append(Path(tmp) / f"{i}.png" if img else None)
                if img:
                    img.save(paths[-1])
            rep = run_turnaround_optics(paths[0], paths[1], Path(tmp) / "out", paths[2], paths[3])
            got = [line for line in rep.flags + rep.warnings if line.startswith(shape_names)]
            if [g.split(" ")[0] for g in got] != ([want] if want else []) or (want and rep.status != status):
                errors.append(f"{title}: expected {want or 'nothing'}, got {rep.status} {got}")
    if errors:
        print("ERROR: turnaround check failed:", *errors, sep="\n  - ", file=sys.stderr)
        return 1
    print(f"turnaround check OK ({len(cases)} sets of views)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
