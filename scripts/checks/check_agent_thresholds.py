#!/usr/bin/env python3
"""Fail when agent-facing docs cite WARN/FAIL numbers the optics code does not use.

Fix: change the documented threshold to the number in the named script, or change
the code and the docs together so every cited WARN/FAIL bound still matches.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]

WATCHED = {
    "tile_wrap_seam_ratio": {
        "code": "scripts/artcraft_qa_inspect.py",
        "code_names": ("tile_wrap_seam_ratio",),
        "docs": ("skills/artcraft-data-optics/SKILL.md",),
    },
    "sole_z_offset_mm": {
        "code": "scripts/mesh_qa_inspect.py",
        "code_names": ("sole_z_offset_mm",),
        "docs": ("skills/ue-3d-asset-pipeline/SKILL.md",),
    },
    "baked_ao_mud_correlation": {
        "code": "scripts/mesh_qa_inspect.py",
        "code_names": ("baked_ao_mud_correlation",),
        "docs": ("skills/ue-3d-asset-pipeline/SKILL.md",),
    },
    "roughness_std": {
        "code": "scripts/mesh_qa_inspect.py",
        "code_names": ("roughness_std",),
        "docs": ("skills/ue-3d-asset-pipeline/SKILL.md",),
    },
    "silhouette_iou": {
        "code": "scripts/mesh_qa_inspect.py",
        "code_names": ("silhouette_iou",),
        "docs": ("skills/ue-3d-asset-pipeline/SKILL.md",),
    },
    "chroma_delta_ab": {
        "code": "scripts/mesh_qa_inspect.py",
        "code_names": ("chroma_delta_ab",),
        "docs": ("skills/ue-3d-asset-pipeline/SKILL.md",),
    },
    "front_vs_mirrored_back_iou": {
        "code": "scripts/artcraft_qa_inspect.py",
        "code_names": ("fb_iou", "front_vs_mirrored_back_iou"),
        "docs": ("skills/artcraft-data-optics/SKILL.md",),
    },
}

COMPARE_AFTER_RE = re.compile(
    r"(?:<=|>=|<|>)\s*`?(\d+\.\d+)(?!\s*[x×%])"
)
NINE_SLICE_DOC_RE = re.compile(r"(\d+(?:\.\d+)?)\s*[x×]`?\s*UMG stretch", re.I)
NINE_SLICE_CODE_RE = re.compile(r"full_w\s*\*\s*(\d+(?:\.\d+)?)")
def _floats(values: list[str]) -> set[float]:
    return {round(float(v), 4) for v in values}


def _name_compare_re(name: str) -> re.Pattern[str]:
    return re.compile(
        rf"(?:abs\([^)]*{re.escape(name)}[^)]*\)|{re.escape(name)})\s*(?:<=|>=|<|>)\s*(\d+(?:\.\d+)?)"
    )


def _block_body(lines: list[str], cond_idx: int) -> str:
    """Return lines belonging strictly to the indented body of the if/elif starting at cond_idx."""
    base_indent = len(lines[cond_idx]) - len(lines[cond_idx].lstrip())
    j = cond_idx
    while j < len(lines) and not lines[j].rstrip().endswith(":"):
        j += 1
    body: list[str] = []
    for k in range(j + 1, len(lines)):
        raw = lines[k]
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            continue
        indent = len(raw) - len(raw.lstrip())
        if indent <= base_indent:
            break
        body.append(raw)
    return "\n".join(body)


def code_thresholds(path: Path, names: tuple[str, ...]) -> tuple[set[float], set[float]]:
    lines = path.read_text(encoding="utf-8").splitlines()
    all_nums: set[float] = set()
    fail_nums: set[float] = set()
    for i, line in enumerate(lines):
        nums: set[float] = set()
        for name in names:
            nums.update(_floats(_name_compare_re(name).findall(line)))
        if not nums:
            continue
        all_nums.update(nums)
        if "flags.append" in _block_body(lines, i):
            fail_nums.update(nums)
    return all_nums, fail_nums


MUST_HAVE_BOUND_RE = re.compile(r"(?:<=|>=|<|>)\s*`?(\d+(?:\.\d+)?)")
MUST_HAVE_BREAK_RE = re.compile(r"(?<!\be\.g)(?<!\bi\.e)(?<!\bvs)\.\s+[A-Z]")


def doc_windows(text: str, metric: str) -> list[tuple[str, int]]:
    windows: list[tuple[str, int]] = []
    others = [name for name in WATCHED if name != metric]
    offset = 0
    for line in text.splitlines(keepends=True):
        start = 0
        body = line.rstrip("\n")
        while True:
            idx = body.find(metric, start)
            if idx < 0:
                break
            end = len(body)
            for other in others:
                other_idx = body.find(other, idx + len(metric))
                if other_idx >= 0:
                    end = min(end, other_idx)
            windows.append((body[idx:end], offset + idx))
            start = idx + len(metric)
        offset += len(line)
    return windows


def doc_claim_numbers(text: str, metric: str) -> set[float]:
    found: set[float] = set()
    for window, _idx in doc_windows(text, metric):
        found.update(_floats(COMPARE_AFTER_RE.findall(window)))
    return found


def in_must_have(text: str, idx: int) -> bool:
    lookback = text[max(0, idx - 500) : idx]
    must_pos = lookback.rfind("Must have")
    if must_pos < 0:
        return False
    between = lookback[must_pos + len("Must have") :]
    if "\n\n" in between:
        return False
    if re.search(r"\n\s*(?:\d+\.|[-*] |#)", between):
        return False
    return MUST_HAVE_BREAK_RE.search(between) is None


def must_have_bound(window: str) -> float | None:
    match = MUST_HAVE_BOUND_RE.search(window)
    if not match:
        return None
    return round(float(match.group(1)), 4)


def check_watched() -> list[str]:
    errors: list[str] = []
    for metric, spec in WATCHED.items():
        code_rel = spec["code"]
        code_nums, fail_nums = code_thresholds(REPO / code_rel, spec["code_names"])
        if not code_nums:
            errors.append(
                f"{code_rel}: no numeric WARN/FAIL comparison found for `{metric}`. "
                f"Fix: restore the `{metric}` threshold in {code_rel}."
            )
            continue
        for doc_rel in spec["docs"]:
            text = (REPO / doc_rel).read_text(encoding="utf-8")
            if metric not in text:
                continue
            cited = doc_claim_numbers(text, metric)
            unknown = sorted(n for n in cited if n not in code_nums)
            if unknown:
                errors.append(
                    f"{doc_rel}: `{metric}` cites {unknown}, but {code_rel} uses {sorted(code_nums)}. "
                    f"Fix: replace the documented `{metric}` bound with the code threshold."
                )
            missing_fail = sorted(n for n in fail_nums if n not in cited)
            if cited and missing_fail:
                errors.append(
                    f"{doc_rel}: `{metric}` omits FAIL bound(s) {missing_fail} from {code_rel}. "
                    f"Fix: document the FAIL threshold {missing_fail} next to `{metric}`."
                )
            for window, idx in doc_windows(text, metric):
                if not in_must_have(text, idx):
                    continue
                bound = must_have_bound(window)
                if bound is None:
                    continue
                if fail_nums and bound not in fail_nums:
                    errors.append(
                        f"{doc_rel}: Gate 'Must have' treats `{metric}` {bound} as a hard bound, "
                        f"but {code_rel} FAILs at {sorted(fail_nums)}. "
                        f"Fix: require the FAIL bound in the Must-have list and mention WARN separately."
                    )
                if not fail_nums and bound in code_nums:
                    errors.append(
                        f"{doc_rel}: Gate 'Must have' treats WARN-only `{metric}` {bound} as a hard bound. "
                        f"Fix: describe `{metric}` {bound} as WARN, not a Gate FAIL requirement."
                    )
    return errors


def check_nine_slice() -> list[str]:
    code_text = (REPO / "scripts" / "artcraft_qa_inspect.py").read_text(encoding="utf-8")
    code_match = NINE_SLICE_CODE_RE.search(code_text)
    if not code_match:
        return [
            "scripts/artcraft_qa_inspect.py: missing `full_w * <factor>` 9-slice stretch. "
            "Fix: restore the UMG stretch simulation scale."
        ]
    code_factor = float(code_match.group(1))
    errors: list[str] = []
    for rel in ("scripts/artcraft_qa_inspect.py", "skills/artcraft-data-optics/SKILL.md"):
        text = (REPO / rel).read_text(encoding="utf-8")
        for match in NINE_SLICE_DOC_RE.finditer(text):
            cited = float(match.group(1))
            if cited != code_factor:
                errors.append(
                    f"{rel}: 9-slice stretch claim `{cited}x` does not match code factor {code_factor}. "
                    f"Fix: document the `{code_factor}x` UMG stretch preview."
                )
    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    errors = check_watched() + check_nine_slice()
    if errors:
        print(f"ERROR: {len(errors)} documented threshold claim(s) do not match the code.", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1
    print(f"agent threshold check OK ({len(WATCHED)} metrics)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
