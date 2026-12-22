#!/usr/bin/env python3
"""Fail when living specs cite stale corpus counts, selftest size, or calibration status.

Fix: update the named comment, docstring, or plan line to the live count/status
printed by this checker.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def manifest_count() -> int:
    data = json.loads((REPO / "scripts" / "calibration" / "manifest.json").read_text(encoding="utf-8"))
    return len(data["entries"])


def selftest_count() -> int:
    proc = subprocess.run(
        [sys.executable, str(REPO / "scripts" / "blind_critic.py"), "--selftest"],
        cwd=REPO,
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise SystemExit(
            "ERROR: blind_critic.py --selftest failed while counting checks. "
            "Fix: make `python scripts/blind_critic.py --selftest` pass first.\n"
            + proc.stdout
            + proc.stderr
        )
    return len(re.findall(r"\[(?:PASS|FAIL)\]", proc.stdout))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    errors: list[str] = []

    n_entries = manifest_count()
    comment = json.loads((REPO / "scripts" / "optics_thresholds.json").read_text(encoding="utf-8")).get("_comment", "")
    cited = re.search(r"(\d+)-entry corpus", comment)
    if not cited or int(cited.group(1)) != n_entries:
        shown = cited.group(0) if cited else "no N-entry corpus claim"
        errors.append(
            f"scripts/optics_thresholds.json: `_comment` says `{shown}`, but "
            f"scripts/calibration/manifest.json has {n_entries} entries. "
            f"Fix: write `{n_entries}-entry corpus` in `_comment`."
        )

    n_checks = selftest_count()
    plan = (REPO / "docs" / "agent-data-optics-plan.md").read_text(encoding="utf-8")
    cited_checks = re.search(r"(\d+)-check `--selftest`", plan)
    if not cited_checks or int(cited_checks.group(1)) != n_checks:
        shown = cited_checks.group(0) if cited_checks else "no N-check `--selftest` claim"
        errors.append(
            f"docs/agent-data-optics-plan.md: plan says `{shown}`, but "
            f"`blind_critic.py --selftest` currently runs {n_checks} checks. "
            f"Fix: write `{n_checks}-check `--selftest`` in the Milestone 4 bullet."
        )

    status = json.loads((REPO / "scripts" / "optics_thresholds.json").read_text(encoding="utf-8"))[
        "learned_optics"
    ].get("_status", "")
    learned_doc = (REPO / "scripts" / "learned_optics.py").read_text(encoding="utf-8").split('"""', 2)[1]
    if "CALIBRATED" in status.upper() and "PROVISIONAL" in learned_doc.upper():
        errors.append(
            "scripts/learned_optics.py: module docstring still says PROVISIONAL, but "
            "scripts/optics_thresholds.json learned_optics._status is CALIBRATED. "
            "Fix: replace PROVISIONAL with CALIBRATED in the learned_optics.py docstring."
        )

    skill = (REPO / "skills" / "ue-3d-asset-pipeline" / "SKILL.md").read_text(encoding="utf-8")
    slice_doc = (REPO / "scripts" / "slice_turnaround_upscale.py").read_text(encoding="utf-8").split('"""', 2)[1]
    if "1440" in skill and "1440" not in slice_doc:
        errors.append(
            "scripts/slice_turnaround_upscale.py: module docstring omits 1440x2160 Stage 1, "
            "but skills/ue-3d-asset-pipeline/SKILL.md allows 1440×2160 or 1024×1536. "
            "Fix: document both Stage 1 sizes in the slice_turnaround_upscale.py docstring."
        )

    if errors:
        print(f"ERROR: {len(errors)} living-spec claim(s) are stale.", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1
    print(f"living-spec check OK ({n_entries} corpus entries, {n_checks} selftest checks)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
