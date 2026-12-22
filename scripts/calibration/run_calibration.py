"""
GameAssetPipeline — Agent Data Optics calibration runner (Milestone 1 corpus -> Milestones 2/3 thresholds).

Runs every manifest entry through its lens(es), collects the deciding metrics, scores the automated
verdict against the ground-truth label, and prints good-vs-bad score distributions with suggested
WARN/FAIL thresholds (only where the classes separate cleanly).

  python scripts/calibration/run_calibration.py                       # all entries
  python scripts/calibration/run_calibration.py --category garment    # one category
  python scripts/calibration/run_calibration.py --only char_lyra_female_base --force
  python scripts/calibration/run_calibration.py --no-learned          # Tier-1 only

Outputs: output/optics_calibration/runs/<id>/..., output/optics_calibration/calibration_report.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SCRIPTS = REPO / "scripts"
CAL = REPO / "output" / "optics_calibration"
RUNS = CAL / "runs"

VALID_EXPECTED_VERDICTS = ("PASS", "WARN", "FAIL")

TIER2_DEFECT_TOKENS = frozenset({
    "FACE_DETECTION_COLLAPSE",
    "FACE_LANDMARK_ASYMMETRY",
    "FACE_IDENTITY_DRIFT",
    "FACE_DINO_STRUCTURE_MISMATCH",
    "FACE_NORMAL_RELIEF_CAMOUFLAGE",
    "FACE_MULTIVIEW_NORMAL_COLLAPSE",
    "HAND_ANATOMY_COLLAPSE",
    "BODY_POSE_ANATOMY_COLLAPSE",
})


def _resolve_venv_py() -> Path | None:
    override = os.environ.get("LEARNED_OPTICS_PYTHON")
    if override:
        p = Path(override)
        if p.is_file():
            return p
        resolved = shutil.which(override)
        return Path(resolved) if resolved else None
    for cand in (REPO / ".venv-optics" / "Scripts" / "python.exe", REPO / ".venv-optics" / "bin" / "python"):
        if cand.is_file():
            return cand
    return None


def _normalize_defect_token(defect: str) -> str:
    """Strip parenthetical qualifiers like '(post-sim, Gate 2 only)' and return leading token."""
    cleaned = re.sub(r"\([^)]*\)", "", defect).strip()
    return cleaned.split()[0] if cleaned else ""


def _expected_defect_tokens(entry: dict) -> list[str]:
    out: list[str] = []
    for raw in entry.get("known_defects", []):
        if not isinstance(raw, str):
            continue
        tok = _normalize_defect_token(raw)
        if tok:
            out.append(tok)
    return out


def _is_tier2_only_character(entry: dict) -> bool:
    if entry.get("category") != "character":
        return False
    tokens = _expected_defect_tokens(entry)
    return bool(tokens) and all(t in TIER2_DEFECT_TOKENS for t in tokens)


VENV_PY = _resolve_venv_py()

# metric -> (source, json path, direction, defect tokens that make a FAIL entry "relevant")
METRICS = {
    "garment": {
        "collar_rim_p95_mm": ("mesh", ["garment_fit", "collar_rim_p95_mm"], "high_bad", ["COLLAR_FLOATING"]),
        "shoulders_p90_mm": ("mesh", ["garment_fit", "shoulders_p90_mm"], "high_bad", ["SHOULDER_FLOATING"]),
        "upper_chest_p90_mm": ("mesh", ["garment_fit", "upper_chest_p90_mm"], "high_bad", ["UPPER_CHEST_FLOATING"]),
        "upper_back_p90_mm": ("mesh", ["garment_fit", "upper_back_p90_mm"], "high_bad", ["UPPER_BACK_FLOATING"]),
        "poke_vert_fraction": ("mesh", ["garment_fit", "global", "poke_vert_fraction"], "high_bad", ["POKE"]),
        "min_clearance_mm": ("mesh", ["garment_fit", "global", "min_mm"], "low_bad", ["POKE"]),
    },
    "character": {
        "face_3d_symmetry_p95_mm": ("mesh", ["face_3d_symmetry_p95_mm"], "high_bad", ["MIRROR_ASYMMETRY"]),
        "face_depth_mirror_p95_mm": ("mesh", ["face_depth_mirror_p95_mm"], "high_bad", ["MIRROR_ASYMMETRY"]),
        "face_laplacian_roughness_p90": ("mesh", ["face_laplacian_roughness_p90"], "high_bad", ["LUMPINESS"]),
        "face_laplacian_umbrella_p90_mm": ("mesh", ["face_laplacian_umbrella_p90_mm"], "high_bad", ["LUMPINESS"]),
        "body_3d_symmetry_p95_mm": ("mesh", ["body_3d_symmetry_p95_mm"], "high_bad", ["BODY_ASYMMETRY", "BODY_3D_MIRROR_ASYMMETRY"]),
        "face_det_score_front_pbr": ("learned", ["detection", "front", "pbr", "det_score"], "low_bad", ["DETECTION_COLLAPSE"]),
        "identity_cosine": ("learned", ["identity", "arcface_cosine"], "low_bad", ["IDENTITY_DRIFT"]),
        "dino_patch_cosine_mean": ("learned", ["structure", "dino_patch_cos_mean"], "low_bad", ["DINO_STRUCTURE", "IDENTITY_DRIFT"]),
        "lpips": ("learned", ["structure", "lpips_alex"], "high_bad", ["DINO_STRUCTURE", "IDENTITY_DRIFT"]),
        "normal_relief_mean_deg": ("learned", ["normal_relief", "mean_deg"], "high_bad", ["NORMAL_RELIEF"]),
        "normal_relief_p90_deg": ("learned", ["normal_relief", "p90_deg"], "high_bad", ["NORMAL_RELIEF"]),
        "normal_relief_ratio": ("learned", ["normal_relief", "relief_ratio_3d_vs_prior"], "low_bad", ["NORMAL_RELIEF"]),
        "landmark_contour_asym_ipd": ("learned", ["landmarks", "3d_front", "contour_asym_ipd"], "high_bad", ["LANDMARK_ASYMMETRY"]),
    },
}


def _dig(d, path):
    cur = d
    for k in path:
        if isinstance(cur, dict) and k in cur:
            cur = cur[k]
        else:
            return None
    return cur


def _is_finite_number(val) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val)


def run_mesh(entry: dict, out: Path, force: bool) -> dict | None:
    rep = out / "mesh_qa_report.json"
    if rep.is_file():
        stale_roi = entry["category"] == "character" and not (out / "roi" / "face_front_pbr.png").is_file()
        if not force and not stale_roi:
            try:
                return json.loads(rep.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                print(f"  !! mesh report unreadable ({exc}); re-running", file=sys.stderr)
        elif not force and stale_roi:
            print("  !! cached mesh report missing roi/face_front_pbr.png; re-running", file=sys.stderr)
        rep.unlink(missing_ok=True)
    cmd = [sys.executable, str(SCRIPTS / "mesh_qa_inspect.py"), "--input", str(REPO / entry["asset"]), "--out-dir", str(out), "--samples", "8"]
    if entry["category"] == "garment":
        cmd += ["--mode", "garment", "--ref-body", str(REPO / entry["ref_body"]), "--garment-style", entry.get("garment_style", "fitted")]
    else:
        cmd += ["--mode", "biped", "--roi", "on"]
    if entry.get("front_axis"):
        cmd += [f"--front-axis={entry['front_axis']}"]
    t0 = time.time()
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    (out / "mesh_qa_stdout.log").write_text(proc.stdout[-200000:] + "\n--- STDERR ---\n" + proc.stderr[-50000:], encoding="utf-8")
    if proc.returncode != 0:
        tail = (proc.stderr or "").strip()[-500:]
        print(f"  !! mesh lens failed (exit {proc.returncode}); see {out / 'mesh_qa_stdout.log'}", file=sys.stderr)
        if tail:
            print(f"     stderr: {tail}", file=sys.stderr)
        return None
    if not rep.is_file():
        print(f"  !! mesh lens produced no report (exit {proc.returncode}); see {out / 'mesh_qa_stdout.log'}", file=sys.stderr)
        return None
    try:
        data = json.loads(rep.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        print(f"  !! mesh report invalid JSON ({exc}): {rep}", file=sys.stderr)
        return None
    print(f"  mesh lens {time.time() - t0:.0f}s")
    return data


def run_learned(entry: dict, out: Path, ref_face: Path | None, force: bool, server: str = "") -> dict | None:
    rep = out / "learned" / "learned_optics_report.json"
    if rep.is_file():
        if not force:
            try:
                return json.loads(rep.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                print(f"  !! learned report unreadable ({exc}); re-running", file=sys.stderr)
        rep.unlink(missing_ok=True)
    venv_py = _resolve_venv_py()
    if venv_py is None or not venv_py.is_file():
        print("  !! learned lens interpreter not found (.venv-optics or LEARNED_OPTICS_PYTHON)", file=sys.stderr)
        return None
    roi = out / "roi"
    if not roi.is_dir():
        print(f"  !! learned lens ROI directory missing: {roi}", file=sys.stderr)
        return None
    cmd = [str(venv_py), str(SCRIPTS / "learned_optics.py"), "character", "--roi-dir", str(roi), "--out-dir", str(out / "learned")]
    if server:
        cmd += ["--server", server]
    if ref_face is not None and ref_face.is_file():
        cmd += ["--ref-face", str(ref_face)]
    style = entry.get("style")
    if style:
        cmd += ["--style", style]
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    (out / "learned_stdout.log").write_text(proc.stdout[-100000:] + "\n--- STDERR ---\n" + proc.stderr[-50000:], encoding="utf-8")
    if proc.returncode != 0:
        tail = (proc.stderr or "").strip()[-500:]
        print(f"  !! learned lens failed (exit {proc.returncode}); see {out / 'learned_stdout.log'}", file=sys.stderr)
        if tail:
            print(f"     stderr: {tail}", file=sys.stderr)
        return None
    if not rep.is_file():
        print(f"  !! learned lens produced no report (exit {proc.returncode}); see {out / 'learned_stdout.log'}", file=sys.stderr)
        return None
    try:
        return json.loads(rep.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        print(f"  !! learned report invalid JSON ({exc}): {rep}", file=sys.stderr)
        return None


def suggest(goods: list[float], bads: list[float], direction: str) -> dict:
    if not goods or not bads:
        return {"separable": None, "note": "need >=1 good and >=1 relevant bad"}
    if direction == "high_bad":
        g, b = max(goods), min(bads)
        sep = b > g
        warn = g + 0.25 * (b - g)
        fail = g + 0.60 * (b - g)
    else:
        g, b = min(goods), max(bads)
        sep = b < g
        warn = g - 0.25 * (g - b)
        fail = g - 0.60 * (g - b)
    out = {"separable": sep, "worst_good": round(g, 4), "best_bad": round(b, 4), "margin": round(abs(b - g), 4)}
    if sep:
        out.update({"suggest_warn": round(warn, 4), "suggest_fail": round(fail, 4)})
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=str(SCRIPTS / "calibration" / "manifest.json"))
    ap.add_argument("--category", choices=["garment", "character"], default=None)
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--force", action="store_true", help="Re-run lenses even if reports exist")
    ap.add_argument("--no-learned", action="store_true")
    ap.add_argument("--server", default="", help="Optional warm learned_optics server URL (e.g. http://127.0.0.1:8791)")
    args = ap.parse_args()

    man = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    invalid_verdicts = [
        f"{e.get('id', '<unknown>')}={e.get('expected_verdict')!r}"
        for e in man.get("entries", [])
        if e.get("expected_verdict") not in VALID_EXPECTED_VERDICTS
    ]
    if invalid_verdicts:
        print(
            f"ERROR: Invalid expected_verdict in manifest (valid: {', '.join(VALID_EXPECTED_VERDICTS)}): {', '.join(invalid_verdicts)}",
            file=sys.stderr,
        )
        return 2
    by_id = {e["id"]: e for e in man["entries"]}
    if args.only:
        unknown_ids = [oid for oid in args.only if oid not in by_id]
        if unknown_ids:
            print(
                f"ERROR: Unknown --only ID(s): {', '.join(unknown_ids)}. Valid IDs: {', '.join(sorted(by_id))}",
                file=sys.stderr,
            )
            return 2
    CAL.mkdir(parents=True, exist_ok=True)
    manifest_src = Path(args.manifest).resolve()
    manifest_dst = (CAL / "manifest.json").resolve()
    if manifest_src != manifest_dst:
        shutil.copyfile(manifest_src, manifest_dst)
    entries = [e for e in man["entries"] if (args.category is None or e["category"] == args.category) and (not args.only or e["id"] in args.only)]
    # character controls first so ref_face_from renders exist
    entries.sort(key=lambda e: (e["category"], "ref_face_from" in e))
    rows = []
    skipped = []
    for e in entries:
        if not (REPO / e["asset"]).is_file():
            reason = f"asset missing: {e['asset']}"
            print(f"[SKIP] {e['id']}: {reason}", file=sys.stderr)
            skipped.append({"id": e["id"], "category": e["category"], "reason": reason})
            continue
        if e["category"] == "garment":
            ref_body_rel = e.get("ref_body", "")
            if not ref_body_rel or not (REPO / ref_body_rel).is_file():
                reason = f"ref_body missing: {ref_body_rel or '<unset>'}"
                print(f"[SKIP] {e['id']}: {reason}", file=sys.stderr)
                skipped.append({"id": e["id"], "category": e["category"], "reason": reason})
                continue
        if args.no_learned and _is_tier2_only_character(e):
            reason = "Tier-2-only known_defects skipped under --no-learned"
            print(f"[SKIP-TIER2] {e['id']}: {reason}")
            rows.append({
                "id": e["id"], "category": e["category"], "style": e.get("style", "realistic"),
                "expected": e["expected_verdict"], "label_source": e["label_source"],
                "auto": "SKIPPED_TIER2", "mesh_status": None, "learned_status": None, "correct": None,
                "flags": [], "warnings": [], "errors": [], "matched_defects": [],
                "metrics": {}, "known_defects": e.get("known_defects", []),
                "skipped_reason": reason,
            })
            continue
        out = RUNS / e["id"]
        out.mkdir(parents=True, exist_ok=True)
        print(f"[RUN] {e['id']}")
        mesh = run_mesh(e, out, args.force)
        learned = None
        entry_errors: list[str] = []
        needs_learned = e["category"] == "character" and not args.no_learned
        if mesh is None:
            entry_errors.append("mesh lens failed")
        if needs_learned:
            ref: Path | None = None
            ref_ok = True
            if e.get("ref_face"):
                ref = REPO / e["ref_face"]
                if not ref.is_file():
                    msg = f"ref_face missing: {e['ref_face']}"
                    print(f"  !! {e['id']}: {msg}", file=sys.stderr)
                    entry_errors.append(msg)
                    ref_ok = False
            elif e.get("ref_face_from"):
                parent_id = e["ref_face_from"]
                ref = RUNS / parent_id / "roi" / "face_front_pbr.png"
                if not ref.is_file():
                    parent_entry = by_id.get(parent_id)
                    if parent_entry and (REPO / parent_entry["asset"]).is_file():
                        print(f"  [AUTO] materializing ref_face_from parent ROI: {parent_id}")
                        parent_out = RUNS / parent_id
                        parent_out.mkdir(parents=True, exist_ok=True)
                        run_mesh(parent_entry, parent_out, force=True)
                    if not ref.is_file():
                        msg = f"ref_face_from parent ROI missing: {parent_id} ({ref})"
                        print(f"  !! {e['id']}: {msg}", file=sys.stderr)
                        entry_errors.append(msg)
                        ref_ok = False
            if ref_ok and mesh is not None:
                learned = run_learned(e, out, ref, args.force, server=args.server)
                if learned is None:
                    entry_errors.append("learned lens failed")
        metrics = {}
        for m, (src, path, _, _) in METRICS[e["category"]].items():
            d = mesh if src == "mesh" else learned
            metrics[m] = _dig(d, path) if d else None
        mesh_status = mesh.get("status") if mesh else None
        learned_status = learned.get("status") if learned else None
        statuses = [s for s in (mesh_status, learned_status) if s]
        lens_flags = []
        lens_warnings = []
        if mesh:
            lens_flags += [f.split(" ")[0] for f in mesh.get("flags", [])]
            lens_warnings += [w.split(" ")[0] for w in mesh.get("warnings", [])]
        if learned:
            lens_flags += [f.split(" ")[0] for f in learned.get("flags", [])]
            lens_warnings += [w.split(" ")[0] for w in learned.get("warnings", [])]
        expected = e.get("expected_verdict")
        expected_tokens = _expected_defect_tokens(e)
        matched_defects: list[str] = []
        if entry_errors:
            auto = "ERROR"
            correct = False
        elif expected not in VALID_EXPECTED_VERDICTS:
            entry_errors.append(f"invalid expected_verdict: {expected!r}")
            auto = "ERROR"
            correct = False
        else:
            auto = "FAIL" if "FAIL" in statuses else ("WARN" if "WARN" in statuses else ("PASS" if statuses else None))
            if auto is None:
                entry_errors.append("no lens verdict status returned")
                auto = "ERROR"
                correct = False
            elif expected == "FAIL":
                if expected_tokens:
                    flag_set = set(lens_flags)
                    matched_defects = [t for t in expected_tokens if t in flag_set]
                    correct = (auto == "FAIL") and bool(matched_defects)
                else:
                    correct = (auto == "FAIL")
            elif expected == "WARN":
                if expected_tokens:
                    flag_or_warn_set = set(lens_flags) | set(lens_warnings)
                    matched_defects = [t for t in expected_tokens if t in flag_or_warn_set]
                    correct = (auto == "WARN") and bool(matched_defects)
                else:
                    correct = (auto == "WARN")
            else:  # expected == "PASS"
                correct = (auto != "FAIL")
        row = {
            "id": e["id"], "category": e["category"], "expected": expected, "label_source": e["label_source"],
            "auto": auto, "mesh_status": mesh_status, "learned_status": learned_status, "correct": correct,
            "flags": lens_flags, "warnings": lens_warnings, "errors": entry_errors,
            "matched_defects": matched_defects,
            "metrics": metrics, "known_defects": e.get("known_defects", []),
        }
        if e["category"] == "character":
            row["style"] = e.get("style", "realistic")
        rows.append(row)
        status_tag = "ERROR" if entry_errors else ("OK" if correct else "MISMATCH")
        print(f"  -> expected {expected:4s} | auto {auto} (mesh {mesh_status}, learned {learned_status}) | {status_tag} | {lens_flags[:6]}")

    # Distributions + threshold suggestions (characters split by style so realistic & stylized never mix)
    analysis = {}
    analysis_groups: list[tuple[str, dict, list[dict]]] = []
    garment_rows = [r for r in rows if r["category"] == "garment" and not r.get("errors") and r.get("auto") != "SKIPPED_TIER2"]
    if garment_rows:
        analysis_groups.append(("garment", METRICS["garment"], garment_rows))
    char_rows = [r for r in rows if r["category"] == "character" and not r.get("errors") and r.get("auto") != "SKIPPED_TIER2"]
    char_styles = sorted({r.get("style", "realistic") for r in char_rows}, key=lambda s: (s != "realistic", s != "stylized", s))
    for st in char_styles:
        st_rows = [r for r in char_rows if r.get("style", "realistic") == st]
        if st_rows:
            analysis_groups.append((f"character_{st}", METRICS["character"], st_rows))
    for bucket, mdefs, bucket_rows in analysis_groups:
        analysis[bucket] = {}
        for m, (_, _, direction, tokens) in mdefs.items():
            goods = [
                r["metrics"][m]
                for r in bucket_rows
                if r["expected"] == "PASS"
                and _is_finite_number(r["metrics"].get(m))
            ]
            bads_all = [
                (r["metrics"][m], r)
                for r in bucket_rows
                if r["expected"] in ("FAIL", "WARN")
                and _is_finite_number(r["metrics"].get(m))
            ]
            rel = [
                v
                for v, r in bads_all
                if tokens and any(t in _normalize_defect_token(d) for t in tokens for d in r.get("known_defects", []) if isinstance(d, str))
            ]
            analysis[bucket][m] = {
                "good": sorted(round(float(v), 4) for v in goods),
                "bad_relevant": sorted(round(float(v), 4) for v in rel),
                "bad_all": sorted(round(float(v), 4) for v, _ in bads_all),
                **suggest([float(v) for v in goods], [float(v) for v in rel], direction),
            }
    n_eval = sum(1 for r in rows if r["correct"] is not None)
    n_ok = sum(1 for r in rows if r["correct"])
    n_errors = sum(1 for r in rows if r.get("errors"))
    n_skipped_tier2 = sum(1 for r in rows if r.get("auto") == "SKIPPED_TIER2")
    report = {
        "generated": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "accuracy": f"{n_ok}/{n_eval}",
        "skipped_count": len(skipped),
        "skipped_tier2_count": n_skipped_tier2,
        "error_count": n_errors,
        "skipped": skipped,
        "rows": rows,
        "analysis": analysis,
    }
    (CAL / "calibration_report.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print("\n=== METRIC DISTRIBUTIONS (good vs relevant bad) ===")
    for cat, ms in analysis.items():
        for m, a in ms.items():
            print(f"[{cat}] {m}: good={a['good']} bad={a['bad_relevant']} sep={a.get('separable')} warn={a.get('suggest_warn')} fail={a.get('suggest_fail')}")
    print(f"\n=== AUTOMATED VERDICT ACCURACY: {n_ok}/{n_eval} (skipped={len(skipped)}, skipped_tier2={n_skipped_tier2}, errors={n_errors}) ===")
    for s in skipped:
        print(f"  SKIPPED {s['id']}: {s['reason']}")
    for r in rows:
        if r["correct"] is False:
            extra = f" errors={r['errors']}" if r.get("errors") else ""
            if r["expected"] in ("FAIL", "WARN") and r["auto"] == r["expected"] and r.get("known_defects") and not r.get("matched_defects"):
                extra += f" defect_mismatch(expected_any={r['known_defects']})"
            print(f"  MISMATCH {r['id']}: expected {r['expected']} got {r['auto']} flags={r['flags']} warnings={r['warnings']}{extra}")
    print(f"=== SAVED {CAL / 'calibration_report.json'} ===")
    if n_eval == 0 or n_ok < n_eval or skipped or n_errors > 0:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
