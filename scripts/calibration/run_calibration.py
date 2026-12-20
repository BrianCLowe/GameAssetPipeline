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
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SCRIPTS = REPO / "scripts"
CAL = REPO / "output" / "optics_calibration"
RUNS = CAL / "runs"
VENV_PY = Path(os.environ.get("LEARNED_OPTICS_PYTHON", REPO / ".venv-optics" / "Scripts" / "python.exe"))

# metric -> (source, json path, direction, defect tokens that make a FAIL entry "relevant")
METRICS = {
    "garment": {
        "collar_rim_p95_mm": ("mesh", ["garment_fit", "collar_rim_p95_mm"], "high_bad", ["COLLAR_FLOATING"]),
        "shoulders_p90_mm": ("mesh", ["garment_fit", "shoulders_p90_mm"], "high_bad", ["SHOULDER_FLOATING"]),
        "upper_chest_p90_mm": ("mesh", ["garment_fit", "upper_chest_p90_mm"], "high_bad", ["FLOATING"]),
        "upper_back_p90_mm": ("mesh", ["garment_fit", "upper_back_p90_mm"], "high_bad", ["FLOATING"]),
        "poke_vert_fraction": ("mesh", ["garment_fit", "global", "poke_vert_fraction"], "high_bad", ["POKE"]),
        "min_clearance_mm": ("mesh", ["garment_fit", "global", "min_mm"], "low_bad", ["POKE"]),
    },
    "character": {
        "face_3d_symmetry_p95_mm": ("mesh", ["face_3d_symmetry_p95_mm"], "high_bad", ["MIRROR_ASYMMETRY"]),
        "face_depth_mirror_p95_mm": ("mesh", ["face_depth_mirror_p95_mm"], "high_bad", ["MIRROR_ASYMMETRY"]),
        "face_laplacian_roughness_p90": ("mesh", ["face_laplacian_roughness_p90"], "high_bad", ["LUMPINESS"]),
        "face_laplacian_umbrella_p90_mm": ("mesh", ["face_laplacian_umbrella_p90_mm"], "high_bad", ["LUMPINESS"]),
        "body_3d_symmetry_p95_mm": ("mesh", ["body_3d_symmetry_p95_mm"], "high_bad", []),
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


def _find_key(d, key):
    """Fallback: first value for `key` anywhere in a nested dict (learned report layout tolerant)."""
    if isinstance(d, dict):
        if key in d and not isinstance(d[key], (dict, list)):
            return d[key]
        for v in d.values():
            r = _find_key(v, key)
            if r is not None:
                return r
    elif isinstance(d, list):
        for v in d:
            r = _find_key(v, key)
            if r is not None:
                return r
    return None


def run_mesh(entry: dict, out: Path, force: bool) -> dict | None:
    rep = out / "mesh_qa_report.json"
    if rep.is_file() and not force:
        return json.loads(rep.read_text(encoding="utf-8"))
    cmd = [sys.executable, str(SCRIPTS / "mesh_qa_inspect.py"), "--input", str(REPO / entry["asset"]), "--out-dir", str(out), "--samples", "8"]
    if entry["category"] == "garment":
        cmd += ["--mode", "garment", "--ref-body", str(REPO / entry["ref_body"]), "--garment-style", entry.get("garment_style", "fitted")]
    else:
        cmd += ["--mode", "biped", "--roi", "on"]
    if entry.get("front_axis"):
        cmd += ["--front-axis", entry["front_axis"]]
    t0 = time.time()
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    (out / "mesh_qa_stdout.log").write_text(proc.stdout[-200000:] + "\n--- STDERR ---\n" + proc.stderr[-50000:], encoding="utf-8")
    if not rep.is_file():
        print(f"  !! mesh lens produced no report (exit {proc.returncode}); see {out / 'mesh_qa_stdout.log'}")
        return None
    print(f"  mesh lens {time.time() - t0:.0f}s")
    return json.loads(rep.read_text(encoding="utf-8"))


def run_learned(entry: dict, out: Path, ref_face: Path | None, force: bool, server: str = "") -> dict | None:
    rep = out / "learned" / "learned_optics_report.json"
    if rep.is_file() and not force:
        return json.loads(rep.read_text(encoding="utf-8"))
    if not VENV_PY.is_file():
        return None
    roi = out / "roi"
    if not roi.is_dir():
        return None
    cmd = [str(VENV_PY), str(SCRIPTS / "learned_optics.py"), "character", "--roi-dir", str(roi), "--out-dir", str(out / "learned")]
    if server:
        cmd += ["--server", server]
    if ref_face is not None and ref_face.is_file():
        cmd += ["--ref-face", str(ref_face)]
    style = entry.get("style")
    if style:
        cmd += ["--style", style]
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    (out / "learned_stdout.log").write_text(proc.stdout[-100000:] + "\n--- STDERR ---\n" + proc.stderr[-50000:], encoding="utf-8")
    return json.loads(rep.read_text(encoding="utf-8")) if rep.is_file() else None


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
    CAL.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(args.manifest, CAL / "manifest.json")
    entries = [e for e in man["entries"] if (args.category is None or e["category"] == args.category) and (not args.only or e["id"] in args.only)]
    # character controls first so ref_face_from renders exist
    entries.sort(key=lambda e: (e["category"], "ref_face_from" in e))
    by_id = {e["id"]: e for e in man["entries"]}
    rows = []
    for e in entries:
        out = RUNS / e["id"]
        out.mkdir(parents=True, exist_ok=True)
        if not (REPO / e["asset"]).is_file():
            print(f"[SKIP] {e['id']}: asset missing {e['asset']}")
            continue
        print(f"[RUN] {e['id']}")
        mesh = run_mesh(e, out, args.force)
        learned = None
        if e["category"] == "character" and not args.no_learned:
            ref = None
            if e.get("ref_face"):
                ref = REPO / e["ref_face"]
            elif e.get("ref_face_from"):
                ref = RUNS / e["ref_face_from"] / "roi" / "face_front_pbr.png"
            learned = run_learned(e, out, ref, args.force, server=args.server)
        metrics = {}
        for m, (src, path, _, _) in METRICS[e["category"]].items():
            d = mesh if src == "mesh" else learned
            val = _dig(d, path) if d else None
            if val is None and d is not None and src == "learned":
                val = _find_key(d, path[-1])
            metrics[m] = val
        mesh_status = mesh.get("status") if mesh else None
        learned_status = learned.get("status") if learned else None
        statuses = [s for s in (mesh_status, learned_status) if s]
        auto = "FAIL" if "FAIL" in statuses else ("WARN" if "WARN" in statuses else ("PASS" if statuses else None))
        lens_flags = []
        if mesh:
            lens_flags += [f.split(" ")[0] for f in mesh.get("flags", [])]
        if learned:
            lens_flags += [f.split(" ")[0] for f in learned.get("flags", [])]
        if auto is None:
            correct = None
        elif e["expected_verdict"] == "FAIL":
            correct = (auto == "FAIL")
        elif e["expected_verdict"] == "WARN":
            correct = (auto in ("WARN", "FAIL"))
        else:
            correct = (auto != "FAIL")
        rows.append({
            "id": e["id"], "category": e["category"], "expected": e["expected_verdict"], "label_source": e["label_source"],
            "auto": auto, "mesh_status": mesh_status, "learned_status": learned_status, "correct": correct,
            "flags": lens_flags, "metrics": metrics, "known_defects": e.get("known_defects", []),
        })
        print(f"  -> expected {e['expected_verdict']:4s} | auto {auto} (mesh {mesh_status}, learned {learned_status}) | {'OK' if correct else 'MISMATCH'} | {lens_flags[:6]}")

    # Distributions + threshold suggestions
    analysis = {}
    for cat, mdefs in METRICS.items():
        cat_rows = [r for r in rows if r["category"] == cat]
        if not cat_rows:
            continue
        analysis[cat] = {}
        for m, (_, _, direction, tokens) in mdefs.items():
            goods = [r["metrics"][m] for r in cat_rows if r["expected"] != "FAIL" and isinstance(r["metrics"].get(m), (int, float))]
            bads_all = [(r["metrics"][m], r) for r in cat_rows if r["expected"] == "FAIL" and isinstance(r["metrics"].get(m), (int, float))]
            rel = [v for v, r in bads_all if not tokens or any(t in d for t in tokens for d in r["known_defects"])]
            analysis[cat][m] = {
                "good": sorted(round(float(v), 4) for v in goods),
                "bad_relevant": sorted(round(float(v), 4) for v in rel),
                "bad_all": sorted(round(float(v), 4) for v, _ in bads_all),
                **suggest([float(v) for v in goods], [float(v) for v in rel], direction),
            }
    n_eval = sum(1 for r in rows if r["correct"] is not None)
    n_ok = sum(1 for r in rows if r["correct"])
    report = {"generated": time.strftime("%Y-%m-%dT%H:%M:%S"), "accuracy": f"{n_ok}/{n_eval}", "rows": rows, "analysis": analysis}
    (CAL / "calibration_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\n=== METRIC DISTRIBUTIONS (good vs relevant bad) ===")
    for cat, ms in analysis.items():
        for m, a in ms.items():
            print(f"[{cat}] {m}: good={a['good']} bad={a['bad_relevant']} sep={a.get('separable')} warn={a.get('suggest_warn')} fail={a.get('suggest_fail')}")
    print(f"\n=== AUTOMATED VERDICT ACCURACY: {n_ok}/{n_eval} ===")
    for r in rows:
        if r["correct"] is False:
            print(f"  MISMATCH {r['id']}: expected {r['expected']} got {r['auto']} flags={r['flags']}")
    print(f"=== SAVED {CAL / 'calibration_report.json'} ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
