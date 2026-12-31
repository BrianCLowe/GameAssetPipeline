#!/usr/bin/env python3
"""One command from picture to checked model in Unreal: generate, prep, Gate 1, import, Gate 2.

  # Shows the cost and stops. Nothing is charged without --pay:
  python scripts/make_prop.py --name barrel --images front.png left.png back.png --height-m 0.9
  python scripts/make_prop.py --name barrel --images front.png left.png back.png --height-m 0.9 --pay --uproject "C:/Path/Game.uproject"

  # Start from a model you already have (free):
  python scripts/make_prop.py --name barrel --glb raw.glb --height-m 0.9 --uproject "C:/Path/Game.uproject"

It stops at the first step that fails. Run the same command again to carry on: a model that was already paid for is
reused or collected, never bought twice. Without --uproject it stops after Gate 1.
Everything lands in output/props/<name>/. Exit codes: 0 done, 1 a check failed, 2 could not run, 3 waiting for --pay.
"""

from __future__ import annotations

import argparse
import math
import re
import subprocess
import sys
from pathlib import Path

from ue_import_prop import asset_root, mesh_asset_path, name_problem

SCRIPTS = Path(__file__).resolve().parent


def run_step(title: str, script: str, *args: object) -> int:
    print(f"\n##### {title}", flush=True)
    code = subprocess.run([sys.executable, str(SCRIPTS / script), *map(str, args)]).returncode
    if code:
        print(f"\nSTOPPED at: {title} (exit {code}). Fix what it printed above, then run the same command again.", file=sys.stderr)
    return code


def generated_model(args: argparse.Namespace, out: Path) -> tuple[int, Path]:
    """The raw model from FAL: the saved one, the paid job collected, or a new one when --pay is given."""
    model = args.model or ("tripo_mv" if args.images else "tripo")
    fal_root = out / "fal"
    folder = fal_root / args.name / model
    glb = folder / f"{args.name}_{model}.glb"
    if glb.is_file():
        print(f"Using the model already generated: {glb}")
        return 0, glb
    common = ("--slug", args.name, "--models", model, "--out-root", fal_root)
    if (folder / "request.json").is_file():
        return run_step("Collect the model already paid for", "run_fal_3d.py", *common, "--resume"), glb
    pictures = ("--images", *args.images) if args.images else ("--image", args.image)
    if args.pay:
        return run_step("Generate the model (paid)", "run_fal_3d.py", *common, *pictures), glb
    code = run_step("Check the cost", "run_fal_3d.py", *common, *pictures, "--dry-run")
    if code == 0:
        print("\nNothing was charged. Add --pay to the same command to generate the model at the cost shown above.")
    return code or 3, glb


def main() -> int:
    parser = argparse.ArgumentParser(description="Picture to checked Unreal model in one command")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--images", nargs="+", help="2 to 4 pictures in order: front left [back [right]] (Tripo multiview)")
    source.add_argument("--image", help="One picture; only for props that look the same from all sides")
    source.add_argument("--glb", help="Start from an existing full-quality model instead of generating one")
    parser.add_argument("--name", required=True, help="Prop name in letters, digits and underscores, e.g. barrel")
    parser.add_argument("--pay", action="store_true", help="Allow the paid generation; without it only the cost is shown")
    parser.add_argument("--model", default="", help="Another model key from run_fal_3d.py (default: tripo_mv with --images, tripo with --image)")
    parser.add_argument("--target-tris", type=int, default=65000, help="Triangle budget (default: 65000)")
    parser.add_argument("--height-m", type=float, required=True, help="Real height in metres")
    parser.add_argument("--yaw-deg", type=float, default=0.0, help="Turn the model so that it faces the way your project expects")
    parser.add_argument("--keep-crumbs", action="store_true", help="Keep small pieces that float clear of the model")
    parser.add_argument("--uproject", default="", help="Unreal project to import into; omit to stop after Gate 1")
    parser.add_argument("--dest", default="/Game/Props", help="Content folder (default: /Game/Props)")
    parser.add_argument("--replace", action="store_true", help="Replace the asset if it is already in the project")
    parser.add_argument("--out-root", default=str(Path.cwd() / "output" / "props"), help="Output root directory")
    args = parser.parse_args()

    out = Path(args.out_root).resolve() / args.name
    prepped = out / f"{args.name}.glb"
    mesh_name = f"SM_{args.name}"
    problem = "" if re.fullmatch(r"[A-Za-z0-9_]+", args.name) else "--name may only hold letters, digits and underscores"
    problem = problem or name_problem(args.dest, prepped, mesh_name)
    if not problem and not (math.isfinite(args.height_m) and args.height_m > 0.0 and math.isfinite(args.yaw_deg)):
        problem = "--height-m must be above 0 and --yaw-deg a finite number"
    if not problem and args.target_tris < 100:
        problem = "--target-tris must be at least 100"
    # Checked first, so a wrong path costs neither money nor time
    if not problem and args.uproject and not Path(args.uproject).is_file():
        problem = f"Unreal project not found: {args.uproject}"
    if not problem and args.uproject and not args.replace:
        folder = asset_root(args.dest, prepped)
        if (Path(args.uproject).parent / "Content" / folder.removeprefix("/Game/")).is_dir():
            problem = f"{folder} is already in that project; pass --replace to overwrite it"
    if not problem and args.glb and not Path(args.glb).is_file():
        problem = f"model not found: {args.glb}"
    if problem:
        print(f"ERROR: {problem}", file=sys.stderr)
        return 2

    if args.glb:
        raw = Path(args.glb)
    else:
        code, raw = generated_model(args, out)
        if code:
            return code
        if not raw.is_file():
            print(f"ERROR: the generation finished without a GLB at {raw}. See its result.json.", file=sys.stderr)
            return 2

    code = run_step("Prep: weld, reduce, re-bake textures", "prep_prop.py", "--input", raw, "--out", prepped,
                    "--target-tris", args.target_tris, "--height-m", args.height_m, "--yaw-deg", args.yaw_deg,
                    *(["--keep-crumbs"] if args.keep_crumbs else []))
    if code:
        return code
    code = run_step("Gate 1: check the model", "mesh_qa_inspect.py", "--input", prepped, "--out-dir", out / "gate1", "--strict")
    if code:
        return code
    if not args.uproject:
        print(f"\nDONE up to Gate 1: {prepped}. Look at the pictures in {out / 'gate1'}; add --uproject to import it.")
        return 0

    code = run_step("Import into Unreal", "ue_import_prop.py", "--uproject", args.uproject, "--glb", prepped, "--dest", args.dest,
                    "--name", mesh_name, *(["--replace"] if args.replace else []))
    if code:
        return code
    asset = mesh_asset_path(args.dest, prepped, mesh_name)
    code = run_step("Gate 2: check what Unreal draws", "ue_gpu_asset_qa.py", "--uproject", args.uproject, "--asset", asset,
                    "--out-dir", out / "gate2", "--strict")
    if code:
        return code
    print(f"\nDONE: {asset}. Look at the pictures in {out / 'gate1'} and {out / 'gate2'}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
