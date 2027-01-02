"""
GameAssetPipeline — Data Optics Unified CLI Router

Official unified entry point for all 9 Agent Data Optics lenses
(preserving 100% backward compatibility with individual script CLIs):

  2D, UI & ArtCraft Lenses (`scripts/artcraft_qa_inspect.py`):
    - `material`    : MaterialCraft 3x3 periodic tile-wrap, PBR energy & macro-blotch optics
    - `texture`     : TextureCraft active-UV PBR, mip-gutter & unfolded Darboux 3D seam-normal optics
    - `vector`      : VectorCraft artboard margin, dual-backdrop WCAG & 64/32/24px HUD downsample optics
    - `ui`          : Game UI/HUD/Menus — 32:9 16:9 safe-zone, snow/dungeon/clutter WCAG, 9-slice & hover jitter
    - `edit_drift`  : 2D Before <-> After I2I diffusion edit pose-lock, cyclorama & CIE LAB Delta-E drift
    - `turnaround`  : Multiview 01_front / 02_left / 03_back baseline, Z-landmark & mirror-asymmetry optics

  3D Blender 5.3 Gate 1 Lens (`scripts/mesh_qa_inspect.py`):
    - `mesh`        : Topology Z-slices, floating trash, PBR shadow-mud, Clay/Normal/PBR/Stripe AOVs & 2D Ref IoU,
                      rippled reflections, inward parts, unpainted texture & real glow/glass/moving parts (--expect)

  Unreal Engine 5.9 D3D12 Gate 2 Lens (`scripts/ue_gpu_asset_qa.py`):
    - `ue_gpu`      : Headless D3D12 float32 G-Buffer, pinhole, checkerboard fallback, HDR & GPU motion optics

  Optional Tier-2 Learned Optics Lens (`scripts/learned_optics.py`, runs in the dedicated GPU venv `.venv-optics`):
    - `character`   : Face/hand ROI tiles -> insightface det + 106-pt landmark symmetry, ArcFace identity vs 2D ref,
                      DINOv2 + LPIPS structure, DSINE normal-relief camouflage, mediapipe hand anatomy
                      Interpreter: `.venv-optics/Scripts/python.exe` (override with env LEARNED_OPTICS_PYTHON);
                      set env LEARNED_OPTICS_SERVER=http://127.0.0.1:8791 to reuse a warm `--serve` worker.
                      Setup once: `pwsh scripts/setup_learned_optics.ps1`

Usage Examples:
  python scripts/data_optics.py edit_drift --before living.png --after wounded.png --max-mutated-pct 35 --strict
  python scripts/data_optics.py turnaround --front 01_front.png --side 02_left.png --back 03_back.png --strict
  python scripts/data_optics.py material --dir output/mat_export --strict
  python scripts/data_optics.py texture --dir output/tex_export --mesh hero.glb --strict
  python scripts/data_optics.py vector --input output/icon.png --strict
  python scripts/data_optics.py ui --input output/hud_32x9.png --strict
  python scripts/data_optics.py ui --input frame.png --nine-slice 48,48,48,48 --hover frame_hover.png --strict
  python scripts/data_optics.py mesh --input hero.glb --ref-front 01_front.png --strict
  python scripts/data_optics.py ue_gpu --uproject Game.uproject --asset /Game/Art/SM_Hero --strict
  python scripts/data_optics.py character --roi-dir <run>/roi --ref-face concept/views/01_front.png --style realistic --strict
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

LENS_ALIASES = {
    "material": ("artcraft_qa_inspect.py", ["--mode", "material"]),
    "texture": ("artcraft_qa_inspect.py", ["--mode", "texture"]),
    "vector": ("artcraft_qa_inspect.py", ["--mode", "vector"]),
    "ui": ("artcraft_qa_inspect.py", ["--mode", "ui"]),
    "edit_drift": ("artcraft_qa_inspect.py", ["--mode", "edit_drift"]),
    "turnaround": ("artcraft_qa_inspect.py", ["--mode", "turnaround"]),
    "mesh": ("mesh_qa_inspect.py", []),
    "gate1": ("mesh_qa_inspect.py", []),
    "ue_gpu": ("ue_gpu_asset_qa.py", []),
    "gate2": ("ue_gpu_asset_qa.py", []),
    "character": ("learned_optics.py", ["character"]),
}

# Lenses whose script must run in a dedicated interpreter instead of sys.executable.
VENV_LENSES = {"character"}


def _default_venv_python_path() -> Path:
    repo = Path(__file__).resolve().parent.parent
    if sys.platform == "win32":
        return repo / ".venv-optics" / "Scripts" / "python.exe"
    return repo / ".venv-optics" / "bin" / "python"


def _has_server_arg(argv: list[str]) -> bool:
    for i, tok in enumerate(argv):
        if tok == "--server" and i + 1 < len(argv) and argv[i + 1].strip():
            return True
        if tok.startswith("--server=") and tok.split("=", 1)[1].strip():
            return True
    return False


def _learned_optics_python(cli_args: list[str] | None = None) -> str | None:
    """
    Interpreter for the Tier-2 sidecar:
      1. $LEARNED_OPTICS_PYTHON (file path or PATH command via shutil.which)
      2. <repo>/.venv-optics/{Scripts/python.exe, bin/python}
      3. sys.executable when a remote/warm server is configured ($LEARNED_OPTICS_SERVER or --server)
    """
    override = os.environ.get("LEARNED_OPTICS_PYTHON", "").strip()
    if override:
        if Path(override).is_file():
            return override
        resolved = shutil.which(override)
        return resolved if resolved else None
    repo = Path(__file__).resolve().parent.parent
    for cand in (repo / ".venv-optics" / "Scripts" / "python.exe", repo / ".venv-optics" / "bin" / "python"):
        if cand.is_file():
            return str(cand)
    args_to_check = cli_args if cli_args is not None else sys.argv[2:]
    if os.environ.get("LEARNED_OPTICS_SERVER", "").strip() or _has_server_arg(args_to_check):
        return sys.executable
    return None


def main() -> int:
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
        print(__doc__.strip())
        print(f"\nAvailable lenses: {', '.join(LENS_ALIASES.keys())}")
        return 0

    lens = sys.argv[1].lower().replace("-", "_")
    if lens not in LENS_ALIASES:
        sys.stderr.write(f"ERROR: Unknown Data Optics lens '{sys.argv[1]}'. Choose from: {', '.join(LENS_ALIASES.keys())}\n")
        return 2

    target_script, prefix_args = LENS_ALIASES[lens]
    script_path = Path(__file__).resolve().parent / target_script
    interpreter = sys.executable
    if lens in VENV_LENSES:
        interpreter = _learned_optics_python(sys.argv[2:])
        if interpreter is None:
            looked_for = os.environ.get("LEARNED_OPTICS_PYTHON") or _default_venv_python_path()
            sys.stderr.write(
                "ERROR: the `character` lens needs the Tier-2 Learned Optics venv, which was not found.\n"
                f"  looked for: {looked_for}\n"
                "  fix: run `pwsh scripts/setup_learned_optics.ps1` (or set LEARNED_OPTICS_PYTHON to a python with its deps, or set LEARNED_OPTICS_SERVER / --server).\n"
            )
            return 2
    cmd = [interpreter, str(script_path), *prefix_args, *sys.argv[2:]]
    return subprocess.run(cmd).returncode


if __name__ == "__main__":
    sys.exit(main())
