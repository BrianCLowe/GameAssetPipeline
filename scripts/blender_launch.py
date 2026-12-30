"""Run a pipeline script inside headless Blender when it was started from ordinary Python."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


def find_blender() -> str | None:
    root = Path(r"C:\Program Files\Blender Foundation")
    candidates = [os.environ.get("BLENDER_EXE", "")]
    candidates += [str(root / f"Blender 5.{minor}" / "blender.exe") for minor in range(9, -1, -1)]
    candidates.append("/Applications/Blender.app/Contents/MacOS/Blender")
    return next((c for c in candidates if c and Path(c).is_file()), None) or shutil.which("blender")


def script_args() -> list[str]:
    """This script's own arguments, whether it runs under Python or after Blender's `--`."""
    if "--" in sys.argv:
        return sys.argv[sys.argv.index("--") + 1 :]
    return sys.argv[1:]


def relaunch_inside_blender_if_needed(script_file: str) -> None:
    """Return when `bpy` is importable; otherwise rerun the script in Blender and exit with its code."""
    try:
        import bpy  # noqa: F401
        return
    except ImportError:
        pass
    blender = find_blender()
    if not blender:
        sys.stderr.write("ERROR: Blender 5.x not found. Set BLENDER_EXE or install Blender 5.x.\n")
        sys.exit(2)
    env = os.environ.copy()
    cache = Path(tempfile.gettempdir()) / "GameAssetPipeline_OptixCache"
    cache.mkdir(parents=True, exist_ok=True)
    env.setdefault("OPTIX_CACHE_PATH", str(cache))
    cmd = [blender, "--background", "--factory-startup", "--python-exit-code", "1",
           "--python", str(Path(script_file).resolve()), "--", *script_args()]
    sys.exit(subprocess.run(cmd, env=env).returncode)
