"""
Calibration corpus helper — regenerate KNOWN-BAD garment builds for Data Optics regression tests.

Runs INSIDE Blender 5.3 (`blender --background --factory-startup --python <this> -- <prep args>`).

Variants (`--variant`):
  floating_v2   Approximates the never-committed Dec-16 "floating collar" MedievalTunicDress build:
                the current prep pipeline with the 1fdc955 inward collar/clavicle/shoulder conform
                DISABLED (strictly outward-only body-clearance push). Root cause recorded in the
                original session: "body-clearance pass was strictly outward-only (pushing penetrating
                vertices out without pulling hovering collar/clavicle vertices inward)".
  current       Unmodified current prep pipeline (control).

All remaining args are forwarded verbatim to scripts/prep_metahuman_garment.py.
"""

from __future__ import annotations

import sys
from pathlib import Path

import bmesh
import bpy  # noqa: F401
from mathutils import Vector

SCRIPTS_DIR = Path(__file__).resolve().parents[1]
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import prep_metahuman_garment as pmg  # noqa: E402


def _outward_only_clearance(
    mesh_obj,
    real_body_obj,
    armature_obj,
    sh_x: float,
    bodice_clearance_mm: float,
    sleeve_clearance_mm: float,
    iters: int = 8,
    smooth_topology: bool = True,
    fit_style: str = "tunic",
    **_extra,
) -> dict:
    """Pre-1fdc955 behaviour: push penetrating verts OUT, never pull hovering collar/shoulders IN."""
    bvh_real = pmg._bvh_from_object_data(real_body_obj)
    m_neck = armature_obj.matrix_world @ armature_obj.data.bones["neck_01"].head_local
    bodice_m = bodice_clearance_mm * 0.001
    sleeve_m = sleeve_clearance_mm * 0.001

    bm = bmesh.new()
    bm.from_mesh(mesh_obj.data)
    bm.verts.ensure_lookup_table()
    pushed = 0
    for it in range(max(1, iters)):
        for v in bm.verts:
            co = v.co
            if co.z > m_neck.z + 0.08 or co.z < 0.04:
                continue
            target = sleeve_m if (abs(co.x) > sh_x + 0.035 and co.z > 0.88) else bodice_m
            hit, hn, _, _ = bvh_real.find_nearest(co)
            if hit is None:
                continue
            signed = (co - hit).dot(hn)
            if signed < target:
                v.co = co + hn * ((target - signed) * 0.75)
                if it == 0:
                    pushed += 1
    min_signed = 1e9
    for v in bm.verts:
        co = v.co
        if co.z > m_neck.z + 0.08 or co.z < 0.04:
            continue
        target = sleeve_m if (abs(co.x) > sh_x + 0.035 and co.z > 0.88) else bodice_m
        hit, hn, _, _ = bvh_real.find_nearest(co)
        if hit is None:
            continue
        signed = (co - hit).dot(hn)
        if signed < target:
            v.co = co + hn * (target - signed)
            signed = target
        min_signed = min(min_signed, signed)
    bm.normal_update()
    bm.to_mesh(mesh_obj.data)
    bm.free()
    mesh_obj.data.update()
    return {
        "pushed_verts": pushed,
        "pulled_snug_verts": 0,
        "min_real_body_clearance_mm": round(min_signed * 1000.0, 2),
        "calibration_variant": "floating_v2_outward_only",
    }


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    variant = "current"
    if "--variant" in argv:
        i = argv.index("--variant")
        if i + 1 >= len(argv) or argv[i + 1].startswith("-"):
            raise SystemExit("ERROR: --variant requires a value (floating_v2 | current)")
        variant = argv[i + 1]
        del argv[i : i + 2]
    else:
        for idx, tok in enumerate(argv):
            if tok.startswith("--variant="):
                variant = tok.split("=", 1)[1]
                del argv[idx]
                break
    if variant == "floating_v2":
        pmg.conform_collar_and_enforce_clearance = _outward_only_clearance
        print("[CALIB_REGEN] variant=floating_v2 -> inward collar conform DISABLED (outward-only clearance)")
    elif variant != "current":
        raise SystemExit(f"Unknown --variant {variant}")
    sys.argv = [sys.argv[0], "--", *argv]
    pmg.main()


if __name__ == "__main__":
    main()
