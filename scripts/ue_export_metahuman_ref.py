"""
GameAssetPipeline — Export MetaHuman Reference Body & Landmarks (UE 5.9 Headless)

Exports the reference MetaHuman combined Body+Head SkeletalMesh (and optional
secondary body such as Tina) to FBX + JSON bind-pose bone landmarks so Blender
garment fitting and FLUX.3 A-pose concept turnarounds match exact MetaHuman
proportions and joint angles.

Usage (headless UnrealEditor-Cmd.exe):
  UnrealEditor-Cmd.exe "<Project>.uproject" -AllowCommandletRendering -NoSound -Unattended -NoSplash ^
      -ExecutePythonScript="...ue_export_metahuman_ref.py"

Optional env / CLI overrides:
  MH_REF_OUT_DIR / --out-dir
  MH_FULLBODY_ASSET (or MH_REF_FULLBODY_PATH) / --fullbody-asset
  MH_TINA_ASSET / --tina-asset (optional secondary comparison body; empty by default)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import unreal

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT_DIR = REPO_ROOT / "output" / "metahuman_ref"
DEFAULT_FULLBODY_ASSET = (
    "/Game/Fab/MetaHuman_Casual_Shorts_01/OA_ARCJ_SHORTS/BINDING/NewMetaHumanCharacter_FullBody"
)
ENV_EXAMPLE_FULLBODY_ASSET = "/Game/MetaHumans/Common/Face/NewMetaHumanCharacter_FullBody"
DEFAULT_TINA_ASSET = ""

LANDMARK_BONES = [
    "root",
    "pelvis",
    "spine_01",
    "spine_02",
    "spine_03",
    "spine_04",
    "spine_05",
    "clavicle_l",
    "upperarm_l",
    "lowerarm_l",
    "hand_l",
    "clavicle_r",
    "upperarm_r",
    "lowerarm_r",
    "hand_r",
    "thigh_l",
    "calf_l",
    "foot_l",
    "ball_l",
    "thigh_r",
    "calf_r",
    "foot_r",
    "ball_r",
    "neck_01",
    "neck_02",
    "head",
]


def export_skm_fbx(asset_path: str, out_fbx: Path) -> unreal.SkeletalMesh:
    mesh = unreal.load_asset(asset_path)
    if not mesh or not isinstance(mesh, unreal.SkeletalMesh):
        raise RuntimeError(f"Failed to load SkeletalMesh: {asset_path}")

    out_fbx.parent.mkdir(parents=True, exist_ok=True)
    opt = unreal.FbxExportOption()
    opt.ascii = False
    opt.collision = False
    opt.export_morph_targets = False
    opt.level_of_detail = False
    opt.vertex_color = False

    task = unreal.AssetExportTask()
    task.object = mesh
    task.filename = str(out_fbx)
    task.automated = True
    task.replace_identical = True
    task.prompt = False
    task.options = opt

    ok = unreal.Exporter.run_asset_export_task(task)
    if not ok or not out_fbx.is_file():
        raise RuntimeError(f"FBX export failed for {asset_path} -> {out_fbx}")
    unreal.log(f"[MH_REF] Exported {asset_path} -> {out_fbx} ({out_fbx.stat().st_size} bytes)")
    return mesh


def extract_bone_landmarks(mesh: unreal.SkeletalMesh) -> dict:
    # Spawn a transient SkeletalMeshActor via EditorActorSubsystem so the level is never dirtied
    eas = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)
    if eas is None:
        raise RuntimeError(
            "EditorActorSubsystem is unavailable. Invoke via -ExecutePythonScript= or a live Editor session."
        )
    actor = eas.spawn_actor_from_class(
        unreal.SkeletalMeshActor,
        unreal.Vector(0.0, 0.0, 0.0),
        unreal.Rotator(roll=0.0, pitch=0.0, yaw=0.0),
        transient=True,
    )
    if actor is None:
        raise RuntimeError(f"Failed to spawn transient SkeletalMeshActor for {mesh.get_path_name()}")
    try:
        comp = actor.skeletal_mesh_component
        comp.set_skinned_asset_and_update(mesh, False)
        bones = {}
        for bname in LANDMARK_BONES:
            idx = comp.get_bone_index(bname)
            if idx != -1:
                tf = comp.get_socket_transform(bname, unreal.RelativeTransformSpace.RTS_COMPONENT)
                loc = tf.translation
                bones[bname] = {
                    "index": int(idx),
                    "x": round(float(loc.x), 3),
                    "y": round(float(loc.y), 3),
                    "z": round(float(loc.z), 3),
                }
        bounds = mesh.get_bounds()
        return {
            "asset_path": mesh.get_path_name(),
            "skeleton_path": mesh.get_editor_property("skeleton").get_path_name()
            if mesh.get_editor_property("skeleton")
            else None,
            "bounds_origin_cm": [
                round(float(bounds.origin.x), 3),
                round(float(bounds.origin.y), 3),
                round(float(bounds.origin.z), 3),
            ],
            "bounds_extent_cm": [
                round(float(bounds.box_extent.x), 3),
                round(float(bounds.box_extent.y), 3),
                round(float(bounds.box_extent.z), 3),
            ],
            "bones_cm": bones,
        }
    finally:
        if actor is not None:
            eas.destroy_actor(actor)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Export MetaHuman reference SkeletalMesh FBX and bone landmarks JSON.")
    ap.add_argument(
        "--out-dir",
        default=os.environ.get("MH_REF_OUT_DIR", str(DEFAULT_OUT_DIR)),
        help="Output directory for FBX and mh_landmarks.json (env: MH_REF_OUT_DIR).",
    )
    ap.add_argument(
        "--fullbody-asset",
        default=os.environ.get("MH_FULLBODY_ASSET")
        or os.environ.get("MH_REF_FULLBODY_PATH")
        or DEFAULT_FULLBODY_ASSET,
        help=(
            "UE asset path for the combined MetaHuman Body+Head SkeletalMesh "
            "(env: MH_FULLBODY_ASSET or MH_REF_FULLBODY_PATH; see .env.example)."
        ),
    )
    ap.add_argument(
        "--tina-asset",
        "--secondary-asset",
        dest="tina_asset",
        default=os.environ.get("MH_TINA_ASSET", DEFAULT_TINA_ASSET),
        help="Optional secondary body SkeletalMesh asset path for comparison (env: MH_TINA_ASSET).",
    )
    args, _ = ap.parse_known_args(sys.argv[1:])
    return args


def resolve_fullbody_asset_path(requested_path: str) -> str:
    """Resolve fullbody asset path, checking .env.example fallback and warning clearly when missing."""
    if unreal.EditorAssetLibrary.does_asset_exist(requested_path):
        return requested_path
    if requested_path == DEFAULT_FULLBODY_ASSET:
        if unreal.EditorAssetLibrary.does_asset_exist(ENV_EXAMPLE_FULLBODY_ASSET):
            unreal.log_warning(
                f"[MH_REF] Fallback Fab MetaHuman asset '{DEFAULT_FULLBODY_ASSET}' not found; "
                f"using standard MetaHuman path '{ENV_EXAMPLE_FULLBODY_ASSET}' (set MH_FULLBODY_ASSET to override)."
            )
            return ENV_EXAMPLE_FULLBODY_ASSET
        unreal.log_warning(
            f"[MH_REF] Default fallback Fab MetaHuman asset '{DEFAULT_FULLBODY_ASSET}' is missing in this project "
            f"(and '{ENV_EXAMPLE_FULLBODY_ASSET}' was not found). "
            "Set the MH_FULLBODY_ASSET environment variable (see .env.example) or pass --fullbody-asset."
        )
    return requested_path


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    fullbody_asset = resolve_fullbody_asset_path(args.fullbody_asset)
    tina_asset = args.tina_asset

    out_dir.mkdir(parents=True, exist_ok=True)
    fullbody_mesh = export_skm_fbx(fullbody_asset, out_dir / "mh_female_fullbody.fbx")
    landmarks = extract_bone_landmarks(fullbody_mesh)

    if tina_asset:
        try:
            tina_mesh = export_skm_fbx(tina_asset, out_dir / "tina_body.fbx")
            landmarks["tina_comparison"] = extract_bone_landmarks(tina_mesh)
        except Exception as exc:
            unreal.log_warning(
                f"[MH_REF] Optional secondary comparison body '{tina_asset}' unavailable ({exc}); "
                "continuing to write mh_landmarks.json."
            )

    lm_path = out_dir / "mh_landmarks.json"
    lm_path.write_text(json.dumps(landmarks, indent=2, allow_nan=False), encoding="utf-8")
    unreal.log(f"[MH_REF] Wrote landmarks -> {lm_path}")


if __name__ == "__main__":
    main()
