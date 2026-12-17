"""
GameAssetPipeline — Export MetaHuman Reference Body & Landmarks (UE 5.9 Headless)

Exports the reference MetaHuman combined Body+Head SkeletalMesh (and optional
secondary body such as Tina) to FBX + JSON bind-pose bone landmarks so Blender
garment fitting and FLUX.3 A-pose concept turnarounds match exact MetaHuman
proportions and joint angles.

Usage (headless UnrealEditor-Cmd.exe):
  UnrealEditor-Cmd.exe "<Project>.uproject" -NullRHI -NoSound -Unattended -NoSplash ^
      -run=pythonscript -script="...ue_export_metahuman_ref.py"
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import unreal

DEFAULT_OUT_DIR = Path(
    r"c:\Users\Brian\Projects\GameAssetPipeline\output\medieval_noble_dress\ref"
)
DEFAULT_FULLBODY_ASSET = (
    "/Game/Fab/MetaHuman_Casual_Shorts_01/OA_ARCJ_SHORTS/BINDING/NewMetaHumanCharacter_FullBody"
)
DEFAULT_TINA_ASSET = "/Game/Tina/Unpacked/TinaAssembled/Body/SKM_MC_Tina_BodyMesh"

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
    # Spawn a transient SkeletalMeshComponent via Preview/World or read RefSkeleton via PoseableMesh
    world = unreal.EditorLevelLibrary.get_editor_world()
    actor = unreal.EditorLevelLibrary.spawn_actor_from_class(
        unreal.SkeletalMeshActor, unreal.Vector(0, 0, 0), unreal.Rotator(0, 0, 0)
    )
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
        unreal.EditorLevelLibrary.destroy_actor(actor)


def main() -> None:
    out_dir = Path(os.environ.get("MH_REF_OUT_DIR", str(DEFAULT_OUT_DIR)))
    fullbody_asset = os.environ.get("MH_FULLBODY_ASSET", DEFAULT_FULLBODY_ASSET)
    tina_asset = os.environ.get("MH_TINA_ASSET", DEFAULT_TINA_ASSET)

    out_dir.mkdir(parents=True, exist_ok=True)
    fullbody_mesh = export_skm_fbx(fullbody_asset, out_dir / "mh_female_fullbody.fbx")
    landmarks = extract_bone_landmarks(fullbody_mesh)

    if tina_asset:
        tina_mesh = export_skm_fbx(tina_asset, out_dir / "tina_body.fbx")
        landmarks["tina_comparison"] = extract_bone_landmarks(tina_mesh)

    lm_path = out_dir / "mh_landmarks.json"
    lm_path.write_text(json.dumps(landmarks, indent=2), encoding="utf-8")
    unreal.log(f"[MH_REF] Wrote landmarks -> {lm_path}")


main()
