#!/usr/bin/env python3
"""Import one prepared GLB into an Unreal 5.9 project as a static mesh, check its textures and save it.

Run it from ordinary Python with the editor closed; it starts Unreal without a window:
  python scripts/ue_import_prop.py --uproject "C:/Path/Game.uproject" --glb output/sm_barrel.glb --dest /Game/Props --name SM_Barrel

The asset ends up at <dest>/<glb file name>/StaticMeshes/<name>. Nanite is turned off, because its fallback mesh
is far coarser than a prop that was already reduced to its budget. An existing asset is only replaced with --replace.
Exit codes: 0 imported and textures correct, 1 a check failed, 2 could not run.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import traceback
from pathlib import Path

ENV_CONFIG_KEY = "UE_IMPORT_PROP_CONFIG_JSON"


def asset_root(dest: str, glb: Path) -> str:
    """The folder Unreal's importer makes for one file."""
    return f"{dest.rstrip('/')}/{glb.stem}"


def mesh_asset_path(dest: str, glb: Path, name: str) -> str:
    return f"{asset_root(dest, glb)}/StaticMeshes/{name}"


def name_problem(dest: str, glb: Path, name: str) -> str:
    """Why these names cannot be used in Unreal, or an empty string."""
    if not re.fullmatch(r"/Game(/[A-Za-z0-9_]+)+/?", dest):
        return f"--dest must look like /Game/Props, got {dest} (Git Bash rewrites it: set MSYS_NO_PATHCONV=1)"
    if not re.fullmatch(r"[A-Za-z0-9_]+", name):
        return f"--name may only hold letters, digits and underscores, got {name}"
    if not re.fullmatch(r"[A-Za-z0-9_]+", glb.stem):
        return f"the GLB's file name becomes an Unreal folder, so it may only hold letters, digits and underscores: {glb.name}"
    return ""


def run_from_host() -> int:
    from ue_gpu_asset_qa import _check_running_interactive_editor, _find_ue_editor_cmd

    parser = argparse.ArgumentParser(description="Import a prepared GLB into Unreal as a checked static mesh")
    parser.add_argument("--uproject", required=True, help="Target .uproject (needs the Python and Editor Scripting plugins)")
    parser.add_argument("--glb", required=True, help="Prepared model from prep_prop.py")
    parser.add_argument("--dest", default="/Game/Props", help="Content folder (default: /Game/Props)")
    parser.add_argument("--name", required=True, help="Static mesh name, e.g. SM_Barrel")
    parser.add_argument("--report", default="", help="Report JSON (default: next to the GLB)")
    parser.add_argument("--replace", action="store_true", help="Delete and reimport the asset folder if it already exists")
    args = parser.parse_args()

    uproject, glb = Path(args.uproject).resolve(), Path(args.glb).resolve()
    problem = name_problem(args.dest, glb, args.name)
    for path in (uproject, glb):
        if not problem and not path.is_file():
            problem = f"file not found: {path}"
    ue_cmd = _find_ue_editor_cmd()
    if not problem and not ue_cmd:
        problem = "UnrealEditor-Cmd.exe not found. Set UE_EDITOR_CMD."
    if not problem and _check_running_interactive_editor():
        problem = "the Unreal editor is open. Close it first."
    if problem:
        print(f"ERROR: {problem}", file=sys.stderr)
        return 2

    report = Path(args.report).resolve() if args.report else glb.with_name(f"{glb.stem}_import_report.json")
    report.parent.mkdir(parents=True, exist_ok=True)
    report.unlink(missing_ok=True)
    log = report.with_suffix(".log")
    env = os.environ.copy()
    env[ENV_CONFIG_KEY] = json.dumps(
        dict(glb=str(glb), dest=args.dest.rstrip("/"), name=args.name, report=str(report), replace=args.replace)
    )
    cmd = [ue_cmd, str(uproject), "-run=pythonscript", f"-script={Path(__file__).resolve().as_posix()}",
           "-unattended", "-nosplash", "-NoSound", "-AllowCommandletRendering", f"-abslog={log}"]
    code = subprocess.run(cmd, env=env).returncode
    if not report.is_file():
        print(f"ERROR: Unreal exited with code {code} and wrote no report. See {log}", file=sys.stderr)
        return 2
    result = json.loads(report.read_text(encoding="utf-8"))
    print(f"\n=== UNREAL IMPORT REPORT ===\n{json.dumps(result, indent=2)}")
    return 1 if result["problems"] else 0


def _import(unreal, cfg: dict) -> None:
    eal = unreal.EditorAssetLibrary
    glb, dest = Path(cfg["glb"]), cfg["dest"]
    root, mesh_path = asset_root(dest, glb), mesh_asset_path(dest, glb, cfg["name"])
    if eal.does_directory_exist(root) and eal.list_assets(root):
        if not cfg["replace"]:
            raise RuntimeError(f"{root} already exists; pass --replace to overwrite it")
        if not eal.delete_directory(root):
            raise RuntimeError(f"Could not delete {root}")
    manager = unreal.InterchangeManager.get_interchange_manager_scripted()
    params = unreal.ImportAssetParameters()
    params.is_automated = True
    params.replace_existing = True
    imported = manager.import_asset(dest, manager.create_source_data(str(glb)), params) or []
    meshes = [o for o in imported if isinstance(o, unreal.StaticMesh)]
    if len(meshes) != 1:
        raise RuntimeError(f"Expected 1 static mesh, got {[o.get_path_name() for o in imported]}")
    path = meshes[0].get_path_name().split(".")[0]
    if path != mesh_path and not eal.rename_asset(path, mesh_path):
        raise RuntimeError(f"Could not rename {path} to {mesh_path}")
    mesh = eal.load_asset(mesh_path)
    nanite = mesh.get_editor_property("nanite_settings")
    if nanite.enabled:
        nanite.enabled = False
        # StaticMeshEditorSubsystem does not exist under -run=pythonscript, so set the property directly
        mesh.set_editor_property("nanite_settings", nanite)
    unsaved = [p for p in eal.list_assets(root) if not eal.save_asset(p.split(".")[0], only_if_is_dirty=False)]
    if unsaved:
        raise RuntimeError(f"Could not save {unsaved}")


def _check(unreal, cfg: dict) -> dict:
    mel = unreal.MaterialEditingLibrary
    mesh_path = mesh_asset_path(cfg["dest"], Path(cfg["glb"]), cfg["name"])
    mesh = unreal.EditorAssetLibrary.load_asset(mesh_path)
    if not isinstance(mesh, unreal.StaticMesh):
        raise RuntimeError(f"No static mesh at {mesh_path}")
    box = mesh.get_bounding_box()
    size = box.max - box.min
    problems: list[str] = []
    textures: dict[str, dict] = {}
    if mesh.get_editor_property("nanite_settings").enabled:
        problems.append("Nanite is still on")
    for slot in mesh.get_editor_property("static_materials"):
        material = slot.material_interface
        if material is None:
            problems.append("empty material slot")
            continue
        found = {}
        for param in mel.get_texture_parameter_names(material):
            tex = mel.get_material_instance_texture_parameter_value(material, param)
            if tex and tex.get_path_name().startswith("/Game/"):
                found[str(param)] = dict(
                    texture=tex.get_path_name().split(".")[0],
                    srgb=tex.get_editor_property("srgb"),
                    compression=tex.get_editor_property("compression_settings").name,
                )
        textures[material.get_name()] = found
        for want in ("BaseColor", "MetallicRoughness", "Normal"):
            hits = [v for k, v in found.items() if want.lower() in k.lower()]
            if not hits:
                problems.append(f"{material.get_name()}: no {want} texture")
            for hit in hits:
                if (hit["compression"] == "TC_NORMALMAP") != (want == "Normal"):
                    problems.append(f"{want} uses {hit['compression']}")
                if hit["srgb"] != (want == "BaseColor"):
                    problems.append(f"{want} has sRGB={hit['srgb']}")
    return dict(asset=mesh_path, size_cm=[round(v, 1) for v in (size.x, size.y, size.z)],
                floor_z_cm=round(box.min.z, 2), textures=textures, problems=problems)


def run_inside_unreal(unreal) -> None:
    cfg = json.loads(os.environ[ENV_CONFIG_KEY])
    try:
        _import(unreal, cfg)
        report = _check(unreal, cfg)
    except Exception:
        report = dict(problems=[traceback.format_exc()])
    report["status"] = "FAIL" if report["problems"] else "OK"
    Path(cfg["report"]).write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    try:
        import unreal as _unreal
    except ImportError:
        sys.exit(run_from_host())
    run_inside_unreal(_unreal)
