"""
GameAssetPipeline — UE 5.9 Multi-Build MetaHuman Outfit Resize & PhysicsDirector Gate 2 QA

Verifies a packaged resizable UChaosOutfitAsset (OA_<Slug>) across two distinct
MetaHuman body builds:
  1. Slender MetaHuman (Tina: SKM_Test_SlenderFemale_CombinedSkelMesh)
  2. Synthesized Larger-Build Female MetaHuman (SKM_Test_LargeFemale_CombinedSkelMesh)

Steps:
  - Imports SKM_Test_LargeFemale_CombinedSkelMesh.fbx & SKM_Test_Tina_CombinedSkelMesh.fbx
  - Resizes OA_<Slug> onto both builds via /ChaosOutfitAsset/ResizeOutfitTemplate
  - Runs PhysicsDirector (auto_generate_cloth_and_groom_collider, plus opt-in auto_segment_garment_cloth when --cloth-preset is set)
  - Spawns both actors with Body + UChaosClothComponent + BodyROM motion pose
  - Runs PhysicsDirector Data Optics:
      * run_actor_multi_component_data_optics (two-sided poke-through + hovering/floating clearance)
      * run_garment_fit_data_optics (zone-stratified 3D collar/shoulder/back/chest fit + 4-panel Cutaway PNG)
      * run_cloth_settle_delta_optics (pre-sim vs post-sim Chaos Cloth collider-inflation hover & frozen-cloth check)
  - Captures 6-angle neutral + 2-angle BodyROM D3D12 GPU showcase screenshots.
  - Enforces `--strict` (exit 1) on support-zone hovering, collider inflation hover, or poke-through.

Run with:
  UnrealEditor-Cmd.exe "<Project>.uproject" -AllowCommandletRendering -NoSound -Unattended -NoSplash ^
      -DPCVars=Editor.AsyncTextureCompilation=0,r.TextureStreaming=0,r.Streaming.AllowFastForceResident=1 ^
      -ExecutePythonScript="...ue_verify_metahuman_outfit.py --strict"
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import unreal

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT_DIR = REPO_ROOT / "output" / "medieval_tunic_dress" / "qa_gate2"
DEFAULT_LARGE_FBX = (
    REPO_ROOT / "output" / "medieval_tunic_dress" / "ref" / "SKM_Test_LargeFemale_CombinedSkelMesh.fbx"
)
DEFAULT_SLENDER_FBX = (
    REPO_ROOT / "output" / "medieval_tunic_dress" / "ref" / "SKM_Test_Tina_CombinedSkelMesh.fbx"
)

DEFAULT_MH_SKEL_PATH = "/MetaHumanCharacter/Female/Medium/NormalWeight/Body/metahuman_base_skel.metahuman_base_skel"
DEFAULT_OA_PATH = "/Game/Art/Wardrobe/MedievalTunicDress/OA_MedievalTunicDress"
DEFAULT_CA_PATH = "/Game/Art/Wardrobe/MedievalTunicDress/Cloth/CA_MedievalTunicDress"
DEFAULT_BODY_ROM_ANIM_PATH = "/MetaHumanCharacter/Optional/Animation/TemplateAnimations/Technical_Loops/BodyROM/mhc_body_rom_body"
DEFAULT_CLOTH_PRESET = ""

# Backwards-compatible module constants
OUT_DIR = DEFAULT_OUT_DIR
LARGE_FBX = DEFAULT_LARGE_FBX
SLENDER_FBX = DEFAULT_SLENDER_FBX
MH_SKEL_PATH = DEFAULT_MH_SKEL_PATH
OA_PATH = DEFAULT_OA_PATH
CA_PATH = DEFAULT_CA_PATH
BODY_ROM_ANIM_PATH = DEFAULT_BODY_ROM_ANIM_PATH


def log(msg: str) -> None:
    unreal.log(f"[GATE2_MH] {msg}")


def get_or_create_neutral_skin_material(dest_dir: str = "/Game/Art/Wardrobe/MedievalTunicDress/TestBodies") -> unreal.Material:
    mat_name = "M_TestNeutralSkin"
    full_path = f"{dest_dir}/{mat_name}"
    if unreal.EditorAssetLibrary.does_asset_exist(full_path):
        unreal.EditorAssetLibrary.delete_asset(full_path)

    mat = unreal.AssetToolsHelpers.get_asset_tools().create_asset(
        mat_name, dest_dir, unreal.Material, unreal.MaterialFactoryNew()
    )
    MEL = unreal.MaterialEditingLibrary
    MEL.set_base_material_usage(mat, unreal.MaterialUsage.MATUSAGE_SKELETAL_MESH, True)

    c_col = MEL.create_material_expression(mat, unreal.MaterialExpressionConstant3Vector, -360, -120)
    c_col.set_editor_property("constant", unreal.LinearColor(0.46, 0.34, 0.29, 1.0))
    c_rgh = MEL.create_material_expression(mat, unreal.MaterialExpressionConstant, -360, 80)
    c_rgh.set_editor_property("r", 0.62)
    c_spec = MEL.create_material_expression(mat, unreal.MaterialExpressionConstant, -360, 140)
    c_spec.set_editor_property("r", 0.15)
    c_met = MEL.create_material_expression(mat, unreal.MaterialExpressionConstant, -360, 200)
    c_met.set_editor_property("r", 0.0)

    if unreal.SystemLibrary.get_console_variable_int_value("r.Substrate") == 0:
        MEL.connect_material_property(c_col, "", unreal.MaterialProperty.MP_BASE_COLOR)
        MEL.connect_material_property(c_rgh, "", unreal.MaterialProperty.MP_ROUGHNESS)
        MEL.connect_material_property(c_spec, "", unreal.MaterialProperty.MP_SPECULAR)
        MEL.connect_material_property(c_met, "", unreal.MaterialProperty.MP_METALLIC)
    else:
        slab = MEL.create_material_expression(mat, unreal.MaterialExpressionSubstrateSlabBSDF, -120, -40)
        MEL.connect_material_expressions(c_col, "", slab, "Diffuse Albedo")
        MEL.connect_material_expressions(c_rgh, "", slab, "Roughness")
        MEL.connect_material_property(slab, "", unreal.MaterialProperty.MP_FRONT_MATERIAL)

    MEL.recompile_material(mat)
    MEL.get_statistics(mat)
    unreal.EditorAssetLibrary.save_loaded_asset(mat)
    return mat


def import_test_body(
    skel: unreal.Skeleton,
    fbx_path: Path,
    asset_name: str,
    skin_mat: unreal.Material,
    dest_dir: str = "/Game/Art/Wardrobe/MedievalTunicDress/TestBodies",
) -> unreal.SkeletalMesh:
    full_path = f"{dest_dir}/{asset_name}"

    opt = unreal.FbxImportUI()
    opt.import_mesh = True
    opt.import_textures = False
    opt.import_materials = False
    opt.import_animations = False
    opt.automated_import_should_detect_type = False
    opt.mesh_type_to_import = unreal.FBXImportType.FBXIT_SKELETAL_MESH
    opt.skeleton = skel
    opt.skeletal_mesh_import_data.normal_import_method = unreal.FBXNormalImportMethod.FBXNIM_IMPORT_NORMALS
    opt.skeletal_mesh_import_data.import_mesh_lods = False

    task = unreal.AssetImportTask()
    task.filename = str(fbx_path)
    task.destination_path = dest_dir
    task.destination_name = asset_name
    task.replace_existing = True
    task.automated = True
    task.save = True
    task.options = opt
    unreal.AssetToolsHelpers.get_asset_tools().import_asset_tasks([task])

    mesh = unreal.load_asset(full_path)
    if not mesh:
        raise RuntimeError(f"Failed to import {full_path}")

    slots = list(mesh.get_editor_property("materials"))
    if not slots:
        slots = [unreal.SkeletalMaterial(material_interface=skin_mat, material_slot_name="Body")]
    else:
        for sm in slots:
            sm.set_editor_property("material_interface", skin_mat)
    mesh.set_editor_property("materials", slots)
    unreal.EditorAssetLibrary.save_loaded_asset(mesh)
    log(f"Imported & textured test body: {mesh.get_path_name()}")
    return mesh


def resize_outfit_for_body(
    df_sub: unreal.DataflowScriptingSubsystem,
    oa_source: unreal.ChaosOutfitAsset,
    target_body: unreal.SkeletalMesh,
    out_asset_path: str,
) -> unreal.ChaosOutfitAsset:
    if unreal.EditorAssetLibrary.does_asset_exist(out_asset_path):
        resized = unreal.load_asset(out_asset_path)
    else:
        resized = df_sub.create_asset_with_dataflow(
            unreal.ChaosOutfitAsset,
            out_asset_path,
            "/ChaosOutfitAsset/ResizeOutfitTemplate.ResizeOutfitTemplate",
        )
    df_sub.set_variable_override(resized, "ResizableOutfit", oa_source.get_path_name())
    df_sub.set_variable_override(resized, "TargetBody", target_body.get_path_name())
    unreal.DataflowBlueprintLibrary.regenerate_asset_from_dataflow(resized)
    unreal.EditorAssetLibrary.save_loaded_asset(resized)
    log(f"Resized OA -> {resized.get_path_name()} for {target_body.get_name()}")
    return resized


def setup_neutral_lookdev_lighting(world: unreal.World) -> list[unreal.Actor]:
    eas = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)
    if eas is None:
        raise RuntimeError("EditorActorSubsystem is unavailable for spawning lookdev lights.")
    spawned: list[unreal.Actor] = []

    # Skylight (DaylightAmbientCubemap fill so metallic trims never reflect pitch black in blank worlds)
    sky = eas.spawn_actor_from_class(
        unreal.SkyLight,
        unreal.Vector(0.0, 0.0, 300.0),
        unreal.Rotator(roll=0.0, pitch=0.0, yaw=0.0),
        transient=True,
    )
    if sky is not None:
        sky.light_component.set_mobility(unreal.ComponentMobility.MOVABLE)
        sky.light_component.set_intensity(2.5)
        amb_cube = unreal.load_asset("/Engine/MapTemplates/Sky/DaylightAmbientCubemap")
        if amb_cube is not None:
            sky.light_component.set_editor_property(
                "source_type", unreal.SkyLightSourceType.SLS_SPECIFIED_CUBEMAP
            )
            if hasattr(sky.light_component, "set_cubemap"):
                sky.light_component.set_cubemap(amb_cube)
            else:
                sky.light_component.set_editor_property("cubemap", amb_cube)
        else:
            sky.light_component.set_editor_property(
                "source_type", unreal.SkyLightSourceType.SLS_CAPTURED_SCENE
            )
            if hasattr(sky.light_component, "recapture_sky"):
                sky.light_component.recapture_sky()
        spawned.append(sky)

    # Key directional light (~32 deg pitch down, -125 deg yaw off-axis from +Y front, soft penumbra)
    key = eas.spawn_actor_from_class(
        unreal.DirectionalLight,
        unreal.Vector(0.0, 0.0, 300.0),
        unreal.Rotator(roll=0.0, pitch=-32.0, yaw=-125.0),
        transient=True,
    )
    if key is not None:
        key.light_component.set_mobility(unreal.ComponentMobility.MOVABLE)
        key.light_component.set_intensity(3.0)
        key.light_component.set_editor_property("light_source_angle", 3.5)
        key.light_component.set_editor_property("contact_shadow_length", 0.0)
        spawned.append(key)

    # Fill directional light from opposite front-right (+Y/+X)
    fill = eas.spawn_actor_from_class(
        unreal.DirectionalLight,
        unreal.Vector(0.0, 0.0, 300.0),
        unreal.Rotator(roll=0.0, pitch=-20.0, yaw=-60.0),
        transient=True,
    )
    if fill is not None:
        fill.light_component.set_mobility(unreal.ComponentMobility.MOVABLE)
        fill.light_component.set_intensity(2.0)
        fill.light_component.set_cast_shadows(False)
        spawned.append(fill)

    # Balanced posterior 2-light setup so neutral_back is evenly sculpted without flat flashlight washout
    rim = eas.spawn_actor_from_class(
        unreal.DirectionalLight,
        unreal.Vector(0.0, 0.0, 300.0),
        unreal.Rotator(roll=0.0, pitch=-28.0, yaw=118.0),
        transient=True,
    )
    if rim is not None:
        rim.light_component.set_mobility(unreal.ComponentMobility.MOVABLE)
        rim.light_component.set_intensity(2.3)
        rim.light_component.set_cast_shadows(False)
        spawned.append(rim)

    back_fill = eas.spawn_actor_from_class(
        unreal.DirectionalLight,
        unreal.Vector(0.0, 0.0, 300.0),
        unreal.Rotator(roll=0.0, pitch=-18.0, yaw=58.0),
        transient=True,
    )
    if back_fill is not None:
        back_fill.light_component.set_mobility(unreal.ComponentMobility.MOVABLE)
        back_fill.light_component.set_intensity(1.4)
        back_fill.light_component.set_cast_shadows(False)
        spawned.append(back_fill)
    return spawned


def _uget(obj, *names, default=None):
    """Read a USTRUCT property across UE Python's b-prefix stripping (e.g. C++ bPassed -> Python passed)."""
    for name in names:
        if hasattr(obj, name):
            return getattr(obj, name)
    return default


def capture_4angles_for_build(
    agent,
    world: unreal.World,
    label: str,
    body_mesh: unreal.SkeletalMesh,
    outfit_asset: unreal.ChaosOutfitAsset,
    phys_asset: unreal.PhysicsAsset,
    anim_seq: unreal.AnimSequenceBase | None,
    face_mesh: unreal.SkeletalMesh | None = None,
    out_dir: Path | None = None,
) -> dict:
    eas = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)
    if eas is None:
        raise RuntimeError("EditorActorSubsystem is unavailable for Gate 2 capture.")
    actor = eas.spawn_actor_from_class(
        unreal.SkeletalMeshActor,
        unreal.Vector(0.0, 0.0, 0.0),
        unreal.Rotator(roll=0.0, pitch=0.0, yaw=0.0),
        transient=True,
    )
    if actor is None:
        raise RuntimeError(f"Failed to spawn transient SkeletalMeshActor for build '{label}'")
    try:
        body_comp = actor.skeletal_mesh_component
        body_comp.set_skinned_asset_and_update(body_mesh, False)
        body_comp.set_editor_property("cast_contact_shadow", False)
        if phys_asset:
            body_comp.set_physics_asset(phys_asset, True)

        sds = unreal.get_engine_subsystem(unreal.SubobjectDataSubsystem)
        if sds is None:
            raise RuntimeError("SubobjectDataSubsystem is unavailable.")

        def add_subobj(comp_class):
            def _comp_key(c):
                return c.get_path_name() if hasattr(c, "get_path_name") else id(c)

            before_comps = list(actor.get_components_by_class(comp_class))
            before_keys = {_comp_key(c) for c in before_comps}
            handles = sds.k2_gather_subobject_data_for_instance(actor)
            parent_h = handles[1] if len(handles) > 1 else handles[0]
            params = unreal.AddNewSubobjectParams(parent_handle=parent_h, new_class=comp_class)
            new_h, fail_reason = sds.add_new_subobject(params)
            if str(fail_reason):
                raise RuntimeError(f"add_new_subobject({comp_class}) failed: {fail_reason}")

            # Resolve deterministically via SubobjectData handle first, then before/after set-diff
            if hasattr(unreal, "SubobjectDataBlueprintFunctionLibrary") and hasattr(
                sds, "k2_find_subobject_data_from_handle"
            ):
                try:
                    found = sds.k2_find_subobject_data_from_handle(new_h)
                    sub_data = found[1] if isinstance(found, tuple) else found
                    if sub_data is not None:
                        obj = unreal.SubobjectDataBlueprintFunctionLibrary.get_object(sub_data)
                        if obj is not None and isinstance(obj, comp_class):
                            return obj
                except Exception:
                    pass

            after_comps = list(actor.get_components_by_class(comp_class))
            created = [c for c in after_comps if _comp_key(c) not in before_keys]
            if len(created) == 1:
                return created[0]
            if created:
                return created[-1]
            raise RuntimeError(
                f"add_new_subobject({comp_class}) did not register a new component on {actor.get_name()}"
            )

        face_comp = None
        if face_mesh:
            face_comp = add_subobj(unreal.SkeletalMeshComponent)
            face_comp.set_skinned_asset_and_update(face_mesh, False)
            face_comp.set_editor_property("cast_contact_shadow", False)
            face_comp.set_leader_pose_component(body_comp)

        cloth_comp = add_subobj(unreal.ChaosClothComponent)
        cloth_comp.set_asset(outfit_asset)
        cloth_comp.set_leader_pose_component(body_comp)
        cloth_comp.set_simulate_in_editor(True)
        cloth_comp.set_enable_simulation(True)
        cloth_comp.set_editor_property("cast_contact_shadow", False)
        if phys_asset:
            try:
                cloth_comp.add_collision_source(body_comp, phys_asset, True)
            except Exception as exc:
                log(f"add_collision_source note: {exc}")

        # Apply PhysicsDirector runtime subsystem (UWorldSubsystem) via UE 5.9 unreal.get_world_subsystem
        try:
            rt_cls = getattr(unreal, "PhysicsDirectorRuntimeSubsystem", None) or getattr(
                unreal, "PhysicsPainterRuntimeSubsystem", None
            )
            rt_sub = (
                unreal.get_world_subsystem(world, rt_cls)
                if (rt_cls is not None and world is not None and hasattr(unreal, "get_world_subsystem"))
                else None
            )
            if rt_sub:
                rt_sub.apply_physics_to_actor(actor)
        except Exception as exc:
            log(f"apply_physics_to_actor note: {exc}")

        build_dir = (out_dir or OUT_DIR) / label
        build_dir.mkdir(parents=True, exist_ok=True)

        # Force mip residency & shader compilation before capturing
        mat_names = []
        for m in cloth_comp.get_materials():
            if m:
                mat_names.append(m.get_name())
                try:
                    m.set_force_mip_levels_to_be_resident(True, True, 30.0, 0, True)
                except Exception:
                    pass
            else:
                mat_names.append("None")

        def look_at(cam_pos: unreal.Vector, target: unreal.Vector) -> unreal.Rotator:
            return unreal.MathLibrary.find_look_at_rotation(cam_pos, target)

        center = unreal.Vector(0, 0, 86)
        cams = [
            ("neutral_front", unreal.Vector(0, 265, 92), center),
            ("neutral_oblique", unreal.Vector(170, 205, 98), center),
            ("neutral_side", unreal.Vector(265, 0, 92), center),
            ("neutral_back", unreal.Vector(0, -265, 92), center),
            ("neutral_overhead", unreal.Vector(0, 38, 280), unreal.Vector(0, 0, 105)),
            ("neutral_underhem", unreal.Vector(65, 150, -20), unreal.Vector(0, 0, 55)),
        ]

        saved_pngs = []
        for cname, cpos, ctgt in cams:
            out_png = str(build_dir / f"{cname}.png")
            try:
                cloth_comp.force_next_update_teleport_and_reset()
            except Exception:
                pass
            ok = agent.capture_full_detail_showcase_screenshot(
                world, out_png, cpos, look_at(cpos, ctgt), 38.0, 1024, 1280, 16, 0.0
            )
            saved_pngs.append((cname, ok, out_png))
            log(f"[{label}] Capture {cname}: ok={ok}")

        # 2. Data Optics: Multi-Component (poke-through + hovering), Two-Sided Garment Fit Cutaway, & Cloth Settle Delta
        build_flags: list[str] = []
        build_warnings: list[str] = []

        slot_fallbacks = [
            m
            for m in mat_names
            if m in ("None", "WorldGridMaterial", "DefaultMaterial")
            or "WorldGridMaterial" in m
            or "DefaultMaterial" in m
        ]

        optics_png = str(build_dir / f"{label}_multi_optics.png")
        optics_summary = ""
        multi_metrics: dict = {}
        try:
            optics_res = agent.run_actor_multi_component_data_optics(
                target_actor=actor,
                resolution=512,
                optional_diagnostic_strip_png_path=optics_png,
                include_four_canonical_views=True,
            )
            optics_summary = str(optics_res)
            hover_px = int(_uget(optics_res, "total_hovering_floating_pixels", default=0))
            hover_p95 = float(_uget(optics_res, "worst_p95_hover_clearance_mm", default=0.0))
            poke_px = int(
                _uget(optics_res, "total_screen_space_poke_through_pixels", "total_poke_through_pixels", default=0)
            )
            z_fight_px = int(
                _uget(
                    optics_res,
                    "total_coplanar_z_fighting_pixels",
                    "total_coplanar_z_fight_pixels",
                    default=0,
                )
            )
            fallback_count = int(_uget(optics_res, "fallback_material_component_count", default=0))
            fallback_names = [
                str(n) for n in (_uget(optics_res, "fallback_material_component_names", default=[]) or [])
            ]
            used_hw_rhi = _uget(optics_res, "used_hardware_rhi", "b_used_hardware_rhi", default=None)
            multi_ok = bool(_uget(optics_res, "success", "passed", "b_passed", default=True))

            has_fallback = fallback_count > 0 or bool(slot_fallbacks)
            rhi_ok = used_hw_rhi is not False
            multi_metrics = {
                "passed": multi_ok and hover_px == 0 and poke_px <= 25 and (not has_fallback) and rhi_ok,
                "used_hardware_rhi": used_hw_rhi,
                "total_poke_through_pixels": poke_px,
                "total_coplanar_z_fighting_pixels": z_fight_px,
                "total_hovering_floating_pixels": hover_px,
                "worst_p95_hover_clearance_mm": round(hover_p95, 2),
                "fallback_material_component_count": fallback_count,
                "fallback_material_component_names": fallback_names,
            }
            if not multi_ok:
                build_flags.append(
                    f"UE_MULTI_COMP_OPTICS_FAIL ({label}: multi-component Data Optics returned success=False)"
                )
            if used_hw_rhi is False:
                build_flags.append(
                    f"UE_NULL_RHI_NO_GPU_RENDER ({label}: multi-component Data Optics ran without a hardware GPU RHI)"
                )
            if has_fallback:
                fb_detail_parts = []
                if fallback_count > 0:
                    fb_detail_parts.append(
                        f"components={fallback_count}"
                        + (f" [{', '.join(fallback_names)}]" if fallback_names else "")
                    )
                if slot_fallbacks:
                    fb_detail_parts.append(f"cloth_slots=[{', '.join(slot_fallbacks)}]")
                build_flags.append(f"WORLD_GRID_FALLBACK_MATERIAL ({label}: {'; '.join(fb_detail_parts)})")
            if hover_px > 0:
                build_flags.append(
                    f"UE_MULTI_COMP_HOVERING_GARMENT ({label}: {hover_px} hovering pixels, worst P95 {hover_p95:.1f} mm)"
                )
            if poke_px > 25:
                build_flags.append(
                    f"UE_MULTI_COMP_POKE_THROUGH ({label}: {poke_px} screen-space poke-through pixels)"
                )
            log(f"[{label}] Multi-component Data Optics: {multi_metrics}")
        except Exception as exc:
            optics_summary = f"ERROR: {exc}"
            multi_metrics = {"passed": False, "error": str(exc)}
            build_flags.append(f"UE_MULTI_COMP_OPTICS_ERROR ({label}: {type(exc).__name__}: {exc})")
            if slot_fallbacks:
                build_flags.append(
                    f"WORLD_GRID_FALLBACK_MATERIAL ({label}: cloth_slots=[{', '.join(slot_fallbacks)}])"
                )
            log(f"[{label}] Multi-component Data Optics error: {exc}")

        # 2b. Two-sided 3D Garment Fit + Tailor's Cutaway (PhysicsDirectorADO::RunGarmentFitDataOptics)
        fit_cutaway_png = str(build_dir / f"{label}_garment_fit_cutaway.png")
        garment_fit_metrics: dict = {}
        if hasattr(agent, "run_garment_fit_data_optics"):
            try:
                fit_res = agent.run_garment_fit_data_optics(
                    body_comp, cloth_comp, fit_cutaway_png, 384, 18.0, 14.0, 22.0, 28.0, -1.0
                )
                fit_passed = bool(_uget(fit_res, "passed", "b_passed", default=False))
                fit_floating = bool(
                    _uget(fit_res, "detected_floating_garment", "b_detected_floating_garment", default=False)
                )
                fit_code = str(_uget(fit_res, "failure_code", default=""))
                garment_fit_metrics = {
                    "passed": fit_passed,
                    "detected_floating_garment": fit_floating,
                    "failure_code": fit_code,
                    "collar_rim_gap_p90_mm": round(float(_uget(fit_res, "collar_rim_gap_p90_mm", default=0.0)), 2),
                    "shoulder_support_p90_mm": round(float(_uget(fit_res, "shoulder_support_p90_mm", default=0.0)), 2),
                    "upper_back_p90_mm": round(float(_uget(fit_res, "upper_back_p90_mm", default=0.0)), 2),
                    "upper_chest_p90_mm": round(float(_uget(fit_res, "upper_chest_p90_mm", default=0.0)), 2),
                    "total_poke_through_vertex_count": int(_uget(fit_res, "total_poke_through_vertex_count", default=0)),
                    "total_support_hover_vertex_count": int(
                        _uget(fit_res, "total_support_hover_vertex_count", default=0)
                    ),
                    "cutaway_strip_png": fit_cutaway_png,
                }
                if not fit_passed:
                    build_flags.append(
                        f"{fit_code or 'UE_GARMENT_FIT_FAIL'} ({label}: collar_p90={garment_fit_metrics['collar_rim_gap_p90_mm']}mm, "
                        f"shoulder_p90={garment_fit_metrics['shoulder_support_p90_mm']}mm, poke_verts={garment_fit_metrics['total_poke_through_vertex_count']})"
                    )
                log(f"[{label}] Garment Fit Data Optics: {garment_fit_metrics}")
            except Exception as exc:
                garment_fit_metrics = {"passed": False, "error": str(exc)}
                build_flags.append(f"UE_GARMENT_FIT_OPTICS_ERROR ({label}: {type(exc).__name__}: {exc})")
                log(f"[{label}] Garment Fit Data Optics error: {exc}")

        # 2c. Pre-Sim vs Post-Sim Chaos Cloth Settle Delta (PhysicsDirectorADO::RunClothSettleDeltaOptics)
        settle_metrics: dict = {}
        if hasattr(agent, "run_cloth_settle_delta_optics"):
            try:
                settle_res = agent.run_cloth_settle_delta_optics(body_comp, cloth_comp, 30, 0.0166667, 8.0, 2.0)
                s_passed = bool(_uget(settle_res, "passed", "b_passed", default=False))
                s_infl = bool(
                    _uget(
                        settle_res,
                        "detected_collider_inflation_hover",
                        "b_detected_collider_inflation_hover",
                        default=False,
                    )
                )
                s_frozen = bool(
                    _uget(settle_res, "detected_frozen_rigid_cloth", "b_detected_frozen_rigid_cloth", default=False)
                )
                s_code = str(_uget(settle_res, "failure_code", default=""))
                s_frozen_warn_only = s_frozen and (not s_infl) and (s_code in ("", "FROZEN_RIGID_CLOTH_SIM"))
                settle_metrics = {
                    "passed": s_passed,
                    "detected_collider_inflation_hover": s_infl,
                    "detected_frozen_rigid_cloth": s_frozen,
                    "failure_code": "" if s_frozen_warn_only else s_code,
                    "warning_code": s_code if s_frozen_warn_only else "",
                    "pre_sim_support_p50_mm": round(
                        float(_uget(settle_res, "pre_sim_support_clearance_p50_mm", default=0.0)), 2
                    ),
                    "post_sim_support_p50_mm": round(
                        float(_uget(settle_res, "post_sim_support_clearance_p50_mm", default=0.0)), 2
                    ),
                    "support_zone_clearance_delta_mm": round(
                        float(_uget(settle_res, "support_zone_clearance_delta_mm", default=0.0)), 2
                    ),
                    "free_drape_sag_delta_mm": round(
                        float(_uget(settle_res, "free_drape_sag_delta_mm", default=0.0)), 2
                    ),
                }
                if s_infl:
                    build_flags.append(
                        f"COLLIDER_CAPSULE_INFLATION_HOVER ({label}: support delta +{settle_metrics['support_zone_clearance_delta_mm']} mm)"
                    )
                elif not s_passed and (not s_frozen or s_code not in ("", "FROZEN_RIGID_CLOTH_SIM")):
                    build_flags.append(f"{s_code or 'UE_CLOTH_SETTLE_OPTICS_FAIL'} ({label})")
                if s_frozen:
                    build_warnings.append(
                        f"FROZEN_RIGID_CLOTH_SIM ({label}: free-drape sag {settle_metrics['free_drape_sag_delta_mm']} mm < 2.0 mm)"
                    )
                log(f"[{label}] Cloth Settle Delta Optics: {settle_metrics}")
            except Exception as exc:
                settle_metrics = {"passed": False, "error": str(exc)}
                build_flags.append(f"UE_CLOTH_SETTLE_OPTICS_ERROR ({label}: {type(exc).__name__}: {exc})")
                log(f"[{label}] Cloth Settle Delta Optics error: {exc}")

        # 3. Active motion pose (BodyROM mid-stride / arm swing, Oblique + Back)
        if anim_seq:
            body_comp.set_update_animation_in_editor(True)
            play_len = 0.0
            try:
                play_len = float(anim_seq.get_play_length())
            except Exception:
                try:
                    play_len = float(anim_seq.get_editor_property("sequence_length"))
                except Exception:
                    play_len = 0.0
            pose_time = min(2.35, 0.5 * play_len) if (0.0 < play_len < 2.35) else 2.35
            # Toggle mode -> override_animation_data synchronously evaluates & refreshes bone transforms
            # at pose_time in UE 5.9 (SkeletalMeshComponent.cpp:4437-4453), then reset Chaos Cloth onto pose.
            body_comp.set_animation_mode(unreal.AnimationMode.ANIMATION_BLUEPRINT)
            body_comp.override_animation_data(anim_seq, False, False, pose_time, 0.0)
            body_comp.set_visibility(False, True)
            body_comp.set_visibility(True, True)
            try:
                cloth_comp.force_next_update_teleport_and_reset()
            except Exception as exc:
                log(f"[{label}] cloth reset note before motion capture: {exc}")
            for mname, mpos in (
                ("motion_oblique", unreal.Vector(170, 205, 98)),
                ("motion_back", unreal.Vector(0, -265, 92)),
            ):
                out_anim_png = str(build_dir / f"{mname}.png")
                ok_anim = agent.capture_full_detail_showcase_screenshot(
                    world,
                    out_anim_png,
                    mpos,
                    look_at(mpos, center),
                    38.0,
                    1024,
                    1280,
                    18,
                    0.0,
                )
                saved_pngs.append((mname, ok_anim, out_anim_png))
                log(f"[{label}] Capture {mname}: ok={ok_anim}")

        return {
            "label": label,
            "status": "FAIL" if build_flags else ("WARN" if build_warnings else "PASS"),
            "flags": build_flags,
            "warnings": build_warnings,
            "outfit_materials": mat_names,
            "multi_component_optics": optics_summary,
            "multi_component_metrics": multi_metrics,
            "garment_fit_metrics": garment_fit_metrics,
            "cloth_settle_delta_metrics": settle_metrics,
            "captures": saved_pngs,
        }
    finally:
        if actor is not None:
            try:
                eas.destroy_actor(actor)
            except Exception:
                pass


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="UE 5.9 Multi-Build MetaHuman Outfit Gate 2 Verifier")
    ap.add_argument("--strict", action="store_true", help="Exit with code 1 when any build triggers FAIL flags")
    ap.add_argument(
        "--out-dir",
        default=os.environ.get("GATE2_OUT_DIR", str(DEFAULT_OUT_DIR)),
        help="Output directory for captures & gate2_multibuild_report.json (env: GATE2_OUT_DIR).",
    )
    ap.add_argument(
        "--slender-fbx",
        default=os.environ.get("GATE2_SLENDER_FBX", str(DEFAULT_SLENDER_FBX)),
        help="Slender MetaHuman CombinedSkelMesh FBX path (env: GATE2_SLENDER_FBX).",
    )
    ap.add_argument(
        "--large-fbx",
        default=os.environ.get("GATE2_LARGE_FBX", str(DEFAULT_LARGE_FBX)),
        help="Larger-build MetaHuman CombinedSkelMesh FBX path (env: GATE2_LARGE_FBX).",
    )
    ap.add_argument(
        "--mh-skel",
        default=os.environ.get("MH_SKEL_PATH", DEFAULT_MH_SKEL_PATH),
        help="MetaHuman base USkeleton path (env: MH_SKEL_PATH).",
    )
    ap.add_argument(
        "--oa-path",
        default=os.environ.get("GATE2_OA_PATH", DEFAULT_OA_PATH),
        help="Source resizable UChaosOutfitAsset path (env: GATE2_OA_PATH).",
    )
    ap.add_argument(
        "--ca-path",
        default=os.environ.get("GATE2_CA_PATH", DEFAULT_CA_PATH),
        help="Source UChaosClothAsset path (env: GATE2_CA_PATH).",
    )
    ap.add_argument(
        "--dest-root",
        default=os.environ.get("GATE2_DEST_ROOT", ""),
        help="UE destination root for TestBodies/TestOutfits (defaults to parent package of --oa-path).",
    )
    ap.add_argument(
        "--body-rom-anim",
        default=os.environ.get("GATE2_BODY_ROM_ANIM", DEFAULT_BODY_ROM_ANIM_PATH),
        help="Optional BodyROM UAnimSequenceBase path for active-motion captures (env: GATE2_BODY_ROM_ANIM).",
    )
    ap.add_argument(
        "--cloth-preset",
        default=os.environ.get("GATE2_CLOTH_PRESET", DEFAULT_CLOTH_PRESET),
        help=(
            "Optional PhysicsDirector garment cloth preset name (e.g. Dress) to opt-in re-segment, bake, "
            "and save ca_source/oa_source before resizing (env: GATE2_CLOTH_PRESET, default: '' = read-only)."
        ),
    )
    args, _ = ap.parse_known_args(sys.argv[1:])
    return args


def _open_transient_blank_world() -> unreal.World:
    """Open an unsaved transient blank world so Gate 2 captures never mutate a persistent level."""
    world = None
    if hasattr(unreal, "EditorLoadingAndSavingUtils"):
        try:
            world = unreal.EditorLoadingAndSavingUtils.new_blank_map(False)
        except Exception as exc:
            log(f"EditorLoadingAndSavingUtils.new_blank_map(False) note: {exc}")
    if world is None:
        ues = unreal.get_editor_subsystem(unreal.UnrealEditorSubsystem)
        if ues is not None:
            world = ues.get_editor_world()
    if world is None:
        les = unreal.get_editor_subsystem(unreal.LevelEditorSubsystem)
        if les is not None:
            les.new_level("/Temp/Gate2_TransientCaptureMap")
            ues = unreal.get_editor_subsystem(unreal.UnrealEditorSubsystem)
            world = ues.get_editor_world() if ues is not None else None
    if world is None:
        raise RuntimeError(
            "Unable to acquire a transient editor world. Invoke with -AllowCommandletRendering -ExecutePythonScript=."
        )
    return world


def main() -> None:
    cli_args = parse_args()
    out_dir = Path(cli_args.out_dir)
    slender_fbx = Path(cli_args.slender_fbx)
    large_fbx = Path(cli_args.large_fbx)
    oa_path = cli_args.oa_path.rstrip("/")
    ca_path = cli_args.ca_path.rstrip("/")
    dest_root = cli_args.dest_root.rstrip("/") if cli_args.dest_root else oa_path.rsplit("/", 1)[0]
    test_bodies_dir = f"{dest_root}/TestBodies"
    test_outfits_dir = f"{dest_root}/TestOutfits"

    out_dir.mkdir(parents=True, exist_ok=True)
    if not slender_fbx.is_file():
        raise FileNotFoundError(f"Missing slender test body FBX: {slender_fbx}")
    if not large_fbx.is_file():
        raise FileNotFoundError(f"Missing large test body FBX: {large_fbx}")

    cloth_preset = cli_args.cloth_preset.strip()
    skel = unreal.load_asset(cli_args.mh_skel)
    oa_source = unreal.load_asset(oa_path)
    ca_source = unreal.load_asset(ca_path) if ca_path else None
    anim_seq = unreal.load_asset(cli_args.body_rom_anim) if cli_args.body_rom_anim else None

    required_assets: list[tuple[str, object]] = [
        (f"mh_skel={cli_args.mh_skel}", skel),
        (f"oa_source={oa_path}", oa_source),
    ]
    if cloth_preset:
        required_assets.append((f"ca_source={ca_path}", ca_source))
    missing_assets = [name for name, obj in required_assets if obj is None]
    if missing_assets:
        raise RuntimeError(f"Missing required assets for Gate 2 verification: {', '.join(missing_assets)}")

    df_sub = unreal.get_editor_subsystem(unreal.DataflowScriptingSubsystem)
    if df_sub is None:
        raise RuntimeError(
            "DataflowScriptingSubsystem is unavailable. Ensure Dataflow plugins are enabled and run with -ExecutePythonScript=."
        )

    agent_cls = getattr(unreal, "PhysicsDirectorAgentSubsystem", None) or getattr(
        unreal, "PhysicsPainterAgentSubsystem", None
    )
    if agent_cls is None:
        raise RuntimeError("Neither PhysicsDirectorAgentSubsystem nor PhysicsPainterAgentSubsystem is loaded")
    agent = unreal.get_editor_subsystem(agent_cls)
    if agent is None:
        raise RuntimeError(f"Failed to acquire editor subsystem {agent_cls.__name__}")

    # 1. Opt-in PhysicsDirector cloth re-segmentation + engine asset bake on ca_source & regenerate oa_source
    # (Read-only by default when --cloth-preset / GATE2_CLOTH_PRESET is empty so production assets are never mutated.)
    if cloth_preset:
        seg_count = agent.auto_segment_garment_cloth(ca_source, cloth_preset)
        log(f"PhysicsDirector auto_segment_garment_cloth('{cloth_preset}') -> {seg_count} regions")
        if hasattr(agent, "auto_prepare_engine_assets"):
            prep_res = agent.auto_prepare_engine_assets(ca_source)
            prep_ok = bool(_uget(prep_res, "success", "b_success", default=True))
            log(f"PhysicsDirector auto_prepare_engine_assets({ca_source.get_name()}) -> success={prep_ok}")
            if not prep_ok:
                raise RuntimeError(f"auto_prepare_engine_assets failed on {ca_source.get_path_name()}")
        unreal.EditorAssetLibrary.save_loaded_asset(ca_source)
        unreal.DataflowBlueprintLibrary.regenerate_asset_from_dataflow(oa_source)
        unreal.EditorAssetLibrary.save_loaded_asset(oa_source)
    else:
        log(
            f"Read-only verification mode (--cloth-preset not set): keeping {oa_source.get_name()} "
            f"and {ca_source.get_name() if ca_source else ca_path} untouched."
        )

    # 2. Import test bodies & resize OA onto both builds
    skin_mat = get_or_create_neutral_skin_material(dest_dir=test_bodies_dir)
    slender_body = import_test_body(
        skel, slender_fbx, "SKM_Test_SlenderFemale_CombinedSkelMesh", skin_mat, dest_dir=test_bodies_dir
    )
    large_body = import_test_body(
        skel, large_fbx, "SKM_Test_LargeFemale_CombinedSkelMesh", skin_mat, dest_dir=test_bodies_dir
    )

    oa_slender = resize_outfit_for_body(
        df_sub, oa_source, slender_body, f"{test_outfits_dir}/OA_Resized_SlenderFemale"
    )
    oa_large = resize_outfit_for_body(
        df_sub, oa_source, large_body, f"{test_outfits_dir}/OA_Resized_LargeFemale"
    )

    pa_slender = agent.auto_generate_cloth_and_groom_collider(slender_body)
    pa_large = agent.auto_generate_cloth_and_groom_collider(large_body)
    log(
        f"Colliders: Slender={pa_slender.get_path_name() if pa_slender else None}, "
        f"Large={pa_large.get_path_name() if pa_large else None}"
    )

    # 3. Open transient blank world for isolated D3D12 captures with guaranteed cleanup
    world = _open_transient_blank_world()
    eas = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)
    if eas is None:
        raise RuntimeError("EditorActorSubsystem is unavailable for Gate 2 scene setup.")

    lights: list[unreal.Actor] = []
    try:
        lights = setup_neutral_lookdev_lighting(world)
        res_slender = capture_4angles_for_build(
            agent,
            world,
            "slender_female",
            slender_body,
            oa_slender,
            pa_slender,
            anim_seq,
            face_mesh=None,
            out_dir=out_dir,
        )
        res_large = capture_4angles_for_build(
            agent,
            world,
            "large_female",
            large_body,
            oa_large,
            pa_large,
            anim_seq,
            face_mesh=None,
            out_dir=out_dir,
        )
    finally:
        for l_act in reversed(lights):
            try:
                eas.destroy_actor(l_act)
            except Exception:
                pass

    all_flags = list(res_slender.get("flags", [])) + list(res_large.get("flags", []))
    all_warnings = list(res_slender.get("warnings", [])) + list(res_large.get("warnings", []))
    overall_status = "FAIL" if all_flags else ("WARN" if all_warnings else "PASS")
    summary = {
        "status": overall_status,
        "flags": all_flags,
        "warnings": all_warnings,
        "slender_female": res_slender,
        "large_female": res_large,
    }
    report_path = out_dir / "gate2_multibuild_report.json"
    report_path.write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    log(f"Gate 2 complete (status={overall_status}, flags={len(all_flags)}) -> {report_path}")
    if cli_args.strict and overall_status == "FAIL":
        sys.exit(1)


if __name__ == "__main__":
    main()
