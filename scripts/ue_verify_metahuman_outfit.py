"""
GameAssetPipeline — UE 5.9 Multi-Build MetaHuman Outfit Resize & PhysicsPainter Gate 2 QA

Verifies a packaged resizable UChaosOutfitAsset (OA_<Slug>) across two distinct
MetaHuman body builds:
  1. Slender MetaHuman (Tina: SKM_MC_Tina_BodyMesh)
  2. Synthesized Larger-Build Female MetaHuman (SKM_Test_LargeFemale_CombinedSkelMesh)

Steps:
  - Imports SKM_Test_LargeFemale_CombinedSkelMesh.fbx
  - Resizes OA_<Slug> onto both builds via /ChaosOutfitAsset/ResizeOutfitTemplate
  - Runs PhysicsPainter (auto_generate_cloth_and_groom_collider + auto_segment_garment_cloth "Dress")
  - Spawns both actors with Body + UChaosClothComponent + BodyROM motion pose
  - Runs PhysicsPainter Data Optics (run_actor_multi_component_data_optics)
  - Captures 4-angle D3D12 GPU showcase screenshots (Front, Oblique, Overhead, Under-Hem)
    and stitches per-build QA contact sheets via PIL (or saves individual PNGs).

Run with:
  UnrealEditor-Cmd.exe "<Project>.uproject" -AllowCommandletRendering -NoSound -Unattended -NoSplash ^
      -DPCVars=Editor.AsyncTextureCompilation=0,r.TextureStreaming=0,r.Streaming.AllowFastForceResident=1 ^
      -run=pythonscript -script="...ue_verify_metahuman_outfit.py"
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import unreal

OUT_DIR = Path(r"c:\Users\Brian\Projects\GameAssetPipeline\output\medieval_tunic_dress\qa_gate2")
LARGE_FBX = Path(
    r"c:\Users\Brian\Projects\GameAssetPipeline\output\medieval_tunic_dress\ref\SKM_Test_LargeFemale_CombinedSkelMesh.fbx"
)
SLENDER_FBX = Path(
    r"c:\Users\Brian\Projects\GameAssetPipeline\output\medieval_tunic_dress\ref\SKM_Test_Tina_CombinedSkelMesh.fbx"
)

MH_SKEL_PATH = "/MetaHumanCharacter/Female/Medium/NormalWeight/Body/metahuman_base_skel.metahuman_base_skel"
OA_PATH = "/Game/Art/Wardrobe/MedievalTunicDress/OA_MedievalTunicDress"
CA_PATH = "/Game/Art/Wardrobe/MedievalTunicDress/Cloth/CA_MedievalTunicDress"
TINA_BODY_PATH = "/Game/Tina/Unpacked/TinaAssembled/Body/SKM_MC_Tina_BodyMesh"
TINA_FACE_PATH = "/Game/Tina/Unpacked/TinaAssembled/Face/SKM_MC_Tina_FaceMesh"
BODY_ROM_ANIM_PATH = "/MetaHumanCharacter/Optional/Animation/TemplateAnimations/Technical_Loops/BodyROM/mhc_body_rom_body"


def log(msg: str) -> None:
    unreal.log(f"[GATE2_MH] {msg}")


def get_or_create_neutral_skin_material() -> unreal.Material:
    dest_dir = "/Game/Art/Wardrobe/MedievalTunicDress/TestBodies"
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


def import_test_body(skel: unreal.Skeleton, fbx_path: Path, asset_name: str, skin_mat: unreal.Material) -> unreal.SkeletalMesh:
    dest_dir = "/Game/Art/Wardrobe/MedievalTunicDress/TestBodies"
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
    new_mats = []
    if not slots:
        new_mats.append(unreal.SkeletalMaterial(material_interface=skin_mat, material_slot_name="Body"))
    else:
        for sm in slots:
            new_mats.append(
                unreal.SkeletalMaterial(
                    material_interface=skin_mat,
                    material_slot_name=sm.get_editor_property("material_slot_name"),
                )
            )
    mesh.set_editor_property("materials", new_mats)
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
    spawned = []
    # Skylight (captured scene + high intensity for clean shadow fill)
    sky = eas.spawn_actor_from_class(
        unreal.SkyLight, unreal.Vector(0, 0, 300), unreal.Rotator(0, 0, 0)
    )
    sky.light_component.set_intensity(2.5)
    sky.light_component.set_editor_property("source_type", unreal.SkyLightSourceType.SLS_CAPTURED_SCENE)
    spawned.append(sky)

    # Key directional light (~32 deg off-axis from +Y front, soft penumbra)
    key = eas.spawn_actor_from_class(
        unreal.DirectionalLight, unreal.Vector(0, 0, 300), unreal.Rotator(-32, -125, 0)
    )
    key.light_component.set_intensity(3.0)
    key.light_component.set_editor_property("light_source_angle", 3.5)
    key.light_component.set_editor_property("contact_shadow_length", 0.0)
    spawned.append(key)

    # Fill directional light from opposite front-right (+Y/+X)
    fill = eas.spawn_actor_from_class(
        unreal.DirectionalLight, unreal.Vector(0, 0, 300), unreal.Rotator(-20, -60, 0)
    )
    fill.light_component.set_intensity(2.0)
    fill.light_component.set_cast_shadows(False)
    spawned.append(fill)

    # Balanced posterior 2-light setup so neutral_back is evenly sculpted without flat flashlight washout
    rim = eas.spawn_actor_from_class(
        unreal.DirectionalLight, unreal.Vector(0, 0, 300), unreal.Rotator(-28, 118, 0)
    )
    rim.light_component.set_intensity(2.3)
    rim.light_component.set_cast_shadows(False)
    spawned.append(rim)

    back_fill = eas.spawn_actor_from_class(
        unreal.DirectionalLight, unreal.Vector(0, 0, 300), unreal.Rotator(-18, 58, 0)
    )
    back_fill.light_component.set_intensity(1.4)
    back_fill.light_component.set_cast_shadows(False)
    spawned.append(back_fill)
    return spawned


def capture_4angles_for_build(
    agent: unreal.PhysicsPainterAgentSubsystem,
    world: unreal.World,
    label: str,
    body_mesh: unreal.SkeletalMesh,
    outfit_asset: unreal.ChaosOutfitAsset,
    phys_asset: unreal.PhysicsAsset,
    anim_seq: unreal.AnimSequenceBase | None,
    face_mesh: unreal.SkeletalMesh | None = None,
) -> dict:
    eas = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)
    actor = eas.spawn_actor_from_class(
        unreal.SkeletalMeshActor, unreal.Vector(0, 0, 0), unreal.Rotator(0, 0, 0)
    )
    body_comp = actor.skeletal_mesh_component
    body_comp.set_skinned_asset_and_update(body_mesh, False)
    body_comp.set_editor_property("cast_contact_shadow", False)
    if phys_asset:
        body_comp.set_physics_asset(phys_asset, True)

    sds = unreal.get_engine_subsystem(unreal.SubobjectDataSubsystem)

    def add_subobj(comp_class):
        handles = sds.k2_gather_subobject_data_for_instance(actor)
        parent_h = handles[1] if len(handles) > 1 else handles[0]
        params = unreal.AddNewSubobjectParams(parent_handle=parent_h, new_class=comp_class)
        new_h, fail_reason = sds.add_new_subobject(params)
        if str(fail_reason):
            raise RuntimeError(f"add_new_subobject({comp_class}) failed: {fail_reason}")
        comps = actor.get_components_by_class(comp_class)
        return comps[-1]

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

    # Apply PhysicsPainter runtime subsystem if available
    try:
        rt_sub = unreal.get_engine_subsystem(unreal.PhysicsPainterRuntimeSubsystem)
        if rt_sub:
            rt_sub.apply_physics_to_actor(actor)
    except Exception as exc:
        log(f"apply_physics_to_actor note: {exc}")

    build_dir = OUT_DIR / label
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

    # 2. Data Optics multi-component poke-through check
    optics_png = str(build_dir / f"{label}_multi_optics.png")
    optics_summary = ""
    try:
        optics_res = agent.run_actor_multi_component_data_optics(actor, 512, optics_png, True)
        optics_summary = str(optics_res)
        log(f"[{label}] Multi-component Data Optics: {optics_res}")
    except Exception as exc:
        optics_summary = f"ERROR: {exc}"
        log(f"[{label}] Multi-component Data Optics note: {exc}")

    # 3. Active motion pose (BodyROM mid-stride / arm swing, Oblique + Back)
    if anim_seq:
        body_comp.set_update_animation_in_editor(True)
        body_comp.set_animation_mode(unreal.AnimationMode.ANIMATION_SINGLE_NODE)
        body_comp.play_animation(anim_seq, False)
        body_comp.set_position(2.35, False)
        for tick_fn in ("tick_animation", "tick_pose", "refresh_bone_transforms"):
            if hasattr(body_comp, tick_fn):
                try:
                    if tick_fn == "tick_animation":
                        getattr(body_comp, tick_fn)(0.033, False)
                    elif tick_fn == "tick_pose":
                        getattr(body_comp, tick_fn)(0.033, False)
                    else:
                        getattr(body_comp, tick_fn)()
                except Exception:
                    pass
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

    eas.destroy_actor(actor)
    return {
        "label": label,
        "outfit_materials": mat_names,
        "multi_component_optics": optics_summary,
        "captures": saved_pngs,
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    skel = unreal.load_asset(MH_SKEL_PATH)
    oa_source = unreal.load_asset(OA_PATH)
    ca_source = unreal.load_asset(CA_PATH)
    tina_body = unreal.load_asset(TINA_BODY_PATH)
    tina_face = unreal.load_asset(TINA_FACE_PATH)
    anim_seq = unreal.load_asset(BODY_ROM_ANIM_PATH)

    if not all([skel, oa_source, ca_source, tina_body]):
        raise RuntimeError("Missing required assets for Gate 2 verification")

    skin_mat = get_or_create_neutral_skin_material()
    slender_body = import_test_body(skel, SLENDER_FBX, "SKM_Test_SlenderFemale_CombinedSkelMesh", skin_mat)
    large_body = import_test_body(skel, LARGE_FBX, "SKM_Test_LargeFemale_CombinedSkelMesh", skin_mat)

    df_sub = unreal.get_editor_subsystem(unreal.DataflowScriptingSubsystem)
    oa_slender = resize_outfit_for_body(
        df_sub, oa_source, slender_body, "/Game/Art/Wardrobe/MedievalTunicDress/TestOutfits/OA_Resized_SlenderFemale"
    )
    oa_large = resize_outfit_for_body(
        df_sub, oa_source, large_body, "/Game/Art/Wardrobe/MedievalTunicDress/TestOutfits/OA_Resized_LargeFemale"
    )

    agent = unreal.get_editor_subsystem(unreal.PhysicsPainterAgentSubsystem)

    # PhysicsPainter: segment Dress Chaos Cloth + generate FKSphylElem body colliders for both builds
    try:
        seg_count = agent.auto_segment_garment_cloth(ca_source, "Dress")
        log(f"PhysicsPainter auto_segment_garment_cloth('Dress') -> {seg_count} regions")
    except Exception as exc:
        log(f"auto_segment_garment_cloth note: {exc}")

    pa_slender = agent.auto_generate_cloth_and_groom_collider(slender_body)
    pa_large = agent.auto_generate_cloth_and_groom_collider(large_body)
    log(f"Colliders: Slender={pa_slender.get_path_name() if pa_slender else None}, Large={pa_large.get_path_name() if pa_large else None}")

    # Create transient non-saved empty world for isolated D3D12 captures (0 duplicate-level asset errors!)
    les = unreal.get_editor_subsystem(unreal.LevelEditorSubsystem)
    les.new_level_from_template("/Game/Art/Wardrobe/MedievalTunicDress/_TmpCaptureMap", "/Engine/Maps/Templates/OpenWorld") if False else None
    lvl_path = "/Game/Art/Wardrobe/MedievalTunicDress/TestLevel_Gate2"
    if unreal.EditorAssetLibrary.does_asset_exist(lvl_path):
        les.load_level(lvl_path)
    else:
        les.new_level(lvl_path)
    ues = unreal.get_editor_subsystem(unreal.UnrealEditorSubsystem)
    world = ues.get_editor_world()
    eas = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)
    for existing_act in list(eas.get_all_level_actors()):
        if isinstance(existing_act, (unreal.SkeletalMeshActor, unreal.DirectionalLight, unreal.SkyLight)):
            eas.destroy_actor(existing_act)
    lights = setup_neutral_lookdev_lighting(world)

    res_slender = capture_4angles_for_build(
        agent, world, "slender_female", slender_body, oa_slender, pa_slender, anim_seq, face_mesh=None
    )
    res_large = capture_4angles_for_build(
        agent, world, "large_female", large_body, oa_large, pa_large, anim_seq, face_mesh=None
    )

    for l in lights:
        eas.destroy_actor(l)

    summary = {"slender_female": res_slender, "large_female": res_large}
    (OUT_DIR / "gate2_multibuild_report.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    log(f"Gate 2 complete -> {OUT_DIR / 'gate2_multibuild_report.json'}")


main()
