"""
GameAssetPipeline — Reusable UE 5.9 MetaHuman Option B Outfit Packager

Imports a Blender-prepped Render + Sim SkeletalMesh pair and PBR textures, builds
a dual-wired (Substrate + Classic) TwoSided material, creates:
  1. USkeletalMesh (Render + Sim) bound to metahuman_base_skel
  2. UChaosClothAsset (CA_<Slug>) via DF_SkeletalMeshClothTemplate
  3. Resizable UChaosOutfitAsset (OA_<Slug>) via MakeResizableOutfitTemplate
  4. UMetaHumanWardrobeItem (WI_<Slug>) with MetaHumanOutfitPipeline
  5. Verifies with unreal.VerifyMetaHumanOutfitClothing

Usage (headless UnrealEditor-Cmd.exe):
  UnrealEditor-Cmd.exe "<Project>.uproject" -AllowCommandletRendering -NoSound -Unattended -NoSplash ^
      -ExecutePythonScript="...ue_package_metahuman_outfit.py"

Optional env / CLI overrides:
  OUTFIT_PREPPED_DIR / --prepped-dir
  OUTFIT_SLUG / --slug
  OUTFIT_DEST_ROOT / --dest-root
  OUTFIT_CLOTH_PRESET / --cloth-preset (default: Dress)
  MH_SKEL_PATH / --mh-skel
  MH_REF_FULLBODY_PATH / --mh-ref-fullbody
  MH_REF_PHYS_PATH / --mh-ref-phys
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import unreal

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PREPPED_DIR = REPO_ROOT / "output" / "medieval_tunic_dress" / "prepped"
DEFAULT_SLUG = "MedievalTunicDress"
DEFAULT_DEST_ROOT = "/Game/Art/Wardrobe/MedievalTunicDress"
DEFAULT_CLOTH_PRESET = "Dress"

DEFAULT_MH_SKEL_PATH = "/MetaHumanCharacter/Female/Medium/NormalWeight/Body/metahuman_base_skel.metahuman_base_skel"
DEFAULT_MH_REF_FULLBODY_PATH = "/Game/Fab/MetaHuman_Casual_Shorts_01/OA_ARCJ_SHORTS/BINDING/NewMetaHumanCharacter_FullBody"
DEFAULT_MH_REF_PHYS_PATH = "/MetaHumanCharacter/Body/IdentityTemplate/PHYS_Body.PHYS_Body"

# Backwards-compatible module constants
MH_SKEL_PATH = DEFAULT_MH_SKEL_PATH
MH_REF_FULLBODY_PATH = DEFAULT_MH_REF_FULLBODY_PATH
MH_REF_PHYS_PATH = DEFAULT_MH_REF_PHYS_PATH


def log(msg: str) -> None:
    unreal.log(f"[MH_OUTFIT] {msg}")


def import_skm(fbx_path: Path, dest_path: str, asset_name: str, skel: unreal.Skeleton) -> unreal.SkeletalMesh:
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
    task.destination_path = dest_path
    task.destination_name = asset_name
    task.replace_existing = True
    task.automated = True
    task.save = True
    task.options = opt

    unreal.AssetToolsHelpers.get_asset_tools().import_asset_tasks([task])
    mesh = unreal.load_asset(f"{dest_path}/{asset_name}")
    if not mesh or not isinstance(mesh, unreal.SkeletalMesh):
        raise RuntimeError(f"Failed to import SkeletalMesh {dest_path}/{asset_name} from {fbx_path}")

    # Disable Nanite on garment SkeletalMesh so cloth/skinning & morphs stay crisp
    try:
        ns = mesh.get_editor_property("nanite_settings")
        ns.enabled = False
        mesh.set_editor_property("nanite_settings", ns)
    except Exception:
        pass
    unreal.EditorAssetLibrary.save_loaded_asset(mesh)
    log(f"Imported SKM {mesh.get_path_name()}")
    return mesh


def import_texture(png_path: Path, dest_path: str, asset_name: str, *, srgb: bool, compression: unreal.TextureCompressionSettings, flip_green: bool = False) -> unreal.Texture2D:
    task = unreal.AssetImportTask()
    task.filename = str(png_path)
    task.destination_path = dest_path
    task.destination_name = asset_name
    task.replace_existing = True
    task.automated = True
    task.save = True
    unreal.AssetToolsHelpers.get_asset_tools().import_asset_tasks([task])
    tex = unreal.load_asset(f"{dest_path}/{asset_name}")
    if not tex or not isinstance(tex, unreal.Texture2D):
        raise RuntimeError(f"Failed to import Texture2D {dest_path}/{asset_name}")
    tex.set_editor_property("srgb", srgb)
    tex.set_editor_property("compression_settings", compression)
    if flip_green:
        tex.set_editor_property("flip_green_channel", True)
    unreal.EditorAssetLibrary.save_loaded_asset(tex)
    log(f"Imported Texture {tex.get_path_name()} (sRGB={srgb}, flip_green={flip_green})")
    return tex


def create_dual_wired_cloth_material(
    dest_path: str,
    mat_name: str,
    t_bc: unreal.Texture2D,
    t_orm: unreal.Texture2D,
    t_n: unreal.Texture2D,
) -> unreal.Material:
    full_path = f"{dest_path}/{mat_name}"
    if unreal.EditorAssetLibrary.does_asset_exist(full_path):
        unreal.EditorAssetLibrary.delete_asset(full_path)

    mat = unreal.AssetToolsHelpers.get_asset_tools().create_asset(
        mat_name, dest_path, unreal.Material, unreal.MaterialFactoryNew()
    )
    mat.set_editor_property("two_sided", True)
    MEL = unreal.MaterialEditingLibrary
    for usage_flag in (
        unreal.MaterialUsage.MATUSAGE_SKELETAL_MESH,
        unreal.MaterialUsage.MATUSAGE_CLOTHING,
        unreal.MaterialUsage.MATUSAGE_MORPH_TARGETS,
    ):
        try:
            MEL.set_base_material_usage(mat, usage_flag, True)
        except Exception:
            pass

    s_bc = MEL.create_material_expression(mat, unreal.MaterialExpressionTextureSample, -420, -240)
    s_bc.texture = t_bc
    s_bc.sampler_type = unreal.MaterialSamplerType.SAMPLERTYPE_COLOR

    s_orm = MEL.create_material_expression(mat, unreal.MaterialExpressionTextureSample, -420, 40)
    s_orm.texture = t_orm
    s_orm.sampler_type = unreal.MaterialSamplerType.SAMPLERTYPE_MASKS

    s_n = MEL.create_material_expression(mat, unreal.MaterialExpressionTextureSample, -420, 320)
    s_n.texture = t_n
    s_n.sampler_type = unreal.MaterialSamplerType.SAMPLERTYPE_NORMAL

    c_spec = MEL.create_material_expression(mat, unreal.MaterialExpressionConstant, -420, 180)
    # Matte woven peasant wool: Specular <= 0.025 keeps F0 = 0.002 << 0.02 (and UE5 EnvBRDF F90 = 4*Spec <= 0.10),
    # eliminating 85-90 deg grazing-angle chrome Fresnel glare under Lumen Hardware Ray-Traced reflections!
    c_spec.set_editor_property("r", 0.025)

    def _connect_prop(from_expr, from_pin: str, prop) -> None:
        if not MEL.connect_material_property(from_expr, from_pin, prop):
            raise RuntimeError(
                f"MEL.connect_material_property failed on {mat_name}: "
                f"{from_expr.get_name()}.{from_pin or '<default>'} -> {prop}"
            )

    def _connect_expr(from_expr, from_pin: str, to_expr, to_pin: str) -> None:
        if not MEL.connect_material_expressions(from_expr, from_pin, to_expr, to_pin):
            raise RuntimeError(
                f"MEL.connect_material_expressions failed on {mat_name}: "
                f"{from_expr.get_name()}.{from_pin or '<default>'} -> {to_expr.get_name()}.{to_pin or '<default>'}"
            )

    use_substrate = unreal.SystemLibrary.get_console_variable_int_value("r.Substrate") != 0
    if not use_substrate:
        _connect_prop(s_bc, "RGB", unreal.MaterialProperty.MP_BASE_COLOR)
        _connect_prop(s_orm, "B", unreal.MaterialProperty.MP_METALLIC)
        _connect_prop(c_spec, "", unreal.MaterialProperty.MP_SPECULAR)
        _connect_prop(s_orm, "G", unreal.MaterialProperty.MP_ROUGHNESS)
        _connect_prop(s_orm, "R", unreal.MaterialProperty.MP_AMBIENT_OCCLUSION)
        _connect_prop(s_n, "RGB", unreal.MaterialProperty.MP_NORMAL)
    else:
        ssm = MEL.create_material_expression(mat, unreal.MaterialExpressionSubstrateShadingModels, -120, -80)
        _connect_expr(s_bc, "RGB", ssm, "BaseColor")
        _connect_expr(s_orm, "B", ssm, "Metallic")
        _connect_expr(c_spec, "", ssm, "Specular")
        _connect_expr(s_orm, "G", ssm, "Roughness")
        _connect_expr(s_n, "RGB", ssm, "Normal")
        _connect_prop(ssm, "", unreal.MaterialProperty.MP_FRONT_MATERIAL)
        _connect_prop(s_orm, "R", unreal.MaterialProperty.MP_AMBIENT_OCCLUSION)
        log("Substrate MP_FRONT_MATERIAL connected: True")

    compile_errors: list[str] = []
    try:
        raw_errors = MEL.recompile_material(mat)
        compile_errors = [str(e) for e in (raw_errors or []) if str(e).strip()]
    except Exception as exc:
        unreal.log_warning(
            f"[MH_OUTFIT] MEL.recompile_material({mat.get_name()}) skipped (likely -NullRHI / !CanEverRender): {exc}. "
            "Re-run with -AllowCommandletRendering -ExecutePythonScript= to compile shaders headlessly."
        )
    if compile_errors:
        raise RuntimeError(
            f"MEL.recompile_material({mat.get_name()}) failed with {len(compile_errors)} error(s): "
            + "; ".join(compile_errors)
        )
    unreal.EditorAssetLibrary.save_loaded_asset(mat)
    log(f"Created Material {mat.get_path_name()}")
    return mat


def assign_material_to_skm(mesh: unreal.SkeletalMesh, mat: unreal.Material) -> None:
    mats = list(mesh.get_editor_property("materials"))
    if not mats:
        mats = [unreal.SkeletalMaterial(material_interface=mat, material_slot_name="Garment")]
    else:
        for smat in mats:
            smat.set_editor_property("material_interface", mat)
    mesh.set_editor_property("materials", mats)
    unreal.EditorAssetLibrary.save_loaded_asset(mesh)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="UE 5.9 MetaHuman Option B Outfit Packager")
    ap.add_argument(
        "--prepped-dir",
        default=os.environ.get("OUTFIT_PREPPED_DIR", str(DEFAULT_PREPPED_DIR)),
        help="Directory containing Blender-prepped SKM/texture files (env: OUTFIT_PREPPED_DIR).",
    )
    ap.add_argument(
        "--slug",
        default=os.environ.get("OUTFIT_SLUG", DEFAULT_SLUG),
        help="Outfit asset slug (env: OUTFIT_SLUG).",
    )
    ap.add_argument(
        "--dest-root",
        default=os.environ.get("OUTFIT_DEST_ROOT", DEFAULT_DEST_ROOT),
        help="UE destination content folder (env: OUTFIT_DEST_ROOT).",
    )
    ap.add_argument(
        "--cloth-preset",
        default=os.environ.get("OUTFIT_CLOTH_PRESET", DEFAULT_CLOTH_PRESET),
        help="PhysicsDirector garment cloth segmentation preset (env: OUTFIT_CLOTH_PRESET).",
    )
    ap.add_argument(
        "--mh-skel",
        default=os.environ.get("MH_SKEL_PATH", DEFAULT_MH_SKEL_PATH),
        help="MetaHuman base USkeleton path (env: MH_SKEL_PATH).",
    )
    ap.add_argument(
        "--mh-ref-fullbody",
        default=os.environ.get("MH_REF_FULLBODY_PATH")
        or os.environ.get("MH_FULLBODY_ASSET")
        or DEFAULT_MH_REF_FULLBODY_PATH,
        help="MetaHuman combined Body+Head reference SkeletalMesh path (env: MH_REF_FULLBODY_PATH / MH_FULLBODY_ASSET).",
    )
    ap.add_argument(
        "--mh-ref-phys",
        default=os.environ.get("MH_REF_PHYS_PATH", DEFAULT_MH_REF_PHYS_PATH),
        help="MetaHuman reference UPhysicsAsset path (env: MH_REF_PHYS_PATH).",
    )
    ap.add_argument(
        "--force-refresh-ref",
        action="store_true",
        help="Fail immediately if --mh-ref-fullbody is missing instead of keeping an existing SKM_MH_Ref_CombinedSkelMesh.",
    )
    args, _ = ap.parse_known_args(sys.argv[1:])
    return args


def main() -> None:
    args = parse_args()
    prepped_dir = Path(args.prepped_dir)
    slug = args.slug
    dest_root = args.dest_root.rstrip("/")
    cloth_preset = args.cloth_preset
    mh_skel_path = args.mh_skel
    mh_ref_fullbody_path = args.mh_ref_fullbody
    mh_ref_phys_path = args.mh_ref_phys

    skel = unreal.load_asset(mh_skel_path)
    if not skel:
        raise RuntimeError(f"Missing MetaHuman skeleton: {mh_skel_path}")

    meshes_dir = f"{dest_root}/Meshes"
    tex_dir = f"{dest_root}/Textures"
    mat_dir = f"{dest_root}/Materials"
    cloth_dir = f"{dest_root}/Cloth"
    binding_dir = f"{dest_root}/BINDING"

    render_skm = import_skm(prepped_dir / f"SKM_{slug}.fbx", meshes_dir, f"SKM_{slug}", skel)
    sim_skm = import_skm(prepped_dir / f"SKM_{slug}_Sim.fbx", meshes_dir, f"SKM_{slug}_Sim", skel)

    t_bc = import_texture(
        prepped_dir / f"T_{slug}_BC.png",
        tex_dir,
        f"T_{slug}_BC",
        srgb=True,
        compression=unreal.TextureCompressionSettings.TC_DEFAULT,
    )
    t_orm = import_texture(
        prepped_dir / f"T_{slug}_ORM.png",
        tex_dir,
        f"T_{slug}_ORM",
        srgb=False,
        compression=unreal.TextureCompressionSettings.TC_MASKS,
    )
    t_n = import_texture(
        prepped_dir / f"T_{slug}_N.png",
        tex_dir,
        f"T_{slug}_N",
        srgb=False,
        compression=unreal.TextureCompressionSettings.TC_NORMALMAP,
        flip_green=True,
    )

    mat = create_dual_wired_cloth_material(mat_dir, f"M_{slug}", t_bc, t_orm, t_n)
    assign_material_to_skm(render_skm, mat)
    assign_material_to_skm(sim_skm, mat)

    # Duplicate/refresh reference combined body mesh (name ending in CombinedSkelMesh per Epic verifier 2007)
    ref_body_path = f"{binding_dir}/SKM_MH_Ref_CombinedSkelMesh"
    src_norm = mh_ref_fullbody_path.split(".")[0].rstrip("/")
    dst_norm = ref_body_path.split(".")[0].rstrip("/")
    if src_norm != dst_norm:
        src_exists = unreal.EditorAssetLibrary.does_asset_exist(mh_ref_fullbody_path)
        if not src_exists:
            if args.force_refresh_ref or not unreal.EditorAssetLibrary.does_asset_exist(ref_body_path):
                raise RuntimeError(
                    f"Source reference body '{mh_ref_fullbody_path}' does not exist; "
                    "pass --mh-ref-fullbody or set MH_REF_FULLBODY_PATH / MH_FULLBODY_ASSET."
                )
            unreal.log_warning(
                f"[MH_OUTFIT] Source reference body '{mh_ref_fullbody_path}' not found; "
                f"retaining existing {ref_body_path}."
            )
        else:
            if unreal.EditorAssetLibrary.does_asset_exist(ref_body_path):
                if not unreal.EditorAssetLibrary.delete_asset(ref_body_path):
                    raise RuntimeError(
                        f"Failed to delete stale reference body {ref_body_path} before refreshing from '{mh_ref_fullbody_path}'"
                    )
            if not unreal.EditorAssetLibrary.duplicate_asset(mh_ref_fullbody_path, ref_body_path):
                raise RuntimeError(
                    f"Failed to duplicate reference body '{mh_ref_fullbody_path}' to {ref_body_path}"
                )
    ref_body = unreal.load_asset(ref_body_path)
    if not ref_body:
        raise RuntimeError(
            f"Failed to load reference body '{mh_ref_fullbody_path}' at {ref_body_path}"
        )
    log(f"Reference CombinedSkelMesh: {ref_body.get_path_name()}")

    df_sub = unreal.get_editor_subsystem(unreal.DataflowScriptingSubsystem)
    if df_sub is None:
        raise RuntimeError(
            "DataflowScriptingSubsystem is unavailable (returned None). Ensure Dataflow / ChaosClothAssetEditor "
            "plugins are enabled and run via -AllowCommandletRendering -ExecutePythonScript= (not -run=pythonscript)."
        )

    # Create ChaosClothAsset (CA_<Slug>)
    ca_path = f"{cloth_dir}/CA_{slug}"
    if unreal.EditorAssetLibrary.does_asset_exist(ca_path):
        ca_asset = unreal.load_asset(ca_path)
    else:
        ca_asset = df_sub.create_asset_with_dataflow(
            unreal.ChaosClothAsset,
            ca_path,
            "/ChaosClothAsset/DF_SkeletalMeshClothTemplate.DF_SkeletalMeshClothTemplate",
        )
    if not ca_asset:
        raise RuntimeError(f"Failed to create or load ChaosClothAsset at {ca_path}")
    ca_df = df_sub.get_dataflow_from_asset(ca_asset)
    if not ca_df:
        raise RuntimeError(f"Failed to retrieve Dataflow graph from {ca_asset.get_path_name()}")
    df_sub.set_node_properties(ca_df, "SkeletalMesh_RENDER", {"SkeletalMesh": render_skm.get_path_name()})
    df_sub.set_node_properties(ca_df, "SkeletalMesh_SIM", {"SkeletalMesh": sim_skm.get_path_name()})
    phys_ref = unreal.load_asset(mh_ref_phys_path)
    if phys_ref:
        df_sub.set_node_properties(ca_df, "SetPhysicsAsset", {"PhysicsAsset": phys_ref.get_path_name()})
    unreal.DataflowBlueprintLibrary.regenerate_asset_from_dataflow(ca_asset)

    # Apply PhysicsDirector garment cloth region segmentation + engine asset baking (MaxDistance / BendingStiffness
    # weight maps + AssetUserData) BEFORE building OA_<Slug> so resized outfits inherit baked cloth weights!
    agent_cls = getattr(unreal, "PhysicsDirectorAgentSubsystem", None) or getattr(
        unreal, "PhysicsPainterAgentSubsystem", None
    )
    pp_agent = unreal.get_editor_subsystem(agent_cls) if agent_cls is not None else None
    if pp_agent is None:
        unreal.log_warning(
            "[MH_OUTFIT] Neither PhysicsDirectorAgentSubsystem nor PhysicsPainterAgentSubsystem is loaded; "
            f"{ca_asset.get_name()} will not have automated PhysicsDirector cloth weights baked."
        )
    else:
        try:
            regions = pp_agent.auto_segment_garment_cloth(ca_asset, cloth_preset)
            log(
                f"PhysicsDirector auto_segment_garment_cloth('{cloth_preset}') -> "
                f"{regions} regions on {ca_asset.get_name()}"
            )
            if int(regions) <= 0:
                unreal.log_warning(
                    f"[MH_OUTFIT] auto_segment_garment_cloth('{cloth_preset}') returned {regions} regions on {ca_asset.get_name()}"
                )
            if hasattr(pp_agent, "auto_prepare_engine_assets"):
                prep_res = pp_agent.auto_prepare_engine_assets(ca_asset)
                prep_ok = bool(getattr(prep_res, "success", getattr(prep_res, "b_success", True)))
                configured_cloth = int(getattr(prep_res, "configured_clothing_assets", 0))
                log(
                    f"PhysicsDirector auto_prepare_engine_assets({ca_asset.get_name()}) -> "
                    f"success={prep_ok}, configured_clothing_assets={configured_cloth}"
                )
                if not prep_ok:
                    raise RuntimeError(
                        f"auto_prepare_engine_assets returned success=False on {ca_asset.get_path_name()}"
                    )
        except Exception as exc:
            unreal.log_error(
                f"[MH_OUTFIT] PhysicsDirector cloth segmentation/bake failed on {ca_asset.get_path_name()}: {exc}"
            )
            raise RuntimeError(
                f"PhysicsDirector cloth preparation failed on {ca_asset.get_path_name()}: {exc}"
            ) from exc

    unreal.EditorAssetLibrary.save_loaded_asset(ca_asset)
    log(f"Created & regenerated ChaosClothAsset: {ca_asset.get_path_name()}")

    # Create Resizable ChaosOutfitAsset (OA_<Slug>)
    oa_path = f"{dest_root}/OA_{slug}"
    if unreal.EditorAssetLibrary.does_asset_exist(oa_path):
        oa_asset = unreal.load_asset(oa_path)
    else:
        oa_asset = df_sub.create_asset_with_dataflow(
            unreal.ChaosOutfitAsset,
            oa_path,
            "/ChaosOutfitAsset/MakeResizableOutfitTemplate.MakeResizableOutfitTemplate",
        )
    if not oa_asset:
        raise RuntimeError(f"Failed to create or load ChaosOutfitAsset at {oa_path}")
    sized_val = (
        f'((SourceAsset="{ca_asset.get_path_name()}",'
        f'SourceBodyParts=("{ref_body.get_path_name()}")))'
    )
    df_sub.set_variable_override(oa_asset, "SizedOutfitSource", sized_val)
    unreal.DataflowBlueprintLibrary.regenerate_asset_from_dataflow(oa_asset)
    unreal.EditorAssetLibrary.save_loaded_asset(oa_asset)
    log(f"Created & regenerated ChaosOutfitAsset: {oa_asset.get_path_name()}")

    # Create MetaHumanWardrobeItem (WI_<Slug>)
    wi_path = f"{dest_root}/WI_{slug}"
    if unreal.EditorAssetLibrary.does_asset_exist(wi_path):
        wi_asset = unreal.load_asset(wi_path)
    else:
        wi_asset = unreal.AssetToolsHelpers.get_asset_tools().create_asset(
            f"WI_{slug}", dest_root, unreal.MetaHumanWardrobeItem, unreal.MetaHumanWardrobeItemFactory()
        )
    if not wi_asset:
        raise RuntimeError(f"Failed to create or load MetaHumanWardrobeItem at {wi_path}")
    wi_asset.set_pipeline_from_class(unreal.MetaHumanOutfitPipeline)
    pa_ref = wi_asset.get_editor_property("principal_asset")
    oa_full = f"{oa_path}.OA_{slug}"
    pa_ref.import_text(f'(Asset="{oa_full}",AssetIdentifier="{oa_full}")')
    wi_asset.set_editor_property("principal_asset", pa_ref)
    unreal.EditorAssetLibrary.save_loaded_asset(wi_asset)
    log(f"Created MetaHumanWardrobeItem: {wi_asset.get_path_name()}")

    # Verify with Epic's VerifyMetaHumanOutfitClothing (UE 5.9 UMetaHumanAssetReport API)
    report = unreal.MetaHumanAssetReport()
    opts = unreal.MetaHumanVerificationOptions()
    opts.verify_packaging_rules = True
    verifier = unreal.VerifyMetaHumanOutfitClothing()
    verifier.verify(oa_asset, report, opts)

    op_result = report.get_report_result()
    has_warnings = bool(report.has_warnings())
    raw_report = report.generate_raw_report() if hasattr(report, "generate_raw_report") else str(report)
    json_report = report.generate_json_report() if hasattr(report, "generate_json_report") else ""

    log(f"VerifyMetaHumanOutfitClothing result={op_result}, has_warnings={has_warnings}")
    if raw_report:
        log(f"VerifyMetaHumanOutfitClothing raw report:\n{raw_report}")
    elif json_report:
        log(f"VerifyMetaHumanOutfitClothing JSON report:\n{json_report}")

    if op_result != unreal.MetaHumanOperationResult.SUCCESS:
        unreal.log_error(
            f"[MH_OUTFIT] VerifyMetaHumanOutfitClothing FAILED (result={op_result}) for {oa_asset.get_path_name()}:\n"
            f"{raw_report or json_report}"
        )
        raise RuntimeError(
            f"VerifyMetaHumanOutfitClothing failed for {oa_asset.get_path_name()} (result={op_result})"
        )


if __name__ == "__main__":
    main()
