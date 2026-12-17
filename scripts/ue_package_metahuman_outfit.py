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
  UnrealEditor-Cmd.exe "<Project>.uproject" -NullRHI -NoSound -Unattended -NoSplash ^
      -run=pythonscript -script="...ue_package_metahuman_outfit.py"
"""

from __future__ import annotations

import os
from pathlib import Path

import unreal

DEFAULT_PREPPED_DIR = Path(
    r"c:\Users\Brian\Projects\GameAssetPipeline\output\medieval_tunic_dress\prepped"
)
DEFAULT_SLUG = "MedievalTunicDress"
DEFAULT_DEST_ROOT = "/Game/Art/Wardrobe/MedievalTunicDress"

MH_SKEL_PATH = "/MetaHumanCharacter/Female/Medium/NormalWeight/Body/metahuman_base_skel.metahuman_base_skel"
MH_REF_FULLBODY_PATH = "/Game/Fab/MetaHuman_Casual_Shorts_01/OA_ARCJ_SHORTS/BINDING/NewMetaHumanCharacter_FullBody"
MH_REF_PHYS_PATH = "/MetaHumanCharacter/Body/IdentityTemplate/PHYS_Body.PHYS_Body"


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
    opt.skeletal_mesh_import_data.import_mesh_lo_ds = False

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
    mat.set_editor_property("used_with_skeletal_mesh", True)
    for usage_prop in ("used_with_clothing", "used_with_chaos_cloth"):
        try:
            mat.set_editor_property(usage_prop, True)
        except Exception:
            pass

    MEL = unreal.MaterialEditingLibrary

    s_bc = MEL.create_material_expression(mat, unreal.MaterialExpressionTextureSample, -420, -240)
    s_bc.texture = t_bc
    s_bc.sampler_type = unreal.MaterialSamplerType.SAMPLERTYPE_COLOR

    s_orm = MEL.create_material_expression(mat, unreal.MaterialExpressionTextureSample, -420, 40)
    s_orm.texture = t_orm
    s_orm.sampler_type = unreal.MaterialSamplerType.SAMPLERTYPE_MASKS

    s_n = MEL.create_material_expression(mat, unreal.MaterialExpressionTextureSample, -420, 320)
    s_n.texture = t_n
    s_n.sampler_type = unreal.MaterialSamplerType.SAMPLERTYPE_NORMAL

    # Classic root pins (works when r.Substrate=0)
    MEL.connect_material_property(s_bc, "RGB", unreal.MaterialProperty.MP_BASE_COLOR)
    MEL.connect_material_property(s_orm, "B", unreal.MaterialProperty.MP_METALLIC)
    MEL.connect_material_property(s_orm, "G", unreal.MaterialProperty.MP_ROUGHNESS)
    MEL.connect_material_property(s_orm, "R", unreal.MaterialProperty.MP_AMBIENT_OCCLUSION)
    MEL.connect_material_property(s_n, "RGB", unreal.MaterialProperty.MP_NORMAL)

    # Substrate MP_FRONT_MATERIAL wiring (works when r.Substrate=1 in UE 5.9)
    try:
        slab = MEL.create_material_expression(mat, unreal.MaterialExpressionSubstrateSlabBSDF, -120, -80)
        MEL.connect_material_expressions(s_bc, "RGB", slab, "DiffuseAlbedo")
        MEL.connect_material_expressions(s_orm, "G", slab, "Roughness")
        # Substrate F0/Metalness or Fuzz; wire Metallic -> F0/Specular? Let's check pins safely
        for pin_name in ("F0", "Metalness", "Metallic"):
            try:
                MEL.connect_material_expressions(s_orm, "B", slab, pin_name)
                break
            except Exception:
                pass
        MEL.connect_material_expressions(s_n, "RGB", slab, "Normal")
        MEL.connect_material_property(slab, "BSDF", unreal.MaterialProperty.MP_FRONT_MATERIAL)
    except Exception as exc:
        log(f"Substrate wiring fallback note: {exc}")

    MEL.recompile_material(mat)
    unreal.EditorAssetLibrary.save_loaded_asset(mat)
    log(f"Created Material {mat.get_path_name()}")
    return mat


def assign_material_to_skm(mesh: unreal.SkeletalMesh, mat: unreal.Material) -> None:
    mats = list(mesh.get_editor_property("materials"))
    new_mats = []
    if not mats:
        new_mats.append(unreal.SkeletalMaterial(material_interface=mat, material_slot_name="Garment"))
    else:
        for smat in mats:
            smat_copy = unreal.SkeletalMaterial(
                material_interface=mat,
                material_slot_name=smat.get_editor_property("material_slot_name"),
            )
            new_mats.append(smat_copy)
    mesh.set_editor_property("materials", new_mats)
    unreal.EditorAssetLibrary.save_loaded_asset(mesh)


def main() -> None:
    prepped_dir = Path(os.environ.get("OUTFIT_PREPPED_DIR", str(DEFAULT_PREPPED_DIR)))
    slug = os.environ.get("OUTFIT_SLUG", DEFAULT_SLUG)
    dest_root = os.environ.get("OUTFIT_DEST_ROOT", DEFAULT_DEST_ROOT).rstrip("/")

    skel = unreal.load_asset(MH_SKEL_PATH)
    if not skel:
        raise RuntimeError(f"Missing MetaHuman skeleton: {MH_SKEL_PATH}")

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

    # Duplicate reference combined body mesh (name ending in CombinedSkelMesh per Epic verifier 2007)
    ref_body_path = f"{binding_dir}/SKM_MH_Ref_CombinedSkelMesh"
    if not unreal.EditorAssetLibrary.does_asset_exist(ref_body_path):
        unreal.EditorAssetLibrary.duplicate_asset(MH_REF_FULLBODY_PATH, ref_body_path)
    ref_body = unreal.load_asset(ref_body_path)
    if not ref_body:
        raise RuntimeError(f"Failed to duplicate reference body to {ref_body_path}")
    log(f"Reference CombinedSkelMesh: {ref_body.get_path_name()}")

    df_sub = unreal.get_editor_subsystem(unreal.DataflowScriptingSubsystem)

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
    ca_df = df_sub.get_dataflow_from_asset(ca_asset)
    df_sub.set_node_properties(ca_df, "SkeletalMesh_RENDER", {"SkeletalMesh": render_skm.get_path_name()})
    df_sub.set_node_properties(ca_df, "SkeletalMesh_SIM", {"SkeletalMesh": sim_skm.get_path_name()})
    phys_ref = unreal.load_asset(MH_REF_PHYS_PATH)
    if phys_ref:
        df_sub.set_node_properties(ca_df, "SetPhysicsAsset", {"PhysicsAsset": phys_ref.get_path_name()})
    unreal.DataflowBlueprintLibrary.regenerate_asset_from_dataflow(ca_asset)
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
    wi_asset.set_pipeline_from_class(unreal.MetaHumanOutfitPipeline)
    pa_ref = wi_asset.get_editor_property("principal_asset")
    oa_full = f"{oa_path}.OA_{slug}"
    pa_ref.import_text(f'(Asset="{oa_full}",AssetIdentifier="{oa_full}")')
    wi_asset.set_editor_property("principal_asset", pa_ref)
    unreal.EditorAssetLibrary.save_loaded_asset(wi_asset)
    log(f"Created MetaHumanWardrobeItem: {wi_asset.get_path_name()}")

    # Verify with Epic's VerifyMetaHumanOutfitClothing
    report = unreal.MetaHumanAssetReport()
    opts = unreal.MetaHumanVerificationOptions()
    opts.verify_packaging_rules = True
    verifier = unreal.VerifyMetaHumanOutfitClothing()
    verifier.verify(oa_asset, report, opts)
    log(f"VerifyMetaHumanOutfitClothing result: {report.generate_html_report() if hasattr(report, 'generate_html_report') else report}")
    for m_fn in ("get_errors", "get_warnings", "get_infos", "has_errors"):
        if hasattr(report, m_fn):
            log(f"  report.{m_fn}() = {getattr(report, m_fn)()}")


main()
