"""Import a multi-part GLB into the open Unreal project with pivots kept and materials ready for Nanite.

Editor command line: UnrealEditor.exe <project>.uproject -ExecutePythonScript="ue_import_parts.py <file.glb> </Game/EmptyFolder>"
Needs SM6 in the project (D3D12TargetedShaderFormats=PCD3D_SM6), or Nanite does not run and thin detail disappears.
Shortened from the script used for the baroque car's pictures (Unreal 5.9). This short version has not been run by itself.
"""
import json
import struct
import sys

import unreal

eal, mel = unreal.EditorAssetLibrary, unreal.MaterialEditingLibrary


def node_positions(glb):
    """Where the GLB puts each part, in Unreal centimetres (glTF x, y, z becomes x, z, y)."""
    with open(glb, "rb") as f:
        data = f.read()
    gltf = json.loads(data[20:20 + struct.unpack("<I", data[12:16])[0]])
    return {gltf["meshes"][n["mesh"]]["name"]: [100 * n.get("translation", [0, 0, 0])[i] for i in (0, 2, 1)]
            for n in gltf["nodes"] if "mesh" in n}


def import_parts(glb, dest):
    # everything in the folder is adjusted and saved below, so it must hold nothing else
    if eal.does_directory_exist(dest) and eal.list_assets(dest):
        raise RuntimeError(f"{dest} already holds assets; give an empty folder")
    # "Bake Meshes" is on by default and moves every pivot to the origin, so wheels swing instead of spinning
    base = "/Interchange/Pipelines/DefaultGLTF"
    pipeline = unreal.load_asset(base + "AssetsPipeline")
    pipeline.get_editor_property("common_meshes_properties").set_editor_property("bake_meshes", False)
    params = unreal.ImportAssetParameters()
    params.is_automated = True
    params.replace_existing = True
    params.override_pipelines = [unreal.SoftObjectPath(f"{base}{x}.DefaultGLTF{x}") for x in ("AssetsPipeline", "Pipeline")]
    manager = unreal.InterchangeManager.get_interchange_manager_scripted()
    manager.import_asset(dest, manager.create_source_data(glb), params)
    assets = [eal.load_asset(a) for a in eal.list_assets(dest)]

    for tex in assets:
        # Unreal guesses a texture's type from its colours and can take a roughness/metal map for a normal map
        if isinstance(tex, unreal.Texture2D) and tex.get_name().removesuffix("_png").endswith("orm"):
            tex.set_editor_property("compression_settings", unreal.TextureCompressionSettings.TC_MASKS)
            tex.set_editor_property("srgb", False)
            tex.set_editor_property("flip_green_channel", False)
    meshes = [a for a in assets if isinstance(a, unreal.StaticMesh)]
    for mesh in meshes:
        if mesh.get_editor_property("nanite_settings").enabled:
            for slot in mesh.get_editor_property("static_materials"):
                if slot.material_interface:
                    mel.set_material_usage(slot.material_interface.get_base_material(), unreal.MaterialUsage.MATUSAGE_NANITE)
                    mel.update_material_instance(slot.material_interface)
    for path in eal.list_assets(dest):
        eal.save_asset(path, only_if_is_dirty=True)
    return meshes


if __name__ == "__main__":
    source, folder = sys.argv[1], sys.argv[2]
    places = node_positions(source)
    for part in import_parts(source, folder):
        unreal.log(f"[import] {part.get_name()}: place it at {places.get(part.get_name())} cm")
