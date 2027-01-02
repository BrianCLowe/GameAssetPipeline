"""Run inside the Unreal project that holds the character: writes its face, body and tunic to HAIR_WORK/tina as GLB. Saves no assets."""
import unreal,os,json,traceback
O=os.environ["HAIR_WORK"].replace("\\","/")+"/tina";os.makedirs(O,exist_ok=True);R={}
A=dict(face="/Game/Tina/Unpacked/TinaAssembled/Face/SKM_MC_Tina_FaceMesh",body="/Game/PhysicsPainterShowcase/ModularFemale/SKM_Showcase_TinaBody_NAC",tunic="/Game/PhysicsPainterShowcase/ModularFemale/SKM_Showcase_TinaTunic")
for k,p in A.items():
    r=R[k]={"asset":p}
    try:
        m=unreal.load_asset(p);o=unreal.GLTFExportOptions()
        for a,b in dict(export_uniform_scale=.01,export_vertex_skin_weights=True,export_morph_targets=False,export_material_variants=unreal.GLTFMaterialVariantMode.NONE,bake_material_inputs=unreal.GLTFMaterialBakeMode.DISABLED,default_level_of_detail=0).items():
            try:o.set_editor_property(a,b)
            except Exception as e:r.setdefault("skipped_options",[]).append(a+": "+str(e)[:120])
        f=f"{O}/{k}.glb";x=unreal.GLTFExporter.export_to_gltf(m,f,o,set());r["ok"]=str(x)[:200];r["bytes"]=os.path.getsize(f) if os.path.exists(f) else 0
        r["slots"]=[(str(s.get_editor_property("material_slot_name")),s.get_editor_property("material_interface").get_path_name() if s.get_editor_property("material_interface") else None) for s in m.get_editor_property("materials")]
        b=m.get_bounds();r["ue_min"]=(b.origin-b.box_extent).to_tuple();r["ue_max"]=(b.origin+b.box_extent).to_tuple()
    except Exception:r["err"]=traceback.format_exc()
    json.dump(R,open(O+"/export.json","w"),indent=1,allow_nan=False)
unreal.log("[HAIR] tina export finished")
