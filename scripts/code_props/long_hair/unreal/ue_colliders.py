"""Scratch project HairPD: list every collision shape hair could meet on Tina, with its place in the reference pose, to out/coll/shapes.json"""
import unreal,os,json,traceback
H=os.environ["HAIR_WORK"].replace("\\","/").rstrip("/");EAL=unreal.EditorAssetLibrary;SH="/Game/PhysicsPainterShowcase/ModularFemale/";R={}
def setups(pa):
    """the bodies of a physics asset; Python has no name for their class, so find them by path"""
    f=f"{H}/out/coll/{pa.get_name()}.t3d";t=unreal.AssetExportTask()
    for a,b in dict(object=pa,filename=f,automated=True,prompt=False,replace_identical=True,exporter=unreal.ObjectExporterT3D()).items():t.set_editor_property(a,b)
    unreal.Exporter.run_asset_export_task(t);import re
    n=sorted(set(re.findall(r'Class=/Script/Engine.SkeletalBodySetup Name="([^"]+)"',open(f,encoding="utf-8-sig",errors="replace").read() if open(f,"rb").read(2)!=b"\xff\xfe" else open(f,encoding="utf-16").read())))
    return [o for o in (unreal.load_object(None,pa.get_path_name()+":"+x) for x in n) if o]
def run():
    assert "HairPD" in unreal.Paths.get_project_file_path()
    ES=unreal.get_editor_subsystem(unreal.EditorActorSubsystem)
    for n,p in (("face","/Game/Tina/Unpacked/TinaAssembled/Face/SKM_MC_Tina_FaceMesh"),("body",SH+"SKM_Showcase_TinaBody_NAC"),("tunic",SH+"SKM_Showcase_TinaTunic")):
        m=EAL.load_asset(p);pa=m.get_editor_property("physics_asset");r=R[n]=dict(mesh=p,pa=pa and pa.get_path_name(),shapes=[],no_bone=[],bones=[])
        a=ES.spawn_actor_from_class(unreal.SkeletalMeshActor,unreal.Vector());c=a.skeletal_mesh_component;c.set_skeletal_mesh_asset(m);bones={str(c.get_bone_name(i)) for i in range(c.get_num_bones())}
        r["bones"]={b:[round(x,3) for x in c.get_socket_transform(b).translation.to_tuple()] for b in bones}
        if not pa:continue
        bs=setups(pa)
        r["setups"]=len(bs);r["type"]=str([type(o) for o in bs[:1]])
        for o in bs:
            try:b=str(o.get_editor_property("bone_name"))
            except Exception as e:r["read"]=str(e);break
            if b not in bones:r["no_bone"].append(b);continue
            T=c.get_socket_transform(b);g=o.get_editor_property("agg_geom")
            for k in ("box_elems","sphere_elems","sphyl_elems"):
                for e in g.get_editor_property(k):
                    ce=e.get_editor_property("collision_enabled");ct=e.get_editor_property("center");d=dict(bone=b,setup=o.get_name(),kind=k[:-6],enabled=str(ce),center=T.transform_location(ct).to_tuple())
                    if k=="sphere_elems":d["r"]=e.get_editor_property("radius")
                    else:
                        q=unreal.MathLibrary.compose_transforms(unreal.Transform(ct,e.get_editor_property("rotation"),unreal.Vector(1,1,1)),T);d["axes"]=[q.transform_direction(unreal.Vector(*v)).to_tuple() for v in ((1,0,0),(0,1,0),(0,0,1))]
                        if k=="sphyl_elems":d["r"]=e.get_editor_property("radius");d["len"]=e.get_editor_property("length")
                        else:d["size"]=[e.get_editor_property(x) for x in "xyz"]
                    r["shapes"].append(d)
        ES.destroy_actor(a)
os.makedirs(H+"/out/coll",exist_ok=True)
for fn in (run,):
    try:fn()
    except Exception:R["err"]=R.get("err","")+traceback.format_exc();unreal.log_error("[COLL] "+R["err"])
json.dump(R,open(H+"/out/coll/shapes.json","w"),default=str,allow_nan=False);unreal.log("[COLL] saved")
unreal.SystemLibrary.quit_editor()
