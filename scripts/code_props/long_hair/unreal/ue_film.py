"""Sets up one hairdo on Tina in the scratch project HairPD, starts Play, moves her and films her from two sides.
TAG = name of this film, CONF = settings file in HAIR_WORK (updo.json or loose.json). Started by ue_live.py; see README.md.
Writes HAIR_WORK/shots/TAG: f_*.png, b_*.png (front, back, 30 a second), film.bin (simulated guides), report.json, and finished ("ok", or "failed" and why)."""
import unreal,os,json,math,traceback
H=os.environ["HAIR_WORK"].replace("\\","/").rstrip("/");TAG=os.environ["TAG"];OUT=f"{H}/shots/{TAG}";os.makedirs(OUT,exist_ok=True)
C=json.load(open(f"{H}/{os.environ.get('CONF','motion.json')}"));R={"log":[]};V=unreal.Vector;EAL=unreal.EditorAssetLibrary;SL=unreal.SystemLibrary;MEL=unreal.MaterialEditingLibrary;MP=unreal.MaterialProperty;AL=unreal.AnimationLibrary
ES=unreal.get_editor_subsystem(unreal.EditorActorSubsystem);LL=unreal.get_editor_subsystem(unreal.LevelEditorSubsystem);UE=unreal.get_editor_subsystem(unreal.UnrealEditorSubsystem);AT=unreal.AssetToolsHelpers.get_asset_tools();AG=unreal.get_editor_subsystem(unreal.PhysicsDirectorAgentSubsystem)
assert "HairPD" in unreal.Paths.get_project_file_path(),"only for the scratch project: this script makes and overwrites assets in /Game/HairTest"
SH="/Game/PhysicsPainterShowcase/ModularFemale/";FACE="/Game/Tina/Unpacked/TinaAssembled/Face/SKM_MC_Tina_FaceMesh"
def cmd(c,w=None):SL.execute_console_command(w,c)
def say(*a):unreal.log("[MOVE] "+" ".join(map(str,a)));R["log"].append(" ".join(map(str,a)))
def dump():json.dump(R,open(OUT+"/report.json","w"),indent=1,default=str,allow_nan=False)
def guides(gc,f):
    n=unreal.HairProbe.dump_guides(gc,f)  # a missed frame would shift all later ones against report.json
    if not n:raise RuntimeError("the guides could not be read for "+f)
    return n
def spawn(c,l=(0,0,0)):return ES.spawn_actor_from_class(c,V(*l),unreal.Rotator())
def look(p,t):return unreal.MathLibrary.find_look_at_rotation(p,t)
def const(m,v,p):
    if isinstance(v,(list,tuple)):e=MEL.create_material_expression(m,unreal.MaterialExpressionConstant3Vector);e.set_editor_property("constant",unreal.LinearColor(*v,1))
    else:e=MEL.create_material_expression(m,unreal.MaterialExpressionConstant);e.set_editor_property("r",v)
    if p:MEL.connect_material_property(e,"",p)
    return e
def mat(n,build,**k):
    m=AT.create_asset(f"{n}_{TAG}","/Game/HairTest",unreal.Material,unreal.MaterialFactoryNew())
    for a,b in k.items():m.set_editor_property(a,b)
    build(m);MEL.recompile_material(m);return m
def hair(m):
    a=MEL.create_material_expression(m,unreal.MaterialExpressionHairAttributes);l=MEL.create_material_expression(m,unreal.MaterialExpressionLinearInterpolate);l.set_editor_property("const_a",.7);l.set_editor_property("const_b",1.35);x=MEL.create_material_expression(m,unreal.MaterialExpressionMultiply)
    MEL.connect_material_expressions(a,"Seed",l,"Alpha");MEL.connect_material_expressions(const(m,C.get("hair",(.018,.034,.068)),None),"",x,"A");MEL.connect_material_expressions(l,"",x,"B");MEL.connect_material_property(x,"",MP.MP_BASE_COLOR);const(m,.38,MP.MP_ROUGHNESS);const(m,.35,MP.MP_SPECULAR)
def groom(name="G_",abc=None,parts=None):
    parts=parts or C["parts"]
    o=unreal.GroomImportOptions();c=o.get_editor_property("conversion_settings");c.set_editor_property("rotation",V(90,0,0));c.set_editor_property("scale",V(1,-1,1));o.set_editor_property("conversion_settings",c);tk=unreal.AssetImportTask()
    for a,b in dict(filename=f"{H}/out/"+(abc or C["abc"]),destination_path="/Game/HairTest",destination_name=name+TAG,automated=True,replace_existing=True,save=True,options=o).items():tk.set_editor_property(a,b)
    AT.import_asset_tasks([tk]);g=EAL.load_asset("/Game/HairTest/"+name+TAG)
    say("groups",[(x.get_editor_property("num_curves"),x.get_editor_property("num_guides")) for x in g.get_editor_property("hair_groups_info")])
    r=AG.auto_prepare_engine_assets(g);say("auto prepare",str(r)[:600])
    if name!="G_":return g
    say("segmented",AG.auto_segment_styled_hair_asset(g,True,False),AG.bake_hair_gathers(g))
    it=g.get_editor_property("hair_groups_interpolation")   # as the showcase does: no global interpolation with a triangle-only binding
    for i,x in enumerate(it):
        try:x.set_editor_property("enable_global_interpolation",False)
        except Exception:
            s=x.get_editor_property("interpolation_settings");s.set_editor_property("use_unique_guide",C.get("unique",False));s.set_editor_property("interpolation_distance",unreal.HairInterpolationWeight.INDEX if C["groups"][parts[i]].get("index") else unreal.HairInterpolationWeight.PARAMETRIC);x.set_editor_property("interpolation_settings",s);it[i]=x
    g.set_editor_property("hair_groups_interpolation",it)
    say("unique",[x.get_editor_property("interpolation_settings").get_editor_property("interpolation_distance") for x in g.get_editor_property("hair_groups_interpolation")])
    try:g.set_editor_property("enable_global_interpolation",False)
    except Exception as e:say("global interp on asset:",str(e)[:120])
    ph=g.get_editor_property("hair_groups_physics")
    say("PD default physics",ph[0].export_text()[:3500])
    for i,x in enumerate(ph):
        k=C["groups"][parts[i]];s=x.get_editor_property("solver_settings")
        for a,b in dict(enable_simulation=C.get("sim",True),gravity_preloading=k["preload"],sub_steps=C["substeps"],iteration_count=C["iters"]).items():s.set_editor_property(a,b)
        x.set_editor_property("solver_settings",s);m=x.get_editor_property("material_constraints");b=m.get_editor_property("bend_constraint");b.set_editor_property("bend_stiffness",k["bend"]);b.set_editor_property("bend_damping",k["damp"])
        cv=unreal.RuntimeFloatCurve();cv.import_text("(EditorCurveData=(Keys=("+",".join(f"(InterpMode=RCIM_Linear,Time={t},Value={v})" for t,v in k["curve"])+")))");(b.set_editor_property("bend_scale",cv) if C.get("curve",True) else None);b.set_editor_property("solve_bend",True);b.set_editor_property("project_bend",k.get("project",False));m.set_editor_property("bend_constraint",b)
        c=m.get_editor_property("collision_constraint")
        for a,b in dict(solve_collision=k["collide"],project_collision=k["collide"],collision_radius=k["radius"],strands_viscosity=k["visc"]).items():c.set_editor_property(a,b)
        m.set_editor_property("collision_constraint",c);x.set_editor_property("material_constraints",m);e=x.get_editor_property("external_forces");e.set_editor_property("air_drag",k["drag"]);x.set_editor_property("external_forces",e)
        p=x.get_editor_property("strands_parameters");p.set_editor_property("strands_size",getattr(unreal.GroomStrandsSize,"SIZE%d"%k.get("size",32)));x.set_editor_property("strands_parameters",p);ph[i]=x
    g.set_editor_property("hair_groups_physics",ph);say("my physics",g.get_editor_property("hair_groups_physics")[0].export_text()[:3500]);EAL.save_loaded_asset(g);say("saved stiffness",stiff(g));return g
def stiff(g):return [(round(x.get_editor_property("material_constraints").get_editor_property("bend_constraint").get_editor_property("bend_stiffness"),4),x.get_editor_property("solver_settings").get_editor_property("enable_simulation")) for x in g.get_editor_property("hair_groups_physics")]
unreal.load_module("PhysicsAssetEditor");PE=unreal.get_editor_subsystem(unreal.PhysicsAssetEditorSubsystem);DB=unreal.DataflowBlueprintLibrary;ML=unreal.MathLibrary;IDS=C.get("ropes",[2,3,4]);RJS={i:json.load(open(H+f"/out/gold4/rig{i}.json")) for i in IDS};RCS={i:{**C["rope"],**C.get(f"rope{i}",{})} for i in IDS};RC=C["rope"];CE=unreal.CollisionEnabled
def glb(f,name,kind):
    t=unreal.AssetImportTask();p=f"/Game/HairTest/{name}_{TAG}"
    for a,b in dict(filename=f"{H}/out/gold4/{f}.glb",destination_path=p,destination_name=name+"_"+TAG,automated=True,replace_existing=True,save=True).items():t.set_editor_property(a,b)
    AT.import_asset_tasks([t]);return next(o for o in map(EAL.load_asset,EAL.list_assets(p,True)) if isinstance(o,kind))
def rel(a,b):return ML.make_relative_transform(a,b)
def rig(I):
    """bone chain, one capsule per bone, joints that pull back to the shape the braid was made in"""
    RJ,RC=RJS[I],RCS[I];m=glb(f"rig{I}",f"Rig{I}",unreal.SkeletalMesh);T={str(PE.get_skeleton_bone_name(m,i)):PE.get_skeleton_bone_component_space_transform(m,i) for i in range(PE.get_skeleton_bone_count(m))};N=RJ["names"];J=[V(*x) for x in RJ["joints"]];X=[V(*x) for x in RJ["chain"]]
    say("rig bones",len(T),"joint error cm",round(max((T[n].translation-J[i]).length() for i,n in enumerate(N)),3),"scale",T[N[1]].scale3d.to_tuple())
    pa=AT.create_asset(f"PA_Rope{I}_"+TAG,"/Game/HairTest",unreal.PhysicsAsset,None) or PE.create_physics_asset(f"/Game/HairTest/PA_Rope{I}_"+TAG,m)
    for i in reversed(range(PE.get_constraint_count(pa))):PE.delete_constraint(pa,i)
    for i in reversed(range(PE.get_body_count(pa))):PE.delete_body(pa,i)
    sl=AT.create_asset(f"PM_Rope{I}_"+TAG,"/Game/HairTest",unreal.PhysicalMaterial,unreal.PhysicalMaterialFactoryNew());sl.set_editor_property("friction",RC.get("friction",.25));sl.set_editor_property("restitution",0.);n=len(N);K=lambda a,i:a if not isinstance(a,list) else a[0]+(a[1]-a[0])*i/(n-1)
    for i,b in enumerate(N+["rb_chain"]):
        a,c=(J[i],J[i+1]) if i<n else X;d=c-a;L=d.length();r=(max(RJ["radius"][i],.75)+RC["extra"]) if i<n else .22;k=PE.create_empty_body(pa,b);f=unreal.Transform((a+c)*.5,ML.make_rot_from_z(d),V(1,1,1));f=rel(f,T[b]);PE.add_capsule_to_body(pa,k,f.translation,f.rotation.rotator(),r,max(L-.6 if i<n else L-2*r,.1))
        PE.set_body_physics_type(pa,k,unreal.PhysicsType.PHYS_TYPE_KINEMATIC if i==0 else unreal.PhysicsType.PHYS_TYPE_DEFAULT)
        if i==0:continue
        PE.set_body_mass_override(pa,k,RC["mass"] if i<n else RC["mass"]*.15);PE.set_body_linear_damping(pa,k,K(RC["lin"],i));PE.set_body_angular_damping(pa,k,RC["ang"]);PE.set_body_solver_iteration_counts(pa,k,RC.get("iters",24),RC.get("viters",4));PE.set_body_physical_material(pa,k,sl);PE.set_body_ccd_enabled(pa,k,False);PE.set_body_inertia_conditioning_enabled(pa,k,True)
        q=N[i-1] if i<n else RJ["bone"]["cuff0"];j=PE.create_constraint(pa,b,q);w=unreal.Transform(a,ML.make_rot_from_x(d),V(1,1,1));F=unreal.ConstraintFrame;PE.set_constraint_ref_frame(pa,j,F.FRAME1,rel(w,T[b]));PE.set_constraint_ref_frame(pa,j,F.FRAME2,rel(w,T[q]))
        M=unreal.AngularConstraintMotion.ACM_LIMITED;sw=RC["swing"] if i<n else RC["chain_swing"];PE.set_constraint_angular_motion(pa,j,M,M,M);PE.set_constraint_angular_limits(pa,j,sw,sw,RC["twist"] if i<n else 20.)
        PE.set_constraint_angular_drive_mode(pa,j,unreal.AngularDriveMode.SLERP);PE.set_constraint_angular_drive_acceleration_mode(pa,j,RC.get("accel",True));PE.set_constraint_angular_drive_params(pa,j,2,K(RC["k"],i) if i<n else RC["chain_k"],K(RC["d"],i) if i<n else RC["chain_d"],0.);PE.set_constraint_angular_orientation_drive_enabled(pa,j,2,RC.get("drive",True));PE.set_constraint_angular_velocity_drive_enabled(pa,j,2,RC.get("drive",True));PE.set_constraint_collision_disabled(pa,j,True)
    for i in range(PE.get_body_count(pa)):PE.enable_collision_all(pa,i,False)
    EAL.save_loaded_asset(pa);say("rope bodies",PE.get_body_count(pa),"joints",PE.get_constraint_count(pa));return m,pa,T
def skin(g,m,I):
    """Unreal's own template: every strand point takes bone weights from the rig"""
    df=EAL.duplicate_asset("/HairStrands/Dataflow/Templates/DF_GroomStrandsLinearSkinningTemplate",f"/Game/HairTest/DF_Skin{I}_"+TAG);s=g.get_editor_property("dataflow_settings");s.set_editor_property("dataflow_asset",df);s.set_editor_property("dataflow_terminal","GroomAssetTerminal");g.set_editor_property("dataflow_settings",s)
    def solver(on):
        ph=g.get_editor_property("hair_groups_physics")
        for i,x in enumerate(ph):q=x.get_editor_property("solver_settings");q.set_editor_property("enable_simulation",False);q.set_editor_property("enable_deformation",True);x.set_editor_property("solver_settings",q);ph[i]=x
        g.set_editor_property("hair_groups_physics",ph)
    solver(True)      # BEFORE the weights: Unreal keeps the strand shuffle map only if deformation is already on
    say("weights",DB.override_dataflow_variable_object(g,"SkeletalMesh",m),DB.regenerate_asset_from_dataflow(g,False))
    solver(True);EAL.save_loaded_asset(g);say("braid solver",g.get_editor_property("hair_groups_physics")[0].get_editor_property("solver_settings").export_text()[:400])
def turn_anim(walk,ax=0,nm="AS_Turn_"):
    """still pose from the walk's first frame; the head looks left, then right, then ahead"""
    a=AT.duplicate_asset(nm+TAG,"/Game/HairTest",walk);n=AL.get_num_keys(a);ct=a.get_editor_property("controller");tw={"neck_01":15,"neck_02":17,"head":33};T=AL.get_animation_track_names(a);say("walk keys",n,"length",AL.get_sequence_length(a),"tracks",len(T))
    ct.open_bracket("turn")
    for b in T:
        p=AL.get_bone_pose_for_frame(walk,b,0,False);q=[p.rotation]*n
        if str(b) in tw:q=[unreal.MathLibrary.multiply_quat_quat(p.rotation,unreal.MathLibrary.quat_make_from_euler(V(*[C.get("turn",1)*tw[str(b)]*math.sin(2*math.pi*i/(n-1))*(k_==ax) for k_ in range(3)]))) for i in range(n)]
        ct.set_bone_track_keys(b,[p.translation]*n,q,[p.scale3d]*n)
    ct.close_bracket();return a
def add(actor,cls,parent=None):
    S=unreal.get_engine_subsystem(unreal.SubobjectDataSubsystem);h=S.k2_gather_subobject_data_for_instance(actor);p=h[0]
    if parent:
        for x in h:
            if unreal.SubobjectDataBlueprintFunctionLibrary.get_object(S.k2_find_subobject_data_from_handle(x))==parent:p=x
    n,why=S.add_new_subobject(unreal.AddNewSubobjectParams(parent_handle=p,new_class=cls,blueprint_context=None));return unreal.SubobjectDataBlueprintFunctionLibrary.get_object(S.k2_find_subobject_data_from_handle(n))
def setups(pa):
    """the bodies of a physics asset; Python has no name for their class, so find them by path"""
    os.makedirs(H+"/out/coll",exist_ok=True);f=f"{H}/out/coll/{pa.get_name()}.t3d";t=unreal.AssetExportTask()
    for a,b in dict(object=pa,filename=f,automated=True,prompt=False,replace_identical=True,exporter=unreal.ObjectExporterT3D()).items():t.set_editor_property(a,b)
    unreal.Exporter.run_asset_export_task(t);import re
    n=sorted(set(re.findall(r'Class=/Script/Engine.SkeletalBodySetup Name="([^"]+)"',open(f,encoding="utf-8-sig",errors="replace").read() if open(f,"rb").read(2)!=b"\xff\xfe" else open(f,encoding="utf-16").read())))
    return [o for o in (unreal.load_object(None,pa.get_path_name()+":"+x) for x in n) if o]
def physical(e):return e.get_editor_property("collision_enabled") in (unreal.CollisionEnabled.PHYSICS_ONLY,unreal.CollisionEnabled.QUERY_AND_PHYSICS)
def count(pa,c):
    """shapes Niagara would take from this physics asset on this mesh"""
    b={str(c.get_bone_name(i)) for i in range(c.get_num_bones())};n=[0,0,0]
    for o in setups(pa) if pa else []:
        if str(o.get_editor_property("bone_name")) in b:
            g=o.get_editor_property("agg_geom")
            for i,k in enumerate(("box_elems","sphere_elems","sphyl_elems")):n[i]+=sum(physical(e) for e in g.get_editor_property(k))
    return n
def trim(pa,name,keep):
    """copy of a physics asset where only the listed bones still have shapes, plus optional extra radius in cm"""
    d=AT.duplicate_asset(f"{name}_{TAG}","/Game/HairTest",pa)
    for o in setups(d):
        b=str(o.get_editor_property("bone_name"));g=o.get_editor_property("agg_geom")
        if b not in keep:
            for k in ("box_elems","sphere_elems","sphyl_elems","convex_elems"):g.set_editor_property(k,[])
        elif keep[b]:
            for k in ("sphere_elems","sphyl_elems"):
                l=list(g.get_editor_property(k))
                for i,e in enumerate(l):e.set_editor_property("radius",e.get_editor_property("radius")+keep[b]);l[i]=e
                g.set_editor_property(k,l)
        o.set_editor_property("agg_geom",g)
    EAL.save_loaded_asset(d);return d
def comp(a,name):return next(c for c in a.get_components_by_class(unreal.SceneComponent) if c.get_name().startswith(name))
def cap(actor,rt,w,h):
    c=actor.capture_component2d;c.set_editor_property("texture_target",rt);c.set_editor_property("capture_source",unreal.SceneCaptureSource.SCS_FINAL_COLOR_LDR)
    for a,b in dict(capture_every_frame=False,capture_on_movement=False,always_persist_rendering_state=True,fov_angle=21.3).items():c.set_editor_property(a,b)
    ps=c.get_editor_property("post_process_settings")
    for n,v in (("auto_exposure_method",unreal.AutoExposureMethod.AEM_MANUAL),("auto_exposure_bias",C["ev"]),("auto_exposure_apply_physical_camera_exposure",False),("motion_blur_amount",0.),("vignette_intensity",0.),("bloom_intensity",0.)):ps.set_editor_property("override_"+n,True);ps.set_editor_property(n,v)
    c.set_editor_property("post_process_settings",ps);c.set_editor_property("post_process_blend_weight",1.0)
VIEWS=C.get("views",{"f":35,"b":140})
def place(cam,az):
    t=math.radians(az);p=V(C["dist"]*math.sin(t),C["dist"]*math.cos(t),C["z"]+10);cam.set_actor_location_and_rotation(p,look(p,V(0,0,C["z"]+C.get("aim",0))),False,True)
ease=lambda x:(lambda x:x*x*(3-2*x))(min(max(x,0),1))
def main():
    for c in ("Editor.AsyncStaticMeshCompilation 0","Editor.AsyncAssetCompilation 0","Editor.AsyncTextureCompilation 0","r.TextureStreaming 0"):cmd(c)
    [cmd(c_) for c_ in C.get("console",[])]
    LL.new_level("/Game/HairTest/L_"+TAG);g=groom();dump();RIG={}
    for I in IDS:gb=groom(f"B{I}_",f"gold4/b{I}.abc",["braid"]);RM,RP,RT_=rig(I);skin(gb,RM,I);RIG[I]=(gb,RM,RP,RT_)
    dump();DEF=EAL.load_asset("/HairStrands/Deformers/DG_StrandsSkinning");say("deformer asset",DEF);assert DEF;walk=EAL.load_asset(SH+"AS_MH_GardenStroll_Loop");turn=turn_anim(walk);TU=[turn]+([turn_anim(walk,q_,"AS_Tilt%d_"%q_) for q_ in (1,2)] if C.get("trials") else []);TN={"k":0};MH=mat("M_Hair",hair,shading_model=unreal.MaterialShadingModel.MSM_HAIR,used_with_hair_strands=True)
    face=EAL.load_asset(FACE);body=EAL.load_asset(SH+"SKM_Showcase_TinaBody_NAC");tunic=EAL.load_asset(SH+"SKM_Showcase_TinaTunic")
    for n,m in (("face",face),("body",body)):
        pa=m.get_editor_property("physics_asset");say(n,"physics asset",pa and pa.get_path_name())
        if not pa:pa=AG.auto_generate_cloth_and_groom_collider(m,None);say(n,"made collider",pa and pa.get_path_name(),"now",m.get_editor_property("physics_asset"))
    bp="/Game/HairTest/GB_"+TAG;b=unreal.GroomLibrary.create_new_groom_binding_asset_with_path(bp,g,face,0,None,0);say("binding",b)
    a=spawn(unreal.SkeletalMeshActor);a.set_actor_label("Tina");bc=a.skeletal_mesh_component;bc.set_skeletal_mesh_asset(body)
    fc=add(a,unreal.SkeletalMeshComponent,bc);fc.set_skeletal_mesh_asset(face);tc=add(a,unreal.SkeletalMeshComponent,bc);tc.set_skeletal_mesh_asset(tunic)
    for x in (bc,fc,tc):x.set_forced_lod(1);x.set_editor_property("visibility_based_anim_tick_option",unreal.VisibilityBasedAnimTickOption.ALWAYS_TICK_POSE_AND_REFRESH_BONES)
    tc.set_editor_property("disable_cloth_simulation",True);gc=add(a,unreal.GroomComponent,fc);gc.set_groom_asset(g);gc.set_binding_asset(b);[gc.set_material(i,MH) for i in range(6)]
    if C.get("keep_face"):gc.set_physics_asset(trim(face.get_editor_property("physics_asset"),"PA_Head",C["keep_face"]))
    if C.get("standin"):bc.set_physics_asset(trim(body.get_editor_property("physics_asset"),"PA_Body",C["keep_body"]))
    pf=face.get_editor_property("physics_asset");bm=body;CAP_=unreal.AggCollisionShape.SPHYL;lerp=lambda p,q,t:p+(q-p)*t;fits=[];R["rigs"]={}
    b2=spawn(unreal.SkeletalMeshActor);b2.set_actor_label("Braids");rb=b2.skeletal_mesh_component;rb.set_skeletal_mesh_asset(body);pb=trim(body.get_editor_property("physics_asset"),"PA_Rest",C["keep_body"]);rb.set_physics_asset(pb)
    def ghost(x):
        x.set_editor_property("visibility_based_anim_tick_option",unreal.VisibilityBasedAnimTickOption.ALWAYS_TICK_POSE_AND_REFRESH_BONES);[x.set_editor_property(p_,False) for p_ in ("render_in_main_pass","render_in_depth_pass","cast_shadow","visible_in_ray_tracing","affect_dynamic_indirect_lighting","affect_distance_field_lighting")]
    ghost(rb)
    for n in PE.get_all_body_names(pf):      # neck, collar bones and upper chest exist only on the face mesh
        i=PE.find_body_index(pf,n);j=PE.find_body_index(pb,n);phys=[p for p in range(PE.get_primitive_count(pf,i,CAP_)) if PE.get_primitive_collision_enabled(pf,i,CAP_,p) in (CE.PHYSICS_ONLY,CE.QUERY_AND_PHYSICS)]
        if str(n) not in RC["face_bodies"] or not phys:continue
        if j<0:j=PE.create_empty_body(pb,n)
        c,ro_,r_,l=tuple(PE.get_capsule_properties(pf,i,phys[0]))[-4:];PE.add_capsule_to_body(pb,j,c,ro_,r_+RC["face_bodies"][str(n)],l);say("borrowed",n,round(r_,2),round(l,2))
    def solids():
        """every capsule the braids rest on: body, number, radius, axis in the reference pose"""
        for n in PE.get_all_body_names(pb):
            i=PE.find_body_index(pb,n);M_=face if str(n) in RC["face_bodies"] else bm;bi=PE.find_skeleton_bone_index(M_,n)
            if bi<0:continue
            BT=PE.get_skeleton_bone_component_space_transform(M_,bi)
            for p in range(PE.get_primitive_count(pb,i,CAP_)):
                c,ro_,r_,l=tuple(PE.get_capsule_properties(pb,i,p))[-4:];ax=ML.get_up_vector(ro_);e0,e1=[BT.transform_location(c+ax*(k_*l*.5)) for k_ in (-1,1)];yield n,i,p,r_,[lerp(e0,e1,t/12) for t in range(13)]
    def near(JJ,k,cp):return min((x-lerp(JJ[k],JJ[k+1],t/4)).length() for t in range(5) for x in cp)
    for I in IDS:
        JJ=[V(*x) for x in RJS[I]["joints"]];cr=[max(x,.75)+RCS[I]["extra"] for x in RJS[I]["radius"]]
        if RCS[I].get("fit")=="body":      # shrink the body where it overlaps this braid at rest
            for n,i,p,r_,cp in list(solids()):
                best=min((near(JJ,k,cp)-r_-cr[k],k) for k in range(1,len(JJ)-1))
                if best[0]<.1:nr=max(r_+best[0]-.1,.3);fits.append((I,str(n),p,round(r_,2),round(nr,2),"link",best[1]));PE.set_capsule_radius(pb,i,p,nr)
        else:      # back braids: make each link as thick as the space down to the body, so they lie on the loose hair under them
            S_=list(solids());RP=RIG[I][2];out=[]
            for k in range(1,len(JJ)-1):room=min(near(JJ,k,cp)-r_ for _,_,_,r_,cp in S_)-.05+RCS[I].get("slack",0)*min(k/6,1);nr=max(min(cr[k],room),.35);out.append(round(nr,2));PE.set_capsule_radius(RP,PE.find_body_index(RP,RJS[I]["names"][k]),0,nr)
            EAL.save_loaded_asset(RP);say("braid",I,"link radii",out)
    say("body made smaller for the shoulder braid",fits);EAL.save_loaded_asset(pb)
    hn="head";HT=PE.get_skeleton_bone_component_space_transform(face,PE.find_skeleton_bone_index(face,hn));KR=unreal.AttachmentRule.KEEP_RELATIVE
    GM=mat("M_Gold",lambda m:(const(m,(.86,.54,.19),MP.MP_BASE_COLOR),const(m,1.,MP.MP_METALLIC),const(m,.3,MP.MP_ROUGHNESS)),used_with_nanite=True)
    def piece(f,nm,par):
        x=add(b2,unreal.StaticMeshComponent,par);x.set_static_mesh(glb(f,nm,unreal.StaticMesh));x.set_mobility(unreal.ComponentMobility.MOVABLE);x.set_material(0,GM);x.set_collision_enabled(CE.NO_COLLISION);return x
    for I in IDS:
        gb,RM,RP,RT_=RIG[I];RJ=RJS[I];rc=add(b2,unreal.SkeletalMeshComponent,rb);rc.set_skeletal_mesh_asset(RM);rc.set_physics_asset(RP);ghost(rc)
        gg=add(b2,unreal.GroomComponent,rc);gg.set_groom_asset(gb);gg.set_material(0,MH);gold=[];bones=RJ["names"]+["rb_chain"]
        for n,b_ in RJ["bone"].items():x=piece(f"b{I}_{n}",f"Gold{I}_{n}",rc);x.attach_to_component(rc,b_,KR,KR,KR,False);x.set_relative_transform(rel(unreal.Transform(),RT_[b_]),False,True);gold.append(x.get_name())
        R["rigs"][I]=dict(rig=rc.get_name(),groom=gg.get_name(),gold=gold,pieces=list(RJ["bone"]),bones=bones,ref=[[*RT_[b].translation.to_tuple(),RT_[b].rotation.x,RT_[b].rotation.y,RT_[b].rotation.z,RT_[b].rotation.w] for b in bones])
    if IDS:R["vine"]=piece("vine","Vine",rb).get_name()
    R["rest"]=rb.get_name()
    R["names"]=[x.get_name() for x in (bc,fc,tc,gc)];say(R["names"],"parents",fc.get_attach_parent(),gc.get_attach_parent())
    MB=mat("M_Back",lambda m:const(m,C.get("back",(.12,.125,.14)),MP.MP_EMISSIVE_COLOR),shading_model=unreal.MaterialShadingModel.MSM_UNLIT,two_sided=True);s=spawn(unreal.StaticMeshActor);c=s.static_mesh_component;c.set_static_mesh(EAL.load_asset("/Engine/BasicShapes/Sphere"));s.set_actor_scale3d(V(30,30,30));c.set_material(0,MB);c.set_cast_shadow(False);c.set_collision_enabled(unreal.CollisionEnabled.NO_COLLISION)
    k=spawn(unreal.SkyLight).light_component;k.set_mobility(unreal.ComponentMobility.MOVABLE);k.set_editor_property("source_type",unreal.SkyLightSourceType.SLS_SPECIFIED_CUBEMAP);k.set_editor_property("cubemap",EAL.load_asset("/Engine/EngineResources/GrayLightTextureCube"));k.set_intensity(1.6)
    for az,h,cd in ((-15,80,24),(95,60,20),(200,90,20)):
        t=math.radians(az);l=V(190*math.sin(t),190*math.cos(t),C["z"]+h);x=spawn(unreal.RectLight);x.set_actor_location_and_rotation(l,look(l,V(0,0,C["z"]+8)),False,True);x=x.get_component_by_class(unreal.RectLightComponent);x.set_mobility(unreal.ComponentMobility.MOVABLE);x.set_intensity_units(unreal.LightUnits.CANDELAS);x.set_intensity(cd*C.get("light",1));x.set_editor_property("source_width",110);x.set_editor_property("source_height",110);x.set_attenuation_radius(1200)
    w=UE.get_editor_world();RT={v:unreal.RenderingLibrary.create_render_target2d(w,960,1080,unreal.TextureRenderTargetFormat.RTF_RGBA8_SRGB) for v in VIEWS};BIG=unreal.RenderingLibrary.create_render_target2d(w,1920,1080,unreal.TextureRenderTargetFormat.RTF_RGBA8_SRGB)
    for v,az in VIEWS.items():x=spawn(unreal.SceneCapture2D);x.set_actor_label("Cam_"+v);place(x,az)
    dump();yield from (None for _ in range(60))
    ps=unreal.get_default_object(unreal.PhysicsSettings);[ps.set_editor_property(a_,b_) for a_,b_ in (("substepping",True),("max_substep_delta_time",1/60/RC["sub"]),("max_substeps",RC["sub"]))];LL.editor_request_begin_play()
    for _ in range(1500):
        yield
        w=UE.get_game_world()
        if w:break
    else:raise RuntimeError("Play did not start")
    A=unreal.GameplayStatics.get_all_actors_of_class;a=next(x for x in A(w,unreal.SkeletalMeshActor) if x.get_actor_label()=="Tina");b2=next(x for x in A(w,unreal.SkeletalMeshActor) if x.get_actor_label()=="Braids");bc,fc,tc,gc=[next(c for c in a.get_components_by_class(unreal.SceneComponent) if c.get_name()==n) for n in R["names"]]
    fc.set_leader_pose_component(bc,True,False);tc.set_leader_pose_component(bc,True,False);bc.set_animation_mode(unreal.AnimationMode.ANIMATION_SINGLE_NODE);cams={x.get_actor_label()[-1]:x for x in A(w,unreal.SceneCapture2D)}
    for v,x in cams.items():cap(x,RT[v],960,1080)
    sub=unreal.get_world_subsystem(w,unreal.PhysicsDirectorRuntimeSubsystem)
    def pose(t):
        # 0-1 still, 1-4.4 looks left and right, 4.6-6.9 steps, 6.3-7.3 body turn, then settle
        turn=TU[TN["k"]];L0,L1=turn.get_play_length(),walk.get_play_length()
        if t<4.6:x,p=turn,L0*(.5*ease((t-1.)/1.7)+.5*ease((t-2.7)/1.7))
        else:s=t-4.6;x,p=walk,(L1 and (max(0,s-.3) if s>.6 else s*s/1.2)%L1)
        if any(q.get_animation_mode()!=unreal.AnimationMode.ANIMATION_SINGLE_NODE for q in (bc,rb)):[q.set_animation_mode(unreal.AnimationMode.ANIMATION_SINGLE_NODE) for q in (bc,rb)];S["an"]=None;S["sw"]=S.get("sw",0)+1
        if S.get("an")!=x:[(q.set_animation(x),q.stop()) for q in (bc,rb)];S["an"]=x
        [q.set_position(min(p,x.get_play_length()-1e-3),False) for q in (bc,rb)];[q.set_actor_rotation(unreal.Rotator(roll=0,pitch=0,yaw=80*ease((t-6.2)/.9)),False) for q in (a,b2)]
    S={};by={c.get_name():c for c in b2.get_components_by_class(unreal.SceneComponent)};RG={I:(by[q["rig"]],by[q["groom"]]) for I,q in R["rigs"].items()};rb=by[R["rest"]];tr=lambda t:[round(x,4) for x in (*t.translation.to_tuple(),t.rotation.x,t.rotation.y,t.rotation.z,t.rotation.w)]
    for rc,gg in RG.values():gg.set_groom_asset(None)
    if C.get("sim",True):sub.apply_physics_to_actor(a)
    rb.set_animation_mode(unreal.AnimationMode.ANIMATION_SINGLE_NODE);pose(0);src=bc if bc.does_socket_exist(hn) else fc;toH=rel(unreal.Transform(),HT);KR=unreal.AttachmentRule.KEEP_RELATIVE
    if IDS:by[R["vine"]].attach_to_component(src,hn,KR,KR,KR,False);by[R["vine"]].set_relative_transform(toH,False,True)
    CC=unreal.CollisionChannel;CR=unreal.CollisionResponseType;CH=[CC.ECC_DESTRUCTIBLE,CC.ECC_PHYSICS_BODY,CC.ECC_WORLD_DYNAMIC]
    for c in (bc,fc,tc):c.set_collision_enabled(CE.NO_COLLISION)
    rb.set_collision_enabled(CE.QUERY_AND_PHYSICS if IDS else CE.NO_COLLISION);rb.set_collision_object_type(CC.ECC_VEHICLE);rb.set_collision_response_to_all_channels(CR.ECR_BLOCK)
    for q,(I,(rc,gg)) in enumerate(RG.items()):
        gg.attach_to_component(rb,"",KR,KR,KR,False);rc.attach_to_component(src,hn,KR,KR,KR,False);rc.set_relative_transform(toH,False,True);gg.set_groom_asset(RIG[I][0])      # the engine looks for the bones on the actor at the top of the groom's attachments
        if RC.get("pin"):T0_=rc.get_world_transform();gg.set_absolute(True,True,True);gg.set_world_transform(T0_,False,True)      # only the bones move the strands; a moving groom lags a frame behind its cuffs
        gg.set_mesh_deformer(DEF);gg.set_groom_asset(None);gg.set_groom_asset(RIG[I][0])
        rc.set_collision_enabled(CE.QUERY_AND_PHYSICS);rc.set_collision_object_type(CH[q]);rc.set_collision_response_to_all_channels(CR.ECR_IGNORE);rc.set_collision_response_to_channel(CC.ECC_VEHICLE,CR.ECR_BLOCK)
        if C.get("braids_touch",True):[rc.set_collision_response_to_channel(x,CR.ECR_BLOCK) for x in CH if x!=CH[q]]
    R["rig_frames"]={I:[] for I in RG};R["inside"]=[];NV=unreal.PropertyAccessChangeNotifyMode.NEVER
    HO={"h":2}
    def hold(t):h_=HO["h"];return t if t<1.85 else 1.85 if t<1.85+h_ else t-h_ if t<3.55+h_ else 3.55 if t<3.55+2*h_ else t-2*h_      # 2 s on each turned pose
    AP=["external_forces.gravity_preloading","external_forces.air_drag","external_forces.gravity_vector","material_constraints.bend_constraint.solve_bend","material_constraints.bend_constraint.project_bend","material_constraints.bend_constraint.bend_stiffness","material_constraints.bend_constraint.bend_damping","material_constraints.stretch_constraint.stretch_stiffness","material_constraints.stretch_constraint.stretch_damping"]+["material_constraints.collision_constraint."+q_ for q_ in ("solve_collision","project_collision","collision_radius","strands_viscosity","static_friction","kinetic_friction")]+["strands_parameters."+q_ for q_ in ("strands_density","strands_smoothing","strands_thickness")]
    def afields(x):
        d={}
        for p_ in AP:
            v_=x
            try:
                for q_ in p_.split("."):v_=v_.get_editor_property(q_)
                d[p_]=v_.to_tuple() if isinstance(v_,unreal.Vector) else v_
            except Exception as e:say("cannot read",p_,str(e)[:60])
        return d
    def fields(o,p=""):
        d={}
        for n_ in dir(o):
            if n_.startswith("_"):continue
            try:v_=o.get_editor_property(n_)
            except Exception:continue
            if isinstance(v_,(bool,int,float,str)):d[p+n_]=v_
            elif isinstance(v_,unreal.Vector):d[p+n_]=v_.to_tuple()
            elif isinstance(v_,unreal.StructBase) and not isinstance(v_,unreal.RuntimeFloatCurve):d.update(fields(v_,p+n_+"."))
        return d
    def put(o,path,v):
        h_,_,t_=path.partition(".")
        if t_:q=o.get_editor_property(h_);put(q,t_,v);o.set_editor_property(h_,q)
        else:o.set_editor_property(h_,V(*v) if isinstance(v,list) else v)
    def apply_loose(tr):
        """component settings and per-group asset settings, without letting the editor rebuild anything"""
        for x in hp:x.set_component_tick_enabled(bool(tr.get("pd")))
        q=gc.get_editor_property("simulation_settings")
        for p_,v in {**(S["base"] if "base" in S else {}),**tr.get("comp",{})}.items():
            try:put(q,p_,list(v) if isinstance(v,tuple) else v)
            except Exception as e:say("cannot set",p_,str(e)[:80])
        gc.set_editor_property("simulation_settings",q,NV)
        ga=gc.get_editor_property("groom_asset");ph=ga.get_editor_property("hair_groups_physics")
        for i_,x in enumerate(ph):
            for p_,v in {**S["abase"][i_],**(tr.get("asset",{}) if S["abase"][i_]["material_constraints.bend_constraint.bend_stiffness"]<100 else {})}.items():
                if p_ in S["abase"][i_]:put(x,p_,list(v) if isinstance(v,tuple) else v)
            ph[i_]=x
        ga.set_editor_property("hair_groups_physics",ph,NV)
    say("anim mode after PD",bc.get_animation_mode(),fc.get_animation_mode());bc.set_animation_mode(unreal.AnimationMode.ANIMATION_SINGLE_NODE);pose(0);hp=a.get_components_by_class(unreal.HairPhysicsDirectorComponent);say("PD hair components",len(hp),"data",[x.get_editor_property("baked_data") for x in hp])
    st=lambda:(lambda q:dict(override=q.get_editor_property("override_settings"),sim=q.get_editor_property("solver_settings").get_editor_property("enable_simulation"),local=q.get_editor_property("simulation_setup").get_editor_property("local_simulation"),bone=q.get_editor_property("simulation_setup").get_editor_property("local_bone")))(gc.get_editor_property("simulation_settings"))
    for i in range(C["warm"]):
        pose(0)
        CB=unreal.ConstraintInstanceBlueprintLibrary;LM=unreal.AngularConstraintMotion.ACM_LIMITED;KK=lambda q,u:q if not isinstance(q,list) else q[0]+(q[1]-q[0])*u
        for I,(rc,gg) in RG.items():
            Z_=RCS[I]
            if i==10:
                cs=S[I]=rc.get_constraints(True)
                for j_,c_ in enumerate(cs):
                    ch=j_==len(cs)-1;u=j_/(len(cs)-1);sw=Z_["chain_swing"] if ch else Z_["swing"];CB.set_angular_limits(c_,LM,sw,LM,sw,LM,20. if ch else Z_["twist"]);CB.set_angular_soft_swing_limit_params(c_,False,0.,0.,0.,1.);CB.set_angular_soft_twist_limit_params(c_,False,0.,0.,0.,1.)
                    CB.set_angular_drive_mode(c_,unreal.AngularDriveMode.SLERP);CB.set_angular_drive_params(c_,Z_["chain_k"] if ch else KK(Z_["k"],u)*Z_["settle"],Z_["chain_d"] if ch else KK(Z_["d"],u)*Z_["settle"]**.5,0.);CB.set_orientation_drive_slerp(c_,True);CB.set_angular_velocity_drive_slerp(c_,True);CB.set_disable_collision(c_,True)
                bn=R["rigs"][I]["bones"];rc.set_all_bodies_below_simulate_physics(bn[1],True,True);rc.set_all_bodies_below_physics_blend_weight(bn[1],1.,False,True);say("braid",I,"joints",len(cs),"simulating",[rc.is_simulating_physics(b) for b in (bn[0],bn[1],"rb_chain")],"mass",round(rc.get_mass(),2))
            if i==Z_["relax_at"]:[CB.set_angular_drive_params(c_,KK(Z_["k"],j_/(len(S[I])-1)),KK(Z_["d"],j_/(len(S[I])-1)),0.) for j_,c_ in enumerate(S[I][:-1])]
        if i%10==0:[x.capture_component2d.capture_scene() for x in cams.values()]
        yield
    pas=[(n,p.get_name() if p else None,count(p,c)) for n,p,c in (("groom",gc.get_editor_property("physics_asset"),fc),)+tuple((x.get_name(),x.get_editor_property("physics_asset_override") or x.get_skinned_asset().get_editor_property("physics_asset"),x) for x in (fc,bc,tc))]
    say("collider counts (box, sphere, capsule)",pas)
    used=sum(pas[0][2]);took=[]                       # the plugin's own rule: head first, whole bodies, under 100
    for n,p,c in sorted(pas[2:],key=lambda q:q[0]!=pas[1][0]):
        if sum(c) and used+sum(c)<100:used+=sum(c);took.append(n)
    say("by the plugin's rule: groom asset",pas[0][1],"plus",took,"=",used,"shapes; skipped",[q for q in pas[2:] if q[0] not in took and sum(q[2])])
    def shapes(p):return {str(n):q for n in PE.get_all_body_names(p) for q in [sum(PE.get_primitive_count(p,PE.find_body_index(p,n),k_) for k_ in (unreal.AggCollisionShape.SPHYL,unreal.AggCollisionShape.SPHERE,unreal.AggCollisionShape.BOX))] if q}
    gp=gc.get_editor_property("physics_asset");R["kept"]=dict(groom=(gp.get_name() if gp else None,shapes(gp) if gp else {}))
    try:
        for x in gc.get_editor_property("collision_components"):q=x.get_editor_property("physics_asset_override") or x.get_skinned_asset().get_editor_property("physics_asset");R["kept"][x.get_class().get_name()+" "+x.get_skinned_asset().get_name()]=(q.get_name(),shapes(q))
    except Exception as e:say("collision components:",str(e)[:200])
    say("hair touches",[(k_,q[0],sum(q[1].values())) for k_,q in R["kept"].items()]);hg=hp[0].get_editor_property("baked_data").get_editor_property("hair_gathers");R["reach"]=hg.export_text();say("longest strand",hg.get_editor_property("longest_strand_cm"),"scalp",hg.get_editor_property("median_scalp_radius_cm"))
    say("bodies agree, head height",rb.get_socket_location("head").z,bc.get_socket_location("head").z)
    say("start",st(),stiff(gc.get_editor_property("groom_asset")),"head",fc.get_socket_location("head"));R["track"]=[]
    try:say("niagara",[(n.get_asset() and n.get_asset().get_name(),n.is_active()) for n in gc.get_editor_property("niagara_components")])
    except Exception as e:say("niagara list:",str(e)[:100])
    S["abase"]=[afields(x) for x in gc.get_editor_property("groom_asset").get_editor_property("hair_groups_physics")];R["abase"]=S["abase"];S["base"]=fields(gc.get_editor_property("simulation_settings"));R["base"]=S["base"]
    hb=fc.get_socket_transform("head");say("bones in the face mesh",[(b_,fc.get_bone_index(b_)) for b_ in ("root","pelvis","spine_03","spine_05","neck_01","head")],"head axes",[[round(q_,3) for q_ in unreal.MathLibrary.transform_direction(hb,V(*e_)).to_tuple()] for e_ in ((1,0,0),(0,1,0),(0,0,1))])
    say("cloth contact",SL.get_console_variable_int_value("PhysicsDirector.Hair.ClothContact"),"radius",SL.get_console_variable_float_value("PhysicsDirector.Hair.ClothContact.Radius"),"friction",SL.get_console_variable_float_value("PhysicsDirector.Hair.ClothContact.Friction"),"override",gc.get_editor_property("simulation_settings").get_editor_property("override_settings"))
    pc_=unreal.GameplayStatics.get_player_controller(w,0);pc_.set_view_target_with_blend(cams["f"],0);cmd("fov 32",w)
    for tr_ in C.get("trials",[]):
        nm=tr_["name"];HO["h"]=tr_.get("hold",2);f_=f"{OUT}/{nm}.bin";TN["k"]=tr_.get("tilt",0);apply_loose(tr_)
        if os.path.exists(f_):os.remove(f_)
        for k_ in range(tr_.get("warm",150)):
            if k_ in (1,4):q=gc.get_editor_property("simulation_settings");put(q,"simulation_setup.reset_simulation",k_==1);gc.set_editor_property("simulation_settings",q,NV)
            pose(0);yield
        fr=[]
        for k_ in range(int((C.get("span",8.6)+2*HO["h"]-4)*60)):
            t_=.7+k_/60;pose(hold(t_));yield
            if k_%30==0:unreal.log(f"[MARK] {nm} {t_:.2f}")
            if k_%C.get("dump",3)==0:fr.append((t_,guides(gc,f_),tr(fc.get_socket_transform("head")),tr(bc.get_socket_transform("spine_05")),gc.get_editor_property("simulation_settings").get_editor_property("simulation_setup").get_editor_property("local_bone")))
        R.setdefault("trials",{})[nm]=dict(frames=fr,used=fields(gc.get_editor_property("simulation_settings")),asset=[afields(x) for x in gc.get_editor_property("groom_asset").get_editor_property("hair_groups_physics")],cfg=tr_);say("trial",nm,len(fr),fr[0][1:2]);dump()
    HO["h"]=2
    if C.get("trials") and C["seconds"]<1:LL.editor_request_end_play();yield from (None for _ in range(60));return
    if C.get("fix"):
        apply_loose(C["fix"])
        for _ in range(120):pose(0);yield
    if C.get("timing"):
        import time
        pc=unreal.GameplayStatics.get_player_controller(w,0);place(cams["f"],C["views"]["f"]);pc.set_view_target_with_blend(cams["f"],0);cmd("fov 32",w);yield
        vs=pc.get_viewport_size();pct=100*1920/vs[0];[cmd(c_,w) for c_ in ("t.MaxFPS 0","r.VSync 0",f"r.ScreenPercentage {pct}","r.SecondaryScreenPercentage.GameViewport 100","r.GPUCsvStatsEnabled 1","r.DynamicRes.OperationMode 0","r.ProfileGPU.ShowUI 0")]
        say("viewport",vs,"screen percentage",pct,"camera",pc.player_camera_manager.get_camera_location(),"fov",pc.player_camera_manager.get_fov_angle());golds=[by[n] for q in R["rigs"].values() for n in q["gold"]]+([by[R["vine"]]] if IDS else []);T0=time.time();HG=gc.get_editor_property("groom_asset");BA=gc.get_editor_property("binding_asset");R["timing"]=[]
        def braids(on):
            for I,(rc,gg) in RG.items():
                gg.set_groom_asset(RIG[I][0] if on else None);rc.set_collision_enabled(CE.QUERY_AND_PHYSICS if on else CE.NO_COLLISION);bn=R["rigs"][I]["bones"];rc.set_all_bodies_below_simulate_physics(bn[1],on,True);rc.set_component_tick_enabled(on)
            rb.set_collision_enabled(CE.QUERY_AND_PHYSICS if on and IDS else CE.NO_COLLISION);rb.set_component_tick_enabled(on)
        def rest(on):gc.set_groom_asset(HG if on else None);on and gc.set_binding_asset(BA);[x.set_component_tick_enabled(on) for x in hp]
        for nm,step in (("everything",None),("no gold",lambda:[x.set_visibility(False) for x in golds]),("no gold, no braids",lambda:braids(False)),("Tina alone",lambda:rest(False)),("loose hair back",lambda:rest(True)),("everything again",lambda:(braids(True),[x.set_visibility(True) for x in golds]))):
            if step:step()
            for part,n in (("settle",240),("run",600)):
                if part=="run":cmd("csvprofile start",w)
                t0=time.time()
                for _ in range(n):pose(1+(time.time()-T0)%3.4);yield
                if part=="run":R["timing"].append((nm,n,round((time.time()-t0)/n*1000,3)));cmd("csvprofile stop",w)
            for _ in range(60):pose(1);yield
            if nm in ("everything","Tina alone"):unreal.AutomationLibrary.take_high_res_screenshot(1920,1080,OUT+"/"+nm.replace(" ","_")+".png")
            say("PROFILE",nm);cmd("ProfileGPU",w)
            for _ in range(40):yield
            say("timed",R["timing"][-1])
        LL.editor_request_end_play();yield from (None for _ in range(60));return
    try:
        for i_,m_ in enumerate(tc.get_materials()):
            for x_ in unreal.MaterialEditingLibrary.get_material_used_textures(m_.get_base_material()) if m_ else []:
                try:x_.set_force_mip_levels_to_be_resident(600.,0);say("tunic texture",i_,m_.get_name(),x_.get_name(),x_.blueprint_get_size_x())
                except Exception as e:say("tunic texture skipped",x_ and x_.get_name(),str(e)[:120])
    except Exception as e:say("tunic textures:",str(e)[:200])
    for _ in range(20):yield
    N=int(C["seconds"]*C["fps"]);k=0
    for i in range(N):
        pose(hold(i/C["fps"]) if C.get("holds") else i/C["fps"]);yield
        if i%30==0:unreal.log(f"[MARK] film {i/C['fps']:.2f}")
        if i%C.get("filmdump",6)==0:R.setdefault("trials",{}).setdefault("film",dict(frames=[]))["frames"].append((i/C["fps"],guides(gc,OUT+"/film.bin"),tr(fc.get_socket_transform("head")),tr(bc.get_socket_transform("spine_05")),"head"))
        if i%C["every"]==0:
            for I,(rc,gg) in RG.items():R["rig_frames"][I].append([[tr(rc.get_socket_transform(b)) for b in R["rigs"][I]["bones"]],[tr(by[n].get_world_transform()) for n in R["rigs"][I]["gold"]]])
            for v,x in cams.items():x.capture_component2d.capture_scene();unreal.RenderingLibrary.export_render_target(w,RT[v],OUT,f"{v}_{k:04d}.png")
            k+=1
        if i%30==0:
            o,e,_=SL.get_component_bounds(gc);R["track"].append((i,st(),[round(x,1) for x in (o-e).to_tuple()+(o+e).to_tuple()],[round(x,1) for x in fc.get_socket_location("head").to_tuple()]))
        if C.get("measure") and i%C["measure"]==0:
            row=[i]
            for n,x in (("body",bc),("tunic",tc)):
                m=AG.measure_hair_inside_body(gc,x);d={}
                for b_,q in zip(m.get_editor_property("bones"),m.get_editor_property("depths_cm")):d.setdefault(str(b_),[]).append(q)
                row.append([n,m.get_editor_property("num_points"),{k_:(len(q),round(max(q),2),round(sum(q)/len(q),2)) for k_,q in d.items()},round(m.get_editor_property("large_sway_cm"),1)])
            R["inside"].append(row)
        if i in C["diag"]:
            r=AG.inspect_groom_data_optics(gc,None,256,"");R[f"diag_{i}"]={n:r.get_editor_property(n) for n in ("read_actual_gpu_strand_vram","max_strand_step_length_cm","exploded_strand_segment_count","detached_scalp_root_count","max_scalp_root_distance_mm","interior_skull_penetrating_point_count","max_interior_skull_penetration_mm","summary_log")};dump()
    if not C.get("profile",True):LL.editor_request_end_play();yield from (None for _ in range(30));return
    x=cams["b"].capture_component2d;x.set_editor_property("texture_target",BIG);x.set_editor_property("fov_angle",40);cmd("r.ProfileGPU.ShowUI 0",w)
    pc=unreal.GameplayStatics.get_player_controller(w,0);pc.set_view_target_with_blend(cams["b"],0);cmd("r.ScreenPercentage 200",w);cmd("r.SecondaryScreenPercentage.GameViewport 100",w);cmd("fov 32",w)
    for _ in range(40):pose(C["seconds"]);yield
    say("view",pc.get_viewport_size(),pc.player_camera_manager.get_camera_location(),pc.player_camera_manager.get_fov_angle())
    for _ in range(3):
        say("PROFILE");cmd("ProfileGPU",w)
        for _ in range(12):yield
    unreal.AutomationLibrary.take_high_res_screenshot(1920,1080,OUT+"/view.png")
    for _ in range(20):yield
    say("frames",k,"anim mode switched back",S.get("sw",0));LL.editor_request_end_play()
    for _ in range(60):yield
def tick(dt):
    try:next(G);return
    except StopIteration:say("done")
    except Exception:
        if LL.is_in_play_in_editor():LL.editor_request_end_play()
        R["err"]=traceback.format_exc();unreal.log_error("[MOVE] "+R["err"])
    unreal.unregister_slate_post_tick_callback(h);dump()
    with open(OUT+"/finished.tmp","w",encoding="utf-8") as f:f.write("failed\n"+R["err"] if "err" in R else "ok")
    os.replace(OUT+"/finished.tmp",OUT+"/finished")
    if "LIVE" in globals():LIVE["busy"]=False
    else:SL.quit_editor()
G=main();h=unreal.register_slate_post_tick_callback(tick)
