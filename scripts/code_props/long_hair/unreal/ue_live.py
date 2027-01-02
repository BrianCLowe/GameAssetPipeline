"""Runs inside Unreal: films each time HAIR_WORK/live/next.txt says 'TAG conf.json'. 'quit' or 15 idle minutes ends the editor. film.py drives it.
live/alive is touched every two seconds, so that film.py notices when the editor is gone."""
import unreal,os,time,traceback
H=os.environ["HAIR_WORK"].replace("\\","/").rstrip("/");S=os.environ["HAIR_SCRIPTS"].replace("\\","/").rstrip("/");L={"busy":False};Q={"t":time.time(),"alive":0}
def failed(tag):
    d=H+"/shots/"+tag;os.makedirs(d,exist_ok=True)
    with open(d+"/finished.tmp","w",encoding="utf-8") as f:f.write("failed\n"+traceback.format_exc())
    os.replace(d+"/finished.tmp",d+"/finished")
def poll(dt):
    if time.time()-Q["alive"]>2:
        Q["alive"]=time.time()
        with open(H+"/live/alive","w") as f:f.write(str(Q["alive"]))
    if L["busy"]:Q["t"]=time.time();return
    f=H+"/live/next.txt"
    if os.path.exists(f):
        c=open(f).read().split();os.remove(f);Q["t"]=time.time()
        if c[0]=="quit":unreal.unregister_slate_post_tick_callback(P);unreal.SystemLibrary.quit_editor();return
        os.environ["TAG"],os.environ["CONF"]=c[:2];L["busy"]=True;unreal.log("[MOVE] === "+" ".join(c))
        try:exec(compile(open(S+"/"+(c[2] if len(c)>2 else "ue_film.py"),encoding="utf-8").read(),"film","exec"),{"LIVE":L,"__name__":"film"})
        except Exception:unreal.log_error("[MOVE] "+traceback.format_exc());failed(c[0]);L["busy"]=False
    elif time.time()-Q["t"]>900:unreal.unregister_slate_post_tick_callback(P);unreal.SystemLibrary.quit_editor()
P=unreal.register_slate_post_tick_callback(poll);unreal.log("[MOVE] live")
