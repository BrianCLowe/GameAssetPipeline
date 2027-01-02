"""Put the parts into Blender, one object per moving piece, one material slot each. Turns the car to face +X."""
import bpy, numpy as np
def to_blender(parts, mats, turn=True):
    objs = {}; names = list(dict.fromkeys(p[0] for p in parts)); out = []
    for nm in names:
        ps = [p for p in parts if p[0] == nm]; ml = list(dict.fromkeys(p[1] for p in ps)); V, N, UV, F3, MI, o = [], [], [], [], [], 0
        for _, m, v, f, n, uv in ps:
            f = f if f.shape[1] == 3 else np.vstack([f[:, :3], f[:, [0, 2, 3]]]); a = np.linalg.norm(np.cross(v[f[:, 1]]-v[f[:, 0]], v[f[:, 2]]-v[f[:, 0]]), axis=1); f = f[a > 1e-10]
            V.append(v); N.append(n); UV.append(uv); F3.append(f+o); MI.append(np.full(len(f), ml.index(m))); o += len(v)
        V, N, UV, F3, MI = map(np.concatenate, (V, N, UV, F3, MI)); piv = np.zeros(3)
        if turn: V = (V-[2.24, 0, 0])*[-1, -1, 1]; N = N*[-1, -1, 1]
        if nm.startswith('Wheel'): piv = (V.max(0)+V.min(0))/2; V = V-piv
        me = bpy.data.meshes.new(nm); me.vertices.add(len(V)); me.vertices.foreach_set('co', V.astype(np.float32).ravel()); me.loops.add(len(F3)*3); me.loops.foreach_set('vertex_index', F3.ravel().astype(np.int32)); me.polygons.add(len(F3)); me.polygons.foreach_set('loop_start', np.arange(0, len(F3)*3, 3, dtype=np.int32)); me.polygons.foreach_set('material_index', MI.astype(np.int32)); me.update(calc_edges=True)
        ul = me.uv_layers.new(name='UVMap'); ul.data.foreach_set('uv', UV[F3.ravel()].astype(np.float32).ravel()); me.polygons.foreach_set('use_smooth', np.ones(len(F3), bool)); L = np.linalg.norm(N, axis=1, keepdims=True); N = np.where(L > .5, N/np.maximum(L, 1e-9), [0, 0, 1.]); me.normals_split_custom_set(N[F3.ravel()].tolist())
        for m in ml: me.materials.append(mats[m])
        ob = bpy.data.objects.new(nm, me); ob.location = piv; bpy.context.scene.collection.objects.link(ob); out.append(ob)
    return out
