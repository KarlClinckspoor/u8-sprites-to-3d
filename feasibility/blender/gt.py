import bpy, sys, numpy as np, bmesh
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.fbx(filepath=sys.argv[-2]); out=sys.argv[-1]
sc=bpy.context.scene; dg=bpy.context.evaluated_depsgraph_get()
def at(n): t=1+n*25/30; sc.frame_set(int(t), subframe=t-int(t))
at(0); b0=bpy.data.objects['Object03'].matrix_world.translation.copy()
res={}
for j in range(9):
    n=1+((j+1)%9); at(n); dg=bpy.context.evaluated_depsgraph_get()
    off=bpy.data.objects['Object03'].matrix_world.translation-b0
    tris=[]
    for o in sc.objects:
        if o.type!='MESH': continue
        e=o.evaluated_get(dg); m=e.to_mesh(); m.calc_loop_triangles()
        V=np.array([(o.matrix_world@v.co)-off for v in m.vertices]); T=np.array([t.vertices[:] for t in m.loop_triangles])
        if len(T): tris.append(V[T])
        e.to_mesh_clear()
    res[f'pose{j}']=np.concatenate(tris).astype(np.float32)
    tg=bpy.data.objects['camera01.target'].matrix_world.translation
    res[f'off{j}']=np.array(off); 
np.savez(out,**res)
print("done", {k:v.shape for k,v in res.items() if k.startswith('pose')})
