"""Export the Avatar's rigid parts: local mesh, parent, and each part's transform relative to its
parent for every original frame (and world matrices), for the pose fitting (fit_pose.py)."""
import bpy, sys, numpy as np
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.fbx(filepath=sys.argv[-2]); out=sys.argv[-1]
sc=bpy.context.scene
def at(n): t=1+n*25/30; sc.frame_set(int(t), subframe=t-int(t))
objs=[o for o in sc.objects if o.type in ('MESH','EMPTY') and not o.name.startswith(('camera','Light','Dummy0','Grip'))]
names=[o.name for o in objs]
parent=[names.index(o.parent.name) if o.parent and o.parent.name in names else -1 for o in objs]
at(0); b0=bpy.data.objects['Object03'].matrix_world.translation.copy()
W=np.zeros((80,len(objs),4,4))
for n in range(80):
    at(n)
    for i,o in enumerate(objs): W[n,i]=np.array(o.matrix_world)
d={'names':np.array(names),'parent':np.array(parent),'world':W,'b0':np.array(b0)}
dg=bpy.context.evaluated_depsgraph_get()
for i,o in enumerate(objs):
    if o.type!='MESH': continue
    e=o.evaluated_get(dg); m=e.to_mesh(); m.calc_loop_triangles()
    V=np.array([v.co[:] for v in m.vertices]); T=np.array([t.vertices[:] for t in m.loop_triangles])
    d[f'V_{i}']=V; d[f'T_{i}']=T
    d[f'M_{i}']=np.array([t.material_index for t in m.loop_triangles])
    d[f'MN_{i}']=np.array([s.material.name if s.material else '' for s in o.material_slots] or [''])
    e.to_mesh_clear()
np.savez(out,**d); print("parts",len(objs))
