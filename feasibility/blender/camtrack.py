import bpy, sys, math, mathutils
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.fbx(filepath=sys.argv[-1])
sc=bpy.context.scene; cam=bpy.data.objects['camera01']; tgt=bpy.data.objects['camera01.target']
body=bpy.data.objects['Object03']; lf=bpy.data.objects['GLfoot']; rf=bpy.data.objects['GRfoot']
for f in range(1,70):
    sc.frame_set(f)
    c=cam.matrix_world.translation; t=tgt.matrix_world.translation; d=t-c
    az=math.degrees(math.atan2(c.x-t.x, -(c.y-t.y))); el=math.degrees(math.atan2(-d.z, math.hypot(d.x,d.y)))
    b=body.matrix_world.translation
    print(f"F{f:2d} camAz={az:7.1f} el={el:5.2f} dist={d.length:6.1f} tgt=({t.x:5.2f},{t.y:5.2f},{t.z:5.2f}) body=({b.x:5.2f},{b.y:5.2f},{b.z:5.2f}) feetZ=({lf.matrix_world.translation.z:5.2f},{rf.matrix_world.translation.z:5.2f}) bodyRotZ={math.degrees(body.matrix_world.to_euler().z):6.1f}")
