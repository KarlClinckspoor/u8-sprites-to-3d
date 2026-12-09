import bpy, sys, math, mathutils, os
out=sys.argv[-1]; fbx=sys.argv[-2]; S=float(os.environ.get('UPP','0.0484'))/4; R=512
os.makedirs(out,exist_ok=True)
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.fbx(filepath=fbx)
sc=bpy.context.scene; src=bpy.data.objects['camera01']
cd=bpy.data.cameras.new('o'); cam=bpy.data.objects.new('O',cd); sc.collection.objects.link(cam)
cd.type='ORTHO'; cd.ortho_scale=R*S; cd.clip_start=0.01; cd.clip_end=1000; sc.camera=cam
for o in sc.objects:
    if o.type=='LIGHT': o.hide_render=True
sc.render.engine='BLENDER_WORKBENCH'; sh=sc.display.shading
sh.light=os.environ.get('LIGHT','FLAT'); sh.color_type=os.environ.get('COLOR','SINGLE'); sh.single_color=(1,1,1)
sc.render.resolution_x=sc.render.resolution_y=R; sc.render.film_transparent=True
sc.view_settings.view_transform='Standard'
sc.render.image_settings.color_mode='RGBA'
for n in range(80):
    t=1+n*25/30
    sc.frame_set(int(t), subframe=t-int(t))
    body=bpy.data.objects['Object03'].matrix_world.translation
    if n==0: b0=body.copy()
    cam.matrix_world=src.matrix_world.copy(); cam.location=cam.matrix_world.translation+(body-b0)
    # project world origin (ground under the model's start point) to know where things land
    sc.render.filepath=f"{out}/n{n:02d}.png"; bpy.ops.render.render(write_still=True)
# record the camera per frame and the screen position of a fixed world point
import json; info=[]
from bpy_extras.object_utils import world_to_camera_view
for n in range(80):
    t=1+n*25/30; sc.frame_set(int(t), subframe=t-int(t)); cam.matrix_world=src.matrix_world.copy()
    tg=bpy.data.objects['camera01.target'].matrix_world.translation
    c=cam.matrix_world.translation; d=tg-c
    az=math.degrees(math.atan2(c.x-tg.x, -(c.y-tg.y)))
    p=world_to_camera_view(sc,cam,mathutils.Vector((0.84,-0.16,-0.7)))
    info.append({'n':n,'az':round(az,2),'ref':[p.x*R,(1-p.y)*R]})
json.dump({'unitsPerPx':S,'res':R,'frames':info},open(f"{out}/info.json",'w'),indent=1)
