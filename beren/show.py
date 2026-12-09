"""Blender: import a coloured PLY, export GLB, render a turntable strip (vertex colours, flat light)."""
import bpy, sys, math, mathutils, os
ply, out = sys.argv[-2], sys.argv[-1]
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.wm.ply_import(filepath=ply)
ob = bpy.context.selected_objects[0]; bpy.ops.object.shade_smooth()
mat = bpy.data.materials.new('vc'); mat.use_nodes = True
nt = mat.node_tree; bsdf = nt.nodes['Principled BSDF']; ca = nt.nodes.new('ShaderNodeVertexColor')
ca.layer_name = ob.data.color_attributes[0].name; nt.links.new(ca.outputs['Color'], bsdf.inputs['Base Color'])
bsdf.inputs['Roughness'].default_value = 0.8; ob.data.materials.append(mat)
bpy.ops.export_scene.gltf(filepath=out + '.glb', export_format='GLB', use_selection=False)
sc = bpy.context.scene; sc.render.engine = 'BLENDER_WORKBENCH'
sh = sc.display.shading; sh.light = 'STUDIO'; sh.color_type = 'VERTEX'
sc.view_settings.view_transform = 'Standard'; sc.render.film_transparent = True
sc.render.resolution_x, sc.render.resolution_y = 300, 420
cam = bpy.data.objects.new('C', bpy.data.cameras.new('C')); sc.collection.objects.link(cam); sc.camera = cam
cam.data.type = 'ORTHO'
bb = [ob.matrix_world @ mathutils.Vector(c) for c in ob.bound_box]
ctr = sum(bb, mathutils.Vector()) / 8; cam.data.ortho_scale = (max(b.z for b in bb) - min(b.z for b in bb)) * 1.15
for i, (az, el) in enumerate([(0, 10), (45, 10), (90, 10), (135, 10), (180, 10), (270, 10), (30, 50)]):
    a, e = math.radians(az), math.radians(el)
    v = mathutils.Vector((math.sin(a) * math.cos(e), -math.cos(a) * math.cos(e), math.sin(e)))
    cam.location = ctr + v * 10; cam.rotation_euler = (-v).to_track_quat('-Z', 'Y').to_euler()
    sc.render.filepath = f'{out}_tt{i}.png'; bpy.ops.render.render(write_still=True)
