# -*- coding: utf-8 -*-
"""cloth_check 的近景渲染 (V3.1.8-dev, 11-26). argv: -- spec.json out_prefix
spec: {"shots": [{"tag", "frame", "part", "roof"}]}; 每个 shot 只显示 布件 + 它上方的顶 两个物体,
Workbench 材质色, 4 个方位 (仰角 35% / 高俯视) 各一张 480x360. 写 <out_prefix>_<tag>_<i>.png, 打印 CSHOT_OK n.
"""
import bpy, sys, json, math
from mathutils import Vector

a = sys.argv[sys.argv.index("--") + 1:]
spec, pre = json.load(open(a[0])), a[1]
sc = bpy.context.scene
sc.render.engine = "BLENDER_WORKBENCH"
sh = sc.display.shading
sh.light, sh.color_type = "STUDIO", "MATERIAL"
sh.show_shadows, sh.show_cavity = False, True
try:
    sc.render.image_settings.media_type = "IMAGE"
except Exception:
    pass
sc.render.image_settings.file_format = "PNG"
sc.render.film_transparent = False
sc.render.resolution_x, sc.render.resolution_y, sc.render.resolution_percentage = 480, 360, 100
if sc.world is None:
    sc.world = bpy.data.worlds.new("probe_world")
for m in bpy.data.materials:
    try:
        bsdf = next((n for n in (m.node_tree.nodes if m.use_nodes and m.node_tree else []) if n.type == "BSDF_PRINCIPLED"), None)
        if bsdf is not None and not bsdf.inputs["Base Color"].is_linked:
            m.diffuse_color = tuple(bsdf.inputs["Base Color"].default_value)
    except Exception:
        pass
cd = bpy.data.cameras.new("cloth_cam")
cam = bpy.data.objects.new("cloth_cam", cd)
sc.collection.objects.link(cam)
sc.camera = cam
cd.lens = 35
meshes = [o for o in sc.objects if o.type == "MESH"]
orig = {o.name: o.hide_render for o in meshes}
n = 0
for s in spec["shots"]:
    keep = [bpy.data.objects.get(s["part"]), bpy.data.objects.get(s["roof"])]
    if None in keep:
        continue
    sc.frame_set(int(s["frame"]))
    dg = bpy.context.evaluated_depsgraph_get()
    for o in meshes:
        o.hide_render = o not in keep
    pts = []
    for o in keep:
        e = o.evaluated_get(dg)
        pts += [e.matrix_world @ Vector(c) for c in e.bound_box]
    C = sum(pts, Vector()) / len(pts)
    R = max((p - C).length for p in pts) or 1.0
    cd.clip_start, cd.clip_end = R * 0.01, R * 60
    for i, (az, el) in enumerate(((20, 0.35), (110, 0.35), (200, 0.35), (290, 1.2))):
        d = Vector((math.cos(math.radians(az)), math.sin(math.radians(az)), el)).normalized()
        cam.location = C + d * R * 2.4
        cam.rotation_euler = (C - cam.location).to_track_quat("-Z", "Y").to_euler()
        sc.render.filepath = "%s_%s_%d.png" % (pre, s["tag"], i)
        bpy.ops.render.render(write_still=True)
        n += 1
for o in meshes:
    o.hide_render = orig[o.name]
print("CSHOT_OK", n)
