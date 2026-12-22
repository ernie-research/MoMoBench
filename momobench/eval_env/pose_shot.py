# -*- coding: utf-8 -*-
"""pose_check 的近景渲染 (V3.1.8-dev, 11-26). argv: -- spec.json out_prefix
spec: {"shots": [{"tag", "arm", "frame", "focus": [骨名...], "chest": 骨名|null, "fw": [x,y,z] (骨架静息系前方)}]}
每个 shot 出 4 张 480x480 Workbench 图(材质色): 全身 正面/侧面, 关注骨附近 正面/侧面.
正面 = 胸骨当前姿态把静息前方转到的世界方向(没有胸骨用骨架物体朝向). 只显示这个角色的网格
(父级链/骨架修改器归它的, 加上中心落在角色包围盒内且比角色小的件, 如脸部面罩), 其余隐藏, 避免道具/场景挡住.
写 <out_prefix>_<tag>_<i>.png, 打印 SHOT_OK n.
"""
import bpy, sys, os, json, math
from mathutils import Vector

a = sys.argv[sys.argv.index("--") + 1:]
spec, pre = json.load(open(a[0])), a[1]
sc = bpy.context.scene


def owned(o, arm):
    p = o
    while p:
        if p == arm:
            return True
        p = p.parent
    return any(m.type == "ARMATURE" and m.object == arm for m in o.modifiers)


def box(objs, dg):
    pts = []
    for o in objs:
        e = o.evaluated_get(dg)
        pts += [e.matrix_world @ Vector(c) for c in e.bound_box]
    lo = Vector((min(p.x for p in pts), min(p.y for p in pts), min(p.z for p in pts)))
    hi = Vector((max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts)))
    return lo, hi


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
sc.render.resolution_x = sc.render.resolution_y = int(os.environ.get("B3_POSE_RES", "1024"))
sc.render.resolution_percentage = 100
if sc.world is None:
    sc.world = bpy.data.worlds.new("probe_world")
cd = bpy.data.cameras.new("pose_cam")
cam = bpy.data.objects.new("pose_cam", cd)
sc.collection.objects.link(cam)
sc.camera = cam
cd.lens = 50
# Workbench 材质色读 diffuse_color; 只在节点里设了底色的材质会是灰的, 这里临时抄过来(不存盘)
for m in bpy.data.materials:
    try:
        bsdf = next((n for n in (m.node_tree.nodes if m.use_nodes and m.node_tree else []) if n.type == "BSDF_PRINCIPLED"), None)
        if bsdf is not None and not bsdf.inputs["Base Color"].is_linked:
            m.diffuse_color = tuple(bsdf.inputs["Base Color"].default_value)
    except Exception:
        pass
meshes = [o for o in sc.objects if o.type == "MESH"]
orig = {o.name: o.hide_render for o in meshes}
n = 0
for s in spec["shots"]:
    arm = bpy.data.objects.get(s["arm"])
    if arm is None:
        continue
    sc.frame_set(int(s["frame"]))
    dg = bpy.context.evaluated_depsgraph_get()
    own = [o for o in meshes if owned(o, arm) and o.visible_get() and not orig[o.name]]
    if not own:
        continue
    lo, hi = box(own, dg)
    R0 = (hi - lo).length / 2
    extra = []
    for o in meshes:
        if o in own or not o.visible_get() or orig[o.name]:
            continue
        l2, h2 = box([o], dg)
        c = (l2 + h2) / 2
        if all(lo[i] - 0.05 * R0 <= c[i] <= hi[i] + 0.05 * R0 for i in range(3)) and (h2 - l2).length < R0:
            extra.append(o)
    show = set(own + extra)
    for o in meshes:
        o.hide_render = o not in show
    W = arm.matrix_world
    pb = arm.pose.bones
    fw = Vector(s["fw"])
    ch = s.get("chest")
    if ch and ch in pb:
        Cm = pb[ch].matrix.to_3x3().normalized() @ arm.data.bones[ch].matrix_local.to_3x3().inverted()
        fw = Cm @ fw
    f = W.to_3x3() @ fw
    if ch and ch in pb and Vector((f.x, f.y)).length < 0.5 * f.length:     # 胸骨转平(爬/俯身): 胸骨竖直轴的水平投影才是朝向
        f = W.to_3x3() @ (Cm @ Vector((0, 0, 1)))
    f = Vector((f.x, f.y, 0))
    f = f.normalized() if f.length > 1e-6 else Vector((0, -1, 0))
    side = Vector((-f.y, f.x, 0))
    fp = [W @ pb[b].head for b in s.get("focus", []) if b in pb] + [W @ pb[b].tail for b in s.get("focus", []) if b in pb]
    C, R = (lo + hi) / 2, R0
    targets = [(C, R, "body")]
    if fp:
        fl = Vector((min(p.x for p in fp), min(p.y for p in fp), min(p.z for p in fp)))
        fh = Vector((max(p.x for p in fp), max(p.y for p in fp), max(p.z for p in fp)))
        targets.append(((fl + fh) / 2, max((fh - fl).length / 2 * 1.6, 0.22 * R0), "focus"))
    i = 0
    for tc, tr, _ in targets:
        for d in (f, side):
            v = (d + Vector((0, 0, 0.2))).normalized()
            cam.location = tc + v * tr * 3.0
            cam.rotation_euler = (tc - cam.location).to_track_quat("-Z", "Y").to_euler()
            cd.clip_start, cd.clip_end = tr * 0.02, tr * 60
            sc.render.filepath = "%s_%s_%d.png" % (pre, s["tag"], i)
            bpy.ops.render.render(write_still=True)
            i += 1
            n += 1
for o in meshes:
    o.hide_render = orig[o.name]
print("SHOT_OK", n)
