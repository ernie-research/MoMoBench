# -*- coding: utf-8 -*-
"""部件脱离 probe (V3.1.8-dev, 11-26, Blender, 确定性). argv: -- cdir
找"静息时贴在角色身上、动画里没跟着走"的刚体件: 头盔/眼睛/纽扣/手持工具等单独物体, 既没有骨架修改器、也没挂到骨头上
(或只挂在骨架物体本身), 角色动起来它留在原地或只跟根走。
  角色 = 带骨架修改器的网格(按骨架分组), 尺寸 = 首帧蒙皮网格包围盒对角线 S
  候选 = 可见网格: 不归这个骨架变形, 父链上没有 BONE 父级, 自身/父链没有动画和约束(有动画的是故意动的道具), 尺寸 < .35 S,
         首帧到蒙皮网格最近距离 < .02 S
  锚骨 = 离候选最近的蒙皮顶点的最大权重骨
  每个采样帧: 预测位置 = 锚骨当前变换 @ 锚骨首帧变换^-1 @ 候选首帧角点; 偏差 = 实际角点到预测的平均距离
  脱离: 最大偏差 > .06 S 且 > .5 × 锚骨带动的位移 (跟一半不算)
有候选时为每个候选渲 2 张 Workbench 图(首帧 / 偏差最大帧, 候选染红, 其余灰), 写 cdir/detach/; 结果 cdir/detach.json
"""
import bpy, sys, json, os, math
from mathutils import Vector, kdtree
from mathutils.bvhtree import BVHTree

cdir = sys.argv[sys.argv.index("--") + 1]
sc = bpy.context.scene
fs, fe = sc.frame_start, sc.frame_end
NS, MAXV, MAXC = 40, 20000, 4
out = {"arms": [], "cands": [], "detached": []}


def chain(o):
    p = o
    while p:
        yield p
        p = p.parent


def animated(o):
    for p in chain(o):
        ad = p.animation_data
        if ad:
            # Visibility animation opens/closes windows; it is not intentional prop motion.
            def moving_action(action):
                if action is None:
                    return False
                curves = getattr(action, "fcurves", None)
                if curves is None:
                    curves = [fc for layer in action.layers for strip in layer.strips
                              for bag in getattr(strip, "channelbags", []) for fc in bag.fcurves]
                return any(fc.data_path not in {"hide_render", "hide_viewport"} for fc in curves)
            if (moving_action(ad.action) or any(moving_action(s.action) for t in ad.nla_tracks for s in t.strips)
                    or any(fc.data_path not in {"hide_render", "hide_viewport"} for fc in ad.drivers)):
                return True
        if len(p.constraints):
            return True
    return False


def bone_parented(o, arm):
    return any(p.parent == arm and p.parent_type == "BONE" for p in chain(o))


def corners(o, dg):
    e = o.evaluated_get(dg)
    return [e.matrix_world @ Vector(c) for c in e.bound_box]


def diag(pts):
    lo = Vector((min(p.x for p in pts), min(p.y for p in pts), min(p.z for p in pts)))
    hi = Vector((max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts)))
    return (hi - lo).length, lo, hi


def bmat(arm, name):
    return arm.matrix_world @ arm.pose.bones[name].matrix


def render_visible(dg):
    # Render membership, not visible_get(): viewport-hidden meshes may render.
    # A mesh linked through any non-excluded, render-enabled collection is eligible.
    eligible = set()
    def visit(lc, hidden=False):
        hidden = hidden or lc.exclude or lc.collection.hide_render
        if hidden:
            return
        eligible.update(o.name for o in lc.collection.objects)
        for child in lc.children:
            visit(child, hidden)
    visit(bpy.context.view_layer.layer_collection)
    return [o for o in sc.objects if o.type == "MESH" and o.name in eligible
            and not o.evaluated_get(dg).hide_render]


def topology(me):
    return (len(me.vertices), tuple(tuple(p.vertices) for p in me.polygons))


frames = sorted({int(round(fs + i * (fe - fs) / max(1, NS - 1))) for i in range(NS)}) if fe > fs else [fs]


def reference(arm, skinned, vis, dg, f):
    cands = []
    pts, owner = [], []
    for o in skinned:
        e = o.evaluated_get(dg)
        me = e.to_mesh()
        step = max(1, len(me.vertices) // max(1, MAXV // len(skinned)))
        mw = e.matrix_world
        names = {g.index: g.name for g in o.vertex_groups if g.name in arm.pose.bones}
        for i in range(0, len(me.vertices), step):
            v = me.vertices[i]
            pts.append(mw @ v.co)
            gw = [(g.weight, names[g.group]) for g in v.groups if g.group in names]
            owner.append(max(gw)[1] if gw else None)
        e.to_mesh_clear()
    if not pts or not arm.pose.bones:
        return []
    S, lo, hi = diag(pts)
    if S <= 1e-6:
        return []
    kd = kdtree.KDTree(len(pts))
    for i, p in enumerate(pts):
        kd.insert(p, i)
    kd.balance()
    bvh = []
    for o in skinned:
        e = o.evaluated_get(dg)
        me = e.to_mesh()
        try:
            bt = BVHTree.FromPolygons([v.co.copy() for v in me.vertices],
                                     [tuple(p.vertices) for p in me.polygons])
        finally:
            e.to_mesh_clear()
        try:
            mi = e.matrix_world.inverted()
        except ValueError:
            continue  # degenerate (zero-scale) transform: no usable surface tree
        bvh.append((bt, e.matrix_world.copy(), mi))

    def surf_dist(v):
        best = 1e30
        for t, mw, mi in bvh:
            r = t.find_nearest(mi @ v)
            if r[0] is not None:
                best = min(best, ((mw @ r[0]) - v).length)
        return best
    sup_bvh = {}
    rec = {"arm": arm.name, "skinned": [o.name for o in skinned], "f_ref": f, "size": round(S, 4), "cands": 0}
    for o in vis:
        if o in skinned or bone_parented(o, arm) or animated(o):
            continue
        cs = corners(o, dg)
        d, clo, chi = diag(cs)
        if d >= .35 * S or d <= 1e-6:
            continue
        c = sum(cs, Vector()) / 8
        if not all(clo[k] <= hi[k] + .05 * S and chi[k] >= lo[k] - .05 * S for k in range(3)):
            continue
        e = o.evaluated_get(dg)
        me = e.to_mesh()
        vs = [e.matrix_world @ me.vertices[i].co for i in range(0, len(me.vertices), max(1, len(me.vertices) // 300))]
        e.to_mesh_clear()
        if not vs:
            continue
        dmin, vbest = min(((surf_dist(v), v) for v in vs), key=lambda r: r[0])
        if dmin > .02 * S:
            continue
        # 挂在/放在静止物体上的(导轨上的螺栓、地上的脚印标记、台上的工件)属于那个物体, 不算角色部件
        if any(p.type == "MESH" and p not in skinned and not animated(p) for p in list(chain(o))[1:]):
            continue
        sup = None
        for q in vis:
            if q is o or q in skinned or bone_parented(q, arm) or animated(q):
                continue
            qs = corners(q, dg)
            qd, qlo, qhi = diag(qs)
            if qd < d or not all(clo[k] <= qhi[k] + .02 * S and chi[k] >= qlo[k] - .02 * S for k in range(3)):
                continue
            if q.name not in sup_bvh:
                qe = q.evaluated_get(dg)
                qm = qe.to_mesh()
                try:
                    qt = BVHTree.FromPolygons([v.co.copy() for v in qm.vertices],
                                             [tuple(p.vertices) for p in qm.polygons])
                finally:
                    qe.to_mesh_clear()
                try:
                    qmi = qe.matrix_world.inverted()
                except ValueError:
                    continue
                sup_bvh[q.name] = (qt, qe.matrix_world.copy(), qmi)
            t, mw, mi = sup_bvh[q.name]
            for v in vs:
                r = t.find_nearest(mi @ v)
                if r[0] is not None and ((mw @ r[0]) - v).length < .02 * S:
                    sup = q.name
                    break
            if sup:
                break
        if sup:
            rec.setdefault("supported", []).append([o.name, sup])
            continue
        best = kd.find(vbest)
        bone = owner[best[1]]
        if bone is None:
            bone = min(arm.pose.bones, key=lambda b: ((arm.matrix_world @ b.head) - c).length).name
        cands.append({"obj": o.name, "arm": arm.name, "bone": bone, "dist": round(dmin / S, 4), "size": round(d / S, 3),
                             "_c0": cs, "_B0": bmat(arm, bone).copy(), "_S": S, "_arm": arm})
        rec["cands"] += 1
    # 蒙皮网格里一大块顶点没有骨骼权重(变形骨权重全 0): 骨架动起来这块留在静息位置 (glm-5.3 q00277 软管 527/562 顶点无权重)
    wi = [i for i, b in enumerate(owner) if b is not None]
    if wi:
        kdw = kdtree.KDTree(len(wi))
        for j, i in enumerate(wi):
            kdw.insert(pts[i], j)
        kdw.balance()
    for o in (skinned if wi else []):
        dfm = {g.index for g in o.vertex_groups if g.name in arm.data.bones and arm.data.bones[g.name].use_deform}
        n = len(o.data.vertices)
        U = [v.index for v in o.data.vertices if not any(g.group in dfm and g.weight > 1e-4 for g in v.groups)]
        if n == 0 or len(U) < max(20, .05 * n):
            continue
        e = o.evaluated_get(dg)
        me = e.to_mesh()
        topo = topology(me)
        same = topo == topology(o.data)
        sel = U[::max(1, len(U) // 300)]
        p0 = [(e.matrix_world @ me.vertices[i].co) if same else (o.matrix_world @ o.data.vertices[i].co) for i in sel]
        e.to_mesh_clear()
        votes = {}
        for p in p0:
            b = owner[wi[kdw.find(p)[1]]]
            votes[b] = votes.get(b, 0) + 1
        bone = max(votes, key=votes.get)
        cands.append({"obj": o.name, "kind": "unweighted", "n_unw": len(U), "frac": round(len(U) / n, 3), "arm": arm.name,
                             "bone": bone, "dist": 0.0, "size": round(diag(p0)[0] / S, 3), "_c0": p0, "_sel": sel, "_same": same,
                             "_U": set(U), "_topo": topo, "_B0": bmat(arm, bone).copy(), "_S": S, "_arm": arm})
        rec["cands"] += 1
    rec["supported"] = rec.get("supported", [])[:10]
    out["arms"].append(rec)
    for c in cands:
        c.update(f_ref=f, f_worst=f, err=0.0, mov=0.0, n_valid=1,
                 _skinned=tuple(o.name for o in skinned))
        if c.get("kind") == "unweighted" and not c["_same"]:
            c["topology_skipped"] = [f]
            c["n_valid"] = 0
    return cands


# Each candidate has a reference in its own uninterrupted render-visible window.
# A changed skinned set is a new subject/context, even when the arm is shared.
states = {}
for f in frames:
    sc.frame_set(f)
    dg = bpy.context.evaluated_depsgraph_get()
    dg.update()  # hide_render drivers must be evaluated after frame_set.
    vis = render_visible(dg)
    visible = {o.name for o in vis}
    for arm in [o for o in sc.objects if o.type == "ARMATURE"]:
        skinned = [o for o in vis if any(m.type == "ARMATURE" and m.object == arm and m.show_render for m in o.modifiers)]
        sig = tuple(o.name for o in skinned)
        state = states.setdefault(arm.name, {"sig": (), "visible": set(), "active": {}})
        changed = sig != state["sig"]
        active = {} if changed else {key: c for key, c in state["active"].items() if c["obj"] in visible}
        appeared = visible if changed else visible - state["visible"]
        if skinned and appeared:
            for c in reference(arm, skinned, vis, dg, f):
                key = (c["obj"], c.get("kind", "rigid"))
                if key not in active and (changed or c["obj"] in appeared):
                    active[key] = c
                    out["cands"].append(c)
        state.update(sig=sig, visible=visible.copy(), active=active)
        for c in active.values():
            if f == c["f_ref"]:
                continue
            B = bmat(arm, c["bone"]) @ c["_B0"].inverted()
            o = bpy.data.objects[c["obj"]]
            if c.get("kind") == "unweighted":
                e = o.evaluated_get(dg)
                me = e.to_mesh()
                comparable = c["_same"] and topology(me) == c["_topo"]
                cs = [e.matrix_world @ me.vertices[i].co for i in c["_sel"]] if comparable else []
                e.to_mesh_clear()
                if not comparable:
                    c.setdefault("topology_skipped", []).append(f)
                    continue
            else:
                cs = corners(o, dg)
            n0 = len(c["_c0"])
            if len(cs) != n0 or not n0:
                c.setdefault("topology_skipped", []).append(f)
                continue
            pred = [B @ p for p in c["_c0"]]
            err = sum((a - b).length for a, b in zip(cs, pred)) / n0 / c["_S"]
            mov = sum((b - p).length for b, p in zip(pred, c["_c0"])) / n0 / c["_S"]
            if not math.isfinite(err) or not math.isfinite(mov):
                c.setdefault("invalid_frames", []).append(f)
                continue
            c["n_valid"] += 1
            if err > c.get("err", -1):
                c.update(err=round(err, 4), mov=round(mov, 4), f_worst=f)

for c in out["cands"]:
    if c.get("err", 0) > .06 and c["err"] > .5 * c.get("mov", 0):
        out["detached"].append(c)
out["detached"].sort(key=lambda c: -c["err"])

def snap(o, U, dg):
    """无权重顶点那块单独染红: 用当前帧求值网格拆成红/灰两个临时物体; 拓扑被修改器改了就整件染红"""
    e = o.evaluated_get(dg)
    me = e.to_mesh()
    if topology(me) != topology(o.data):
        e.to_mesh_clear()
        return []
    vs = [e.matrix_world @ v.co for v in me.vertices]
    red = [tuple(f.vertices) for f in me.polygons if all(i in U for i in f.vertices)]
    gray = [tuple(f.vertices) for f in me.polygons if not all(i in U for i in f.vertices)]
    e.to_mesh_clear()
    objs = []
    for faces, col in ((red, (1, .1, .1, 1)), (gray, (.75, .75, .75, 1))):
        if faces:
            m = bpy.data.meshes.new("det_snap")
            m.from_pydata(vs, [], faces)
            so = bpy.data.objects.new("det_snap", m)
            so.color = col
            sc.collection.objects.link(so)
            objs.append(so)
    return objs


# 渲图: 候选染红, 其余灰; 首帧 + 偏差最大帧, 镜头框住角色 + 候选
shots = []
if out["detached"]:
    os.makedirs(os.path.join(cdir, "detach"), exist_ok=True)
    sc.render.engine = "BLENDER_WORKBENCH"
    sh = sc.display.shading
    sh.light, sh.color_type, sh.show_shadows = "STUDIO", "OBJECT", False
    sc.render.resolution_x = sc.render.resolution_y = 420
    sc.render.resolution_percentage = 100
    try:
        sc.render.image_settings.media_type = "IMAGE"  # blends saved in video mode only allow FFMPEG
    except (AttributeError, TypeError):
        pass
    sc.render.image_settings.file_format = "PNG"
    if sc.world is None:
        sc.world = bpy.data.worlds.new("probe_world")
    cd = bpy.data.cameras.new("det_cam")
    cam = bpy.data.objects.new("det_cam", cd)
    sc.collection.objects.link(cam)
    sc.camera = cam
    for k, c in enumerate(out["detached"][:MAXC]):
        arm = c["_arm"]
        for j, f in enumerate((c["f_ref"], c["f_worst"])):
            sc.frame_set(f)
            dg = bpy.context.evaluated_depsgraph_get()
            dg.update()
            vis = render_visible(dg)
            keep = (set(c["_skinned"]) | {c["obj"]}
                    | {o.name for o in vis if bone_parented(o, arm)}) & {o.name for o in vis}
            saved = [(o, o.hide_render, tuple(o.color), tuple(o.users_collection))
                     for o in sc.objects if o.type == "MESH"]
            snaps = []
            try:
                pts = [p for o in vis if o.name in keep for p in corners(o, dg)]
                d, lo, hi = diag(pts)
                ctr = (lo + hi) / 2
                fw = arm.matrix_world.to_3x3() @ Vector((0, -1, 0))
                fw.z = 0
                fw = fw.normalized() if fw.length > 1e-6 else Vector((0, -1, 0))
                side = fw.cross(Vector((0, 0, 1))).normalized()
                v = (fw * .8 + side * .6 + Vector((0, 0, .35))).normalized()
                cam.location = ctr + v * d * 1.25
                cam.rotation_euler = (ctr - cam.location).to_track_quat("-Z", "Y").to_euler()
                cd.lens = 40
                target = bpy.data.objects[c["obj"]]
                snaps = snap(target, c["_U"], dg) if c.get("kind") == "unweighted" else []
                # Unlink suppressed meshes for this shot: render dependency-graph
                # evaluation can otherwise undo hide_render overrides via keyframes/drivers.
                for o, hidden, color, collections in saved:
                    o.color = (1, .1, .1, 1) if o is target else (.75, .75, .75, 1)
                    if o.name not in keep or (o is target and snaps):
                        o.hide_render = True
                        for collection in collections:
                            collection.objects.unlink(o)
                p = os.path.join(cdir, "detach", "d%d_%d.png" % (k, j))
                sc.render.filepath = p
                bpy.ops.render.render(write_still=True)
                shots.append(p)
                c.setdefault("shots", []).append(os.path.basename(p))
            finally:
                for so in snaps:
                    bpy.data.objects.remove(so, do_unlink=True)
                for o, hidden, color, collections in saved:
                    for collection in collections:
                        if o.name not in collection.objects:
                            collection.objects.link(o)
                    o.hide_render = hidden
                    o.color = color
                bpy.context.view_layer.update()

for c in out["cands"]:
    for k in [k for k in c if k.startswith("_")]:
        del c[k]
out.update(frames=[frames[0], frames[-1]], n_samples=len(frames), n_cands=len(out["cands"]),
           detached=[{k: v for k, v in c.items()} for c in out["detached"]])
out["cands"] = out["cands"][:30]
json.dump(out, open(os.path.join(cdir, "detach.json"), "w"), ensure_ascii=False, indent=1)
print("DETACH_OK", len(out["detached"]))
