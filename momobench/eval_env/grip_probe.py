# -*- coding: utf-8 -*-
"""夹爪作业姿态 probe v2. argv: -- out.json
手指骨: >=2 根 finger/jaw/prong/claw 骨(取最外层); 腕点 W = 共同父骨头部, 指尖中点 F = 手指骨尾端平均.
作业窗: 两指间距在变化的帧(开合动作). 每帧找 F 最近的非机器人表面(场景里所有可见网格, 去掉挂在该骨架上/
被该骨架蒙皮的), 记距离 d 与表面法线 n. 贴近表面(d < NEAR*L)的作业帧上:
  alpha = angle(F-W, -n): 夹爪轴与作业面的垂直偏差(0 = 正对作业面下探/正对侧面夹取).
"""
import bpy, sys, json, re, math
from mathutils import Vector
from mathutils.bvhtree import BVHTree

out = sys.argv[sys.argv.index("--") + 1]
sc = bpy.context.scene
FING = re.compile(r"finger|jaw|prong|claw", re.I)
SKIP = re.compile(r"ctrl|ik\b|_ik|target|pole|mch|def_?root", re.I)
NEAR = 0.6


def chain(b):
    r = []
    while b:
        r.append(b)
        b = b.parent
    return r


def robot_owned(o, arm):
    p = o
    while p:
        if p == arm:
            return True
        p = p.parent
    return any(m.type == "ARMATURE" and m.object == arm for m in getattr(o, "modifiers", []))


res = {"fs": sc.frame_start, "fe": sc.frame_end}
arm, fingers = None, []
for o in sc.objects:
    if o.type == "ARMATURE":
        f = [b for b in o.pose.bones if FING.search(b.name) and not SKIP.search(b.name)]
        if len(f) >= 2 and len(f) > len(fingers):
            arm, fingers = o, f
if not arm:
    res["note"] = "no_finger_bones"
else:
    names = {b.name for b in fingers}
    fingers = [b for b in fingers if not any(p.name in names for p in chain(b.parent))][:4]
    common = None
    for c in chain(fingers[0].parent):
        if all(c in chain(b.parent) for b in fingers[1:]):
            common = c
            break
    res.update(arm=arm.name, fingers=[b.name for b in fingers], wrist=common.name if common else None)
    env = [o for o in sc.objects if o.type == "MESH" and o.visible_get() and not o.hide_render and not robot_owned(o, arm)]
    res["n_env"] = len(env)
    step = max(1, (sc.frame_end - sc.frame_start) // 300)
    fr = list(range(sc.frame_start, sc.frame_end + 1, step))
    # 静止的环境件只建一次 BVH; 动的(被夹走的工件)逐帧重建
    sc.frame_set(fr[0])
    dg = bpy.context.evaluated_depsgraph_get()

    def bvh_of(o):
        e = o.evaluated_get(dg)
        me = e.to_mesh()
        bv = BVHTree.FromPolygons([e.matrix_world @ v.co for v in me.vertices], [p.vertices[:] for p in me.polygons])
        e.to_mesh_clear()
        return bv
    m0 = {o.name: o.matrix_world.copy() for o in env}
    cache = {o.name: bvh_of(o) for o in env}
    rows = []
    for f in fr:
        sc.frame_set(f)
        dg = bpy.context.evaluated_depsgraph_get()
        mw = arm.matrix_world
        tips = [mw @ b.tail for b in fingers]
        heads = [mw @ b.head for b in fingers]
        F = sum(tips, Vector()) / len(tips)
        W = mw @ common.head if common else sum(heads, Vector()) / len(heads)
        best = None
        for o in env:
            if any(abs(a - b) > 1e-6 for ra, rb in zip(o.matrix_world, m0[o.name]) for a, b in zip(ra, rb)):
                cache[o.name] = bvh_of(o)
                m0[o.name] = o.matrix_world.copy()
            loc, n, _, d = cache[o.name].find_nearest(F)
            if loc is not None and (best is None or d < best[0]):
                best = (d, loc, n, o.name)
        gap = sum((tips[i] - tips[j]).length for i in range(len(tips)) for j in range(i + 1, len(tips)))
        rows.append(dict(f=f, F=F, W=W, gap=gap, best=best))
    L = max((r["F"] - r["W"]).length for r in rows) or 1e-6
    res["grip_len"] = round(L, 4)
    gaps = [r["gap"] for r in rows]
    res["gap_range"] = round((max(gaps) - min(gaps)) / L, 3)
    # 作业窗: 间距变化的帧及其前后各 2 个采样
    mv = set()
    for i in range(1, len(rows)):
        if abs(rows[i]["gap"] - rows[i - 1]["gap"]) > 0.005 * L:
            mv.update(range(max(0, i - 2), min(len(rows), i + 2)))
    res["n_op"] = len(mv)
    near = []
    for i in sorted(mv):
        r = rows[i]
        if r["best"] is None:
            continue
        d, loc, n, nm = r["best"]
        if d > NEAR * L:
            continue
        a = r["F"] - r["W"]
        # 法线朝向 F 一侧(BVH 法线是面法线, 可能朝里)
        if n.dot(r["F"] - loc) < 0:
            n = -n
        if a.length < 1e-9:
            continue
        al = math.degrees(a.angle(-n))
        near.append((r["f"], round(d / L, 3), round(min(al, 180 - al), 1), nm, round(math.degrees(a.angle(Vector((0, 0, -1)))), 1)))
    res["op_near"] = near[:80]
    if not mv:
        res["note"] = "no_gripper_motion"
    elif not near:
        res["note"] = "op_in_air"
        dd = [rows[i]["best"][0] / L for i in mv if rows[i]["best"]]
        res["op_dmin"] = round(min(dd), 3) if dd else None
    else:
        al = sorted(x[2] for x in near)
        res["alpha_med"] = al[len(al) // 2]
        res["alpha_min"] = al[0]
        tl = sorted(x[4] for x in near)
        res["tilt_med"] = tl[len(tl) // 2]
        res["surf"] = max(set(x[3] for x in near), key=[x[3] for x in near].count)
json.dump(res, open(out, "w"), indent=1)
print("GRIP_OK", json.dumps({k: res.get(k) for k in ("wrist", "grip_len", "gap_range", "n_op", "alpha_med", "alpha_min", "tilt_med", "surf", "note", "op_dmin")}, ensure_ascii=False))
