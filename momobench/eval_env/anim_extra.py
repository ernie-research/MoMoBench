# -*- coding: utf-8 -*-
"""V3.1.7 动画补充证据(由 render_anim_frames.py 在 Blender 里调用), 解决 24 帧整场景小图看不清的问题:

1) actors: 按父子层级/骨架绑定把物体并成"演员"(一个角色的身体+衣服+眼睛是一个演员), 穿模只查演员之间。
2) 稠密几何扫描(dense): 逐帧(最多 480 帧)记录每个演员的包围盒中心与主要骨骼世界位置,
   找瞬移(单步位移远超中位)与抽搐(速度方向逐帧来回翻转)。纯几何, 不渲染, 便宜且确定。
3) 逐帧穿模(motion_clip): 在 24 个采样帧上, 对"运动中的演员"与其它演员做 BVH 面相交 + 顶点内外测试,
   给出穿入深度(相对较小演员尺寸)和出现的帧号。旧版只在终帧静态查穿模。
4) 主体跟拍(subject): 选运动最明显的演员(有骨架的角色优先), 24 帧里相机跟着它、主体占满画面,
   左上角画黄色箭头 = 主体在世界里的移动方向投影到画面, 供判官看步态/倒着走/头身朝向。
5) 稠密亮度扫描(dense_luma): 用模型相机在中段连续帧(≤96 帧, 64 px, 有时间预算)看整体/分块亮度
   来回跳(闪烁)与突变(跳帧)。
"""
import math, os, time
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

GEO = {"MESH", "CURVE", "SURFACE", "FONT", "META"}
DENSE_MAX = 480
CLIP_MAX_TRIS = 200000
CLIP_SAMPLE = 1200
CLIP_MAX_PAIRS = 60
LUMA_MAX, LUMA_RES, LUMA_BUDGET = 96, 64, 180.0
BONE_CAP = 48


def actor_root(ob):
    a = ob
    if ob.parent is None:
        for m in getattr(ob, "modifiers", []):
            if m.type == "ARMATURE" and m.object:
                a = m.object
                break
    k = 0
    while a.parent is not None and k < 64:
        a, k = a.parent, k + 1
    return a.name


def is_instancer(ob):
    """集合实例化的空物体(EMPTY + instance_collection)。11-25: 整辆车/整顶帐篷做成集合实例时(astra q06129),
    场景里只有空物体在动, 只看 GEO 物体的运动统计全是 0(objects_moving=0, 无运动演员/跟拍/穿模)。"""
    return (ob.type == "EMPTY" and ob.instance_type == "COLLECTION" and ob.instance_collection is not None
            and not ob.hide_render)


def actor_map(sc):
    """{actor_name: [geo object names]}, 只含可渲染几何(含集合实例化的空物体, 按一个整体算)。"""
    out = {}
    for ob in sc.objects:
        if (ob.type in GEO and not ob.hide_render) or is_instancer(ob):
            out.setdefault(actor_root(ob), []).append(ob.name)
    return out


def instancer_boxes(sc, dg):
    """{实例化空物体名: (mn, mx)}: 它生成的全部实例几何的世界包围盒(嵌套实例归到最外层空物体)。"""
    want = {ob.name for ob in sc.objects if is_instancer(ob)}
    if not want:
        return {}
    acc = {}
    for inst in dg.object_instances:
        if not inst.is_instance or inst.parent is None or inst.object.type not in GEO:
            continue
        n = inst.parent.original.name
        if n not in want:
            continue
        mw = inst.matrix_world
        pts = np.array([list(mw @ Vector(c)) for c in inst.object.bound_box])
        if np.all(np.isfinite(pts)):
            lo, hi = acc.get(n, (pts.min(0), pts.max(0)))
            acc[n] = (np.minimum(lo, pts.min(0)), np.maximum(hi, pts.max(0)))
    return acc


def char_armatures(sc):
    """绑定了 mesh 的骨架 -> 绑定 mesh 列表。"""
    out = {}
    for o in sc.objects:
        if o.type != "MESH" or o.hide_render:
            continue
        for m in o.modifiers:
            if m.type == "ARMATURE" and m.object:
                out.setdefault(m.object.name, []).append(o.name)
        if o.parent and o.parent.type == "ARMATURE" and o.parent_type == "BONE":
            out.setdefault(o.parent.name, []).append(o.name)
    return out


def boxes(sc, dg):
    """{object: (mn, mx)} 评估后世界包围盒(含骨架形变)。"""
    out = {}
    for ob in sc.objects:
        if ob.type not in GEO or ob.hide_render:
            continue
        ev = ob.evaluated_get(dg)
        pts = np.array([list(ev.matrix_world @ Vector(c)) for c in ev.bound_box])
        if np.all(np.isfinite(pts)):
            out[ob.name] = (pts.min(0), pts.max(0))
    out.update(instancer_boxes(sc, dg))
    return out


def actor_boxes(bx, actors):
    out = {}
    for a, mem in actors.items():
        bs = [bx[m] for m in mem if m in bx]
        if bs:
            out[a] = (np.min([b[0] for b in bs], 0), np.max([b[1] for b in bs], 0))
    return out


def bone_heads(sc, arm_names):
    out = {}
    for an in arm_names:
        a = sc.objects.get(an)
        if a is None or a.type != "ARMATURE":
            continue
        mw = a.matrix_world
        pbs = [pb for pb in a.pose.bones if pb.bone.use_deform] or list(a.pose.bones)
        for pb in pbs[:BONE_CAP]:
            out["%s:%s" % (an, pb.name)] = np.array(mw @ pb.head)
    return out


def jump_scan(series, sizes):
    """series: {key: [(frame, xyz)]}; sizes: {key: 尺寸 S}。
    jump = 单步位移 > max(6×中位步长, 0.15 S); jitter = 速度方向翻转(且两步都 > 0.01 S)的比例。"""
    jumps, jitters = [], []
    for k, seq in series.items():
        if len(seq) < 6:
            continue
        S = max(sizes.get(k, 0.0), 1e-6)
        fr = [f for f, _ in seq]
        P = np.array([p for _, p in seq])
        V = np.diff(P, axis=0)
        st = np.linalg.norm(V, axis=1)
        med = float(np.median(st))
        thr = max(6 * med, 0.15 * S)
        for i in np.where(st > thr)[0][:3]:
            jumps.append({"key": k, "frame": int(fr[i + 1]), "step_frac": round(float(st[i] / S), 3),
                          "x_median": round(float(st[i] / (med + 1e-9)), 1)})
        sig = (st[:-1] > 0.01 * S) & (st[1:] > 0.01 * S)
        rev = sig & (np.einsum("ij,ij->i", V[:-1], V[1:]) < 0)
        if sig.sum() >= 4:
            r = float(rev.sum() / max(sig.sum(), 1))
            if r >= 0.3:
                jitters.append({"key": k, "reversal_ratio": round(r, 3), "n_steps": int(sig.sum()),
                                "frames": [int(fr[i + 1]) for i in np.where(rev)[0][:6]]})
    jumps.sort(key=lambda j: -j["step_frac"])
    jitters.sort(key=lambda j: -j["reversal_ratio"])
    lvl = "strong" if (jumps and jumps[0]["step_frac"] >= 0.4) or len(jitters) >= 3 else \
          "mild" if jumps or jitters else "none"
    return {"jumps": jumps[:8], "jitters": jitters[:8], "level": lvl}


def _world_tris(ob, dg):
    ev = ob.evaluated_get(dg)
    try:
        me = ev.to_mesh()
    except Exception:
        return None
    if me is None:
        return None
    try:
        me.calc_loop_triangles()
        nt = len(me.loop_triangles)
        if nt == 0 or nt > CLIP_MAX_TRIS:
            return None
        co = np.empty(len(me.vertices) * 3, np.float32)
        me.vertices.foreach_get("co", co)
        co = co.reshape(-1, 3).astype(np.float64)
        M = np.array(ev.matrix_world)
        co = co @ M[:3, :3].T + M[:3, 3]
        tri = np.empty(nt * 3, np.int32)
        me.loop_triangles.foreach_get("vertices", tri)
        tri = tri.reshape(-1, 3)
        # 模型可能写出非法网格(索引越界), 直接交给 BVHTree 会段错误
        tri = tri[((tri >= 0) & (tri < len(co))).all(1)]
        if len(tri) == 0 or not np.isfinite(co).all():
            return None
    finally:
        ev.to_mesh_clear()
    return co, tri


def _inside(co, bvh, lo, hi, cap):
    """co 中落在 [lo,hi] 交盒里的顶点, 有多少在 bvh 面的背面(最近点法线反向)且深度 < cap。返回 (占比, 最大深度)。"""
    m = np.all((co >= lo) & (co <= hi), 1)
    pts = co[m]
    if len(pts) == 0:
        return 0.0, 0.0
    if len(pts) > CLIP_SAMPLE:
        pts = pts[np.linspace(0, len(pts) - 1, CLIP_SAMPLE).astype(int)]
    n_in, dmax = 0, 0.0
    for p in pts:
        v = Vector(p)
        loc, nor, _, dist = bvh.find_nearest(v, cap)
        if loc is None:
            continue
        if (v - loc).dot(nor) < 0:
            n_in += 1
            dmax = max(dmax, dist)
    return n_in / len(pts), dmax


def motion_clip_frame(sc, dg, frame, actors, moving, bx):
    """一帧: 运动演员的每个物体 vs 其它演员的物体, 包围盒相交才查。跳过包裹件(盒子整个包住对方且体积 ≥8 倍)。"""
    owner = {m: a for a, mem in actors.items() for m in mem}
    def vol(b):
        d = np.maximum(b[1] - b[0], 1e-9)
        return float(d[0] * d[1] * d[2])
    pairs = []
    for a in moving:
        for oa in actors[a]:
            if oa not in bx:
                continue
            A = bx[oa]
            for ob_name, B in bx.items():
                if owner.get(ob_name) == a:
                    continue
                if owner.get(ob_name) in moving and ob_name < oa:
                    continue                                 # 两个都在动: 只查一次
                if not (np.all(A[0] <= B[1]) and np.all(B[0] <= A[1])):
                    continue
                if (np.all(B[0] <= A[0]) and np.all(B[1] >= A[1]) and vol(B) >= 8 * vol(A)) or \
                   (np.all(A[0] <= B[0]) and np.all(A[1] >= B[1]) and vol(A) >= 8 * vol(B)):
                    continue
                lo, hi = np.maximum(A[0], B[0]), np.minimum(A[1], B[1])
                pairs.append((vol((lo, hi)), oa, ob_name))
    pairs.sort(key=lambda x: -x[0])
    cache, hits = {}, []
    def get(n):
        if n not in cache:
            ob = sc.objects.get(n)
            t = _world_tris(ob, dg) if ob is not None and ob.type in GEO else None
            cache[n] = (t, BVHTree.FromPolygons(t[0].tolist(), t[1].tolist()) if t else None)
        return cache[n]
    for _, na, nb in pairs[:CLIP_MAX_PAIRS]:
        (ta, ba), (tb, bb) = get(na), get(nb)
        if ba is None or bb is None or not ba.overlap(bb):
            continue
        A, B = bx[na], bx[nb]
        lo, hi = np.maximum(A[0], B[0]), np.minimum(A[1], B[1])
        S = min(float(np.linalg.norm(A[1] - A[0])), float(np.linalg.norm(B[1] - B[0])))
        cap = 0.5 * S
        fa, da = _inside(ta[0], bb, lo, hi, cap)
        fb, db = _inside(tb[0], ba, lo, hi, cap)
        d = max(da, db)
        if d <= 0:
            continue
        hits.append({"a": na, "b": nb, "actor_a": owner.get(na), "actor_b": owner.get(nb), "frame": frame,
                     "depth_m": round(d, 4), "depth_frac": round(d / max(S, 1e-9), 3),
                     "inside_frac": round(max(fa, fb), 3)})
    return hits


def summarize_clip(hits, n_frames, scale=1.0):
    """按演员对汇总逐帧命中: 深度占比 ≥0.10 出现 ≥2 帧或 ≥0.20 一次 = strong; ≥0.04 = mild。"""
    by = {}
    for h in hits:
        k = tuple(sorted((h["actor_a"] or h["a"], h["actor_b"] or h["b"])))
        r = by.setdefault(k, {"actors": list(k), "objects": set(), "frames": set(), "max_depth_frac": 0.0,
                              "max_depth_m": 0.0, "max_inside_frac": 0.0})
        r["objects"].add("%s<->%s" % (h["a"], h["b"]))
        if h["depth_frac"] >= 0.04:
            r["frames"].add(h["frame"])
        r["max_depth_frac"] = max(r["max_depth_frac"], h["depth_frac"])
        r["max_depth_m"] = max(r["max_depth_m"], round(h["depth_m"] * scale, 4))
        r["max_inside_frac"] = max(r["max_inside_frac"], h["inside_frac"])
    rows = []
    for r in by.values():
        if r["max_depth_frac"] < 0.04:
            continue
        r["objects"] = sorted(r["objects"])[:4]
        r["frames"] = sorted(r["frames"])
        r["n_frames"] = len(r["frames"])
        rows.append(r)
    rows.sort(key=lambda r: -(r["max_depth_frac"] * (1 + r["n_frames"])))
    strong = any((r["max_depth_frac"] >= 0.10 and r["n_frames"] >= 2) or r["max_depth_frac"] >= 0.20 for r in rows)
    return {"frames_checked": n_frames, "pairs": rows[:8],
            "level": "strong" if strong else "mild" if rows else "none"}


def pick_subject(aser, D, chars, actors):
    """aser: {actor: {frame: (mn,mx)}}。运动分 = (最大中心位移 + 0.5×最大尺寸变化)/D × sqrt(S/D), 角色(绑骨 mesh)×3。
    运动相对自身尺寸 <2% 的不算主体。返回 (actor, info) 或 (None, None)。"""
    bound = {m for ms in chars.values() for m in ms}
    best, bs, binfo = None, 0.0, None
    for a, fr in aser.items():
        if len(fr) < 2:
            continue
        ks = sorted(fr)
        C = np.array([(fr[k][0] + fr[k][1]) / 2 for k in ks])
        E = np.array([fr[k][1] - fr[k][0] for k in ks])
        S = float(np.linalg.norm(E, axis=1).max())
        if S < 0.001 * D or S > 0.9 * D:
            continue
        disp = float(np.linalg.norm(C - C[0], axis=1).max())
        dch = float(np.abs(E - E[0]).max())
        if disp + 0.5 * dch < 0.02 * S:
            continue
        is_char = any(m in bound for m in actors.get(a, []))
        sc_ = (disp + 0.5 * dch) / D * math.sqrt(S / D) * (3 if is_char else 1)
        if sc_ > bs:
            best, bs = a, sc_
            binfo = {"actor": a, "size": S, "disp": disp, "is_character": is_char, "frames": ks, "centers": C}
    return best, binfo


def draw_arrow(t, sx, sy, depth):
    """t: (H,W,3) 自上而下。左上角暗底黄箭头 = 画面内移动方向; 深度分量用圆点颜色: 青=朝镜头, 品红=远离。"""
    h, w, _ = t.shape
    s = max(h // 7, 20)
    t[2:2 * s, 2:2 * s] *= 0.3
    cx, cy = s + 1, s + 1
    def dot(x, y, col, r=1):
        x, y = int(round(x)), int(round(y))
        t[max(0, y - r):y + r + 1, max(0, x - r):x + r + 1] = col
    if abs(depth) > 0.35:
        dot(cx, cy, (0.1, 0.9, 0.9) if depth > 0 else (0.9, 0.1, 0.9), 3)
    n = math.hypot(sx, sy)
    if n < 0.35:
        if abs(depth) <= 0.35:
            dot(cx, cy, (1.0, 0.85, 0.0), 2)
        return
    ux, uy = sx / n, -sy / n
    L = 0.8 * s
    tip = np.array([cx + ux * L, cy + uy * L])
    tail = np.array([cx - ux * L, cy - uy * L])
    for k in np.linspace(0, 1, 48):
        dot(*(tail + k * (tip - tail)), (1.0, 0.85, 0.0))
    for ang in (2.6, -2.6):
        ca, sa = math.cos(ang), math.sin(ang)
        hx, hy = ux * ca - uy * sa, ux * sa + uy * ca
        for k in np.linspace(0, 1, 16):
            dot(tip[0] + hx * 0.45 * L * k, tip[1] + hy * 0.45 * L * k, (1.0, 0.85, 0.0))


def dir_word(sx, sy, depth):
    if math.hypot(sx, sy) < 0.35 and abs(depth) <= 0.35:
        return "static"
    h = ("right" if sx > 0 else "left") if abs(sx) >= 0.35 else ""
    v = ("up" if sy > 0 else "down") if abs(sy) >= 0.35 else ""
    d = ("toward camera" if depth > 0 else "away from camera") if abs(depth) > 0.35 else ""
    plane = "+".join(x for x in (h, v) if x)
    return plane + ("/" + d if plane and d else d) or "slight motion"


def _blocked(sc, dg, cam_pos, tgt, actor):
    """相机 -> 目标点的视线是否先撞到别的演员的可渲染几何(撞到主体自己 = 看得见)。"""
    d = Vector(tgt.tolist()) - cam_pos
    L = d.length
    if L < 1e-6:
        return False
    d.normalize()
    o, left = cam_pos.copy(), L * 0.97
    for _ in range(8):
        hit, loc, _n, _i, ob, _m = sc.ray_cast(dg, o, d, distance=left)
        if not hit or ob is None:
            return False
        ob = getattr(ob, "original", ob)
        if actor_root(ob) == actor:
            return False
        if not ob.hide_render:
            return True
        step = (loc - o).length + 1e-4 * L          # 视口可见但不出图的物体: 穿过去接着找
        o, left = o + d * step, left - step
        if left <= 0:
            return False
    return False


def _clear_azimuth(sc, info, walk, idx, base_az, el, dist, R):
    """11-25: 跟拍机位只按行进方向定, 主体贴着背景墙走时机位落在墙后, 整张跟拍图全黑
    (sol.codex q01270 消防员沿墙行进, 24 格只剩箭头)。按 base, ±60°, ±120°, 180° 依次试,
    在 <=8 个采样帧上从机位往主体中心/上部/下部打视线, 取被遮挡比例最小的方位(并列取先试的)。"""
    import bpy
    offs = [0, -60, 60, -120, 120, 180]
    cands = [base_az + math.radians(o) for o in offs]
    dvs = [Vector((math.cos(el) * math.cos(a), math.cos(el) * math.sin(a), math.sin(el))) for a in cands]
    ks = [k for k in info["frames"] if k in idx]
    pick = set(ks[int(round(j))] for j in np.linspace(0, len(ks) - 1, min(8, len(ks)))) if ks else set()
    bad, n = [0] * len(cands), 0
    for f in walk:
        sc.frame_set(f)
        if f not in pick:
            continue
        dg = bpy.context.evaluated_depsgraph_get()
        c = np.asarray(info["centers"][idx[f]], dtype=float)
        tg = [c, c + np.array([0, 0, 0.35 * R]), c - np.array([0, 0, 0.35 * R])]
        for j, dv in enumerate(dvs):
            cp = Vector(c.tolist()) + dv * dist
            bad[j] += sum(_blocked(sc, dg, cp, t, info["actor"]) for t in tg)
        n += len(tg)
    j = int(np.argmin(bad)) if n else 0
    return cands[j], offs[j], (round(bad[0] / n, 3) if n else None), (round(bad[j] / n, 3) if n else None)


def subject_pass(sc, info, walk, out_dir, res, render, read_rgb, write_sheet, point_at):
    """主体跟拍: 机位朝向固定(只平移跟随), 主体占满画面; 每格左上角画移动方向箭头。返回 meta。"""
    import bpy
    ks, C, S = info["frames"], info["centers"], info["size"]
    R = 0.5 * S
    T = C[-1] - C[0]
    T[2] = 0
    # 路程 = 采样中心逐段水平位移之和: 绕圈/往返的主体首尾重合, 净位移≈0 但并非原地运动
    path = float(np.linalg.norm(np.diff(np.asarray(C)[:, :2], axis=0), axis=1).sum()) if len(C) > 1 else 0.0
    a = sc.objects.get(info["actor"])
    if np.linalg.norm(T) > 0.3 * S:
        az, why = math.atan2(T[1], T[0]) + math.radians(60), "camera is 60° to the front-left of the subject's overall travel direction"
    elif path > 1.5 * S:
        az, why = math.radians(45), "circling / back-and-forth travel (start and end positions close, but moving throughout), camera azimuth 45°"
    else:
        f = None
        if a is not None and a.type == "ARMATURE":
            fv = a.matrix_world.to_3x3() @ Vector((0, -1, 0))
            fv.z = 0
            f = fv if fv.length > 1e-6 else None
        if f is not None:
            az, why = math.atan2(f.y, f.x) + math.radians(30), "in-place motion, camera 30° off the armature front (-Y)"
        else:
            az, why = math.radians(45), "in-place motion, camera azimuth 45°"
    el = math.radians(12)
    cd = bpy.data.cameras.new("SUBJ_CAM")
    cd.lens = 50
    dist = R / math.tan(math.atan(cd.sensor_width / (2 * cd.lens))) * 1.2
    idx = {f: i for i, f in enumerate(ks)}
    occ = None
    try:
        az1, off, b0, b1 = _clear_azimuth(sc, info, walk, idx, az, el, dist, R)
        occ = {"blocked_base": b0, "blocked_used": b1, "az_offset_deg": off}
        if off:
            az, why = az1, why + "; this azimuth is blocked by another object (line-of-sight occlusion %.0f%%), turned %+d°" % (100 * (b0 or 0), off)
    except Exception as e:                      # 视线检查失败不影响跟拍本身
        occ = {"error": repr(e)[:100]}
    dv = Vector((math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)))
    cam = bpy.data.objects.new("SUBJ_CAM", cd)
    sc.collection.objects.link(cam)
    cd.clip_start, cd.clip_end = max(dist * 0.02, 1e-4), dist * 10 + S * 4
    old_cam = sc.camera
    sc.camera = cam
    sc.render.resolution_x = sc.render.resolution_y = res
    c0 = Vector(C[0].tolist())
    cam.location = c0 + dv * dist
    point_at(cam, c0)
    bpy.context.view_layer.update()
    M3 = cam.matrix_world.to_3x3()
    right, up, fwd = np.array(M3.col[0]), np.array(M3.col[1]), -np.array(M3.col[2])
    rot = cam.rotation_euler.copy()
    tiles, rows = [], []
    for f in walk:
        sc.frame_set(f)
        if f not in idx:
            continue
        i = idx[f]
        cam.location = Vector(C[i].tolist()) + dv * dist
        cam.rotation_euler = rot
        p = os.path.join(out_dir, "s%02d_%04d.png" % (len(tiles), f))
        if not render(p):
            continue
        t = read_rgb(p)
        os.remove(p)
        j0, j1 = max(i - 1, 0), min(i + 1, len(C) - 1)
        v = C[j1] - C[j0]
        sp = float(np.linalg.norm(v))
        if j1 == j0 or sp < 0.02 * R * (j1 - j0):
            sx = sy = dep = 0.0
        else:
            u = v / sp
            sx, sy, dep = float(u @ right), float(u @ up), float(-(u @ fwd))
        draw_arrow(t, sx, sy, dep)
        tiles.append(t)
        fg = max(1, ks[j1] - ks[j0])
        rows.append({"frame": f, "dir": dir_word(sx, sy, dep), "speed": round(sp / fg, 4)})
    sc.camera = old_cam
    sheets = []
    for s in range(0, len(tiles), 12):
        fn = "subject_%d.png" % (s // 12)
        write_sheet(tiles[s:s + 12], os.path.join(out_dir, fn))
        sheets.append({"file": fn, "frames": [r["frame"] for r in rows[s:s + 12]]})
    return {"actor": info["actor"], "is_character": info["is_character"], "size": round(S, 4),
            "travel": round(float(np.linalg.norm(T)), 4), "path": round(path, 4), "camera": why, "occlusion": occ,
            "frames": rows, "sheets": sheets}


def dense_luma(sc, cam, fs, fe, seq, out_dir, render, read_rgb):
    """模型相机, 中段连续 ≤96 帧, 64 px, 4×4 分块亮度; 找 A->B->A 来回跳(闪烁)与整体亮度突变(跳帧/切镜)。"""
    n = fe - fs + 1
    L = min(LUMA_MAX, n)
    s0 = fs + (n - L) // 2
    last = s0 + L - 1
    r = sc.render
    r.resolution_x = r.resolution_y = LUMA_RES
    cy = sc.cycles if r.engine == "CYCLES" else None
    if cy is not None:
        old = (cy.samples, cy.time_limit)
        cy.samples, cy.time_limit = 4, 0
    old_cam = sc.camera
    sc.camera = cam
    t0, G, got, cut = time.time(), [], [], False
    try:
        for f in (range(fs, last + 1) if seq else range(s0, last + 1)):
            sc.frame_set(f)
            if f < s0:
                continue
            if time.time() - t0 > LUMA_BUDGET:
                cut = True
                break
            p = os.path.join(out_dir, "dl_%04d.png" % f)
            if not render(p):
                continue
            g = read_rgb(p).mean(2)
            os.remove(p)
            h = g.shape[0] // 4
            G.append(g[:4 * h, :4 * h].reshape(4, h, 4, h).mean((1, 3)).ravel())
            got.append(f)
    finally:
        sc.camera = old_cam
        if cy is not None:
            cy.samples, cy.time_limit = old
    out = {"window": [s0, last], "n_frames": len(got), "budget_hit": cut, "res": LUMA_RES}
    if len(G) < 6:
        out["level"] = "none"
        out["skipped"] = "too_few_frames"
        return out
    G = np.array(G)
    d = np.diff(G, axis=0)
    big = np.abs(d) > 0.04
    alt = big[:-1] & big[1:] & (d[:-1] * d[1:] < 0) & \
        (np.abs(G[2:] - G[:-2]) < 0.5 * np.maximum(np.abs(d[:-1]), np.abs(d[1:])))
    ratio = float(alt.mean())
    gm = G.mean(1)
    dg = np.abs(np.diff(gm))
    med = float(np.median(dg))
    pops = [got[i + 1] for i in np.where(dg > max(6 * med, 0.05))[0]][:10]
    ff = sorted({got[i + 1] for i in np.where(alt.any(1))[0]})
    out.update(flicker_ratio=round(ratio, 4), flicker_frames=ff[:12], n_flicker_frames=len(ff), pops=pops,
               level="strong" if ratio >= 0.05 or len(ff) >= 6 else "mild" if ratio >= 0.01 or ff or pops else "none")
    return out


# 2026-11-23 局部特写(detail): 整场景小图里看不清"部件相对本体"的运动(地铁车门在车厢侧墙里滑开、卷帘门上卷、
# 手臂贴着身体摆动), 主体跟拍又是整个演员占满画面。这里在每个演员内部找相对本体(该演员里最大的部件)位移/形变最大的部件,
# 把相邻的同类运动部件并成一组, 镜头随本体平移(去掉整体运动), 从模型相机那一侧看过去并放大到这组部件;
# 近裁剪面推到目标前方, 挡在中间的墙/外壳不进画面; 机位处补一盏点光(封闭车厢/房间里三点光照不进来)。
DETAIL_GROUPS, DETAIL_TILES = 2, 12


def detail_groups(bxs, picks, actors, D):
    """bxs: {frame: {obj: (mn,mx)}}。返回至多 DETAIL_GROUPS 组 {actor, host, parts, rel, lo, hi, size}。
    lo/hi = 组内部件扫过的包围盒(本体参考系, 即减去本体中心位移), 帧序同 picks。"""
    f0 = picks[0]
    cands = []
    for a, mem in actors.items():
        mem = [m for m in mem if all(m in bxs[f] for f in picks)]
        if not mem:
            continue
        E0 = {m: bxs[f0][m][1] - bxs[f0][m][0] for m in mem}
        sz = {m: float(np.linalg.norm(E0[m])) for m in mem}
        # 2026-11-23: 单物体演员(ernie-flash q01167 车库门 Garage_Door 自己就是根物体)没有本体, 镜头不跟随, 看它自己的运动
        host = max(mem, key=lambda m: sz[m]) if len(mem) >= 2 else None
        if sz[mem[0]] >= 0.4 * D and host is None:
            continue
        H = np.array([(bxs[f][host][0] + bxs[f][host][1]) / 2 for f in picks]) if host else np.zeros((len(picks), 3))
        dH = H - H[0]
        lo_a = np.min([bxs[f0][m][0] for m in mem], 0)
        hi_a = np.max([bxs[f0][m][1] for m in mem], 0)
        S_a = float(np.linalg.norm(hi_a - lo_a))
        for m in mem:
            if m == host or sz[m] < 0.003 * D:
                continue
            C = np.array([(bxs[f][m][0] + bxs[f][m][1]) / 2 for f in picks]) - dH
            E = np.array([bxs[f][m][1] - bxs[f][m][0] for f in picks])
            rel = float(np.linalg.norm(C - C[0], axis=1).max()) + 0.5 * float(np.abs(E - E[0]).max())
            if rel < 0.1 * sz[m] or rel < 0.01 * S_a or rel < 0.002 * D:
                continue
            lo = np.min([bxs[f][m][0] - dH[i] for i, f in enumerate(picks)], 0)
            hi = np.max([bxs[f][m][1] - dH[i] for i, f in enumerate(picks)], 0)
            cands.append({"actor": a, "host": host, "obj": m, "rel": rel, "size": sz[m], "lo": lo, "hi": hi, "S_a": S_a,
                          "dH": dH})
    cands.sort(key=lambda c: -c["rel"] * math.sqrt(c["size"]))
    if os.environ.get("B3_DBG_DETAIL"):
        for c in cands[:25]:
            print("DETAIL_CAND %s rel=%.3f size=%.3f cen=%s" % (c["obj"], c["rel"], c["size"], np.round((c["lo"] + c["hi"]) / 2, 2).tolist()))
    groups, used = [], set()
    for c in cands:
        if c["obj"] in used or len(groups) >= DETAIL_GROUPS:
            continue
        # 同组 = 扫过的包围盒与种子的扫过盒(外扩 max(rel, 0.25×尺寸))相交; 一扇双开门的两片门扇进同一组, 隔壁那扇门不进
        # 外扩上限 0.15×演员尺寸: 角色的手一挥扫过半个身体, 不设上限会把全身并成一组(和主体跟拍图重复, 看不清手臂)
        pad = min(max(c["rel"], 0.25 * c["size"]), 0.15 * c["S_a"])
        elo, ehi = c["lo"] - pad, c["hi"] + pad
        parts = [x for x in cands if x["actor"] == c["actor"] and x["obj"] not in used and x["rel"] >= 0.25 * c["rel"]
                 and np.all(x["lo"] <= ehi) and np.all(x["hi"] >= elo)]
        parts = sorted(parts, key=lambda x: -x["rel"] * math.sqrt(x["size"]))[:24]
        lo = np.min([x["lo"] for x in parts], 0)
        hi = np.max([x["hi"] for x in parts], 0)
        r = float(np.linalg.norm(hi - lo)) / 2
        if r >= 0.4 * D:
            continue
        # 逐帧(本体参考系)组包围盒: 手臂一挥扫过半个身体, 按扫过范围取景时手只占画面一角, 看不出手插进自身(ernie-flash q05072)
        # 跟拍对象 = 种子部件(运动最大的那块, 通常是手); 组里可能混进头/小腿等扫过盒相交的零件, 不能按整组取景
        pn = {x["obj"] for x in parts}
        m0 = c["obj"]
        flo = np.array([bxs[f][m0][0] - c["dH"][i] for i, f in enumerate(picks)])
        fhi = np.array([bxs[f][m0][1] - c["dH"][i] for i, f in enumerate(picks)])
        used |= pn
        groups.append({"actor": c["actor"], "host": c["host"], "parts": [x["obj"] for x in parts],
                       "rel": round(c["rel"], 4), "rel_frac": round(c["rel"] / c["S_a"], 4), "lo": lo, "hi": hi, "r": r,
                       "dH": c["dH"], "flo": flo, "fhi": fhi, "S_a": c["S_a"], "seed": m0})
    return groups


def detail_pass(sc, groups, picks, walk, out_dir, res, render, read_rgb, write_sheet, point_at, D):
    """每组 DETAIL_TILES 格(从 picks 均匀取), 一组一张 detail_<k>.png。返回 meta。"""
    import bpy
    sel = sorted(set(int(round(x)) for x in np.linspace(0, len(picks) - 1, DETAIL_TILES)))
    fsel = {picks[i]: i for i in sel}
    old_cam = sc.camera
    cd = bpy.data.cameras.new("DETAIL_CAM")
    cd.lens = 35
    cam = bpy.data.objects.new("DETAIL_CAM", cd)
    sc.collection.objects.link(cam)
    ld = bpy.data.lights.new("DETAIL_LAMP", "POINT")
    lamp = bpy.data.objects.new("DETAIL_LAMP", ld)
    sc.collection.objects.link(lamp)
    tan = cd.sensor_width / (2 * cd.lens)
    sc.render.resolution_x = sc.render.resolution_y = res
    out = []
    try:
        for k, g in enumerate(groups):
            cen = (g["lo"] + g["hi"]) / 2
            r = max(g["r"], 1e-4)
            # 扫过范围 > 2× 单帧组尺寸: 改逐帧跟拍组本身(半径 1.6× 单帧, 带上旁边的躯干/手臂), 方向仍固定
            # 半径 = max(1.25× 种子单帧对角线, 0.2× 演员尺寸): 手 + 前臂 + 旁边的躯干/另一条手臂都在画面里
            rf = max(1.25 * float(np.max(np.linalg.norm(g["fhi"] - g["flo"], axis=1))), 0.2 * g["S_a"]) if "flo" in g else r
            track = rf < 0.6 * r
            if track:
                r = rf
            dist = max(1.15 * r / tan, 1.5 * r)
            cd.clip_start = max(dist - 1.25 * r, dist * 0.02, 1e-4)
            cd.clip_end = dist + 20 * r + D
            ld.energy = 40.0 * (1.2 * r) ** 2
            ld.shadow_soft_size = 0.2 * r
            dv, tiles, rows = None, [], []
            for f in walk:
                sc.frame_set(f)
                if f not in fsel:
                    continue
                i = fsel[f]
                tgt = ((g["flo"][i] + g["fhi"][i]) / 2 if track else cen) + g["dH"][i]
                if dv is None:
                    mc = np.array(old_cam.matrix_world.translation) if old_cam is not None else tgt + np.array((1.0, -1.0, 0.5))
                    v = mc - tgt
                    if np.linalg.norm(v) < 1e-6:
                        v = np.array((1.0, -1.0, 0.5))
                    dv = v / np.linalg.norm(v)
                    # 扫过的包围盒是薄板(车门在侧墙里滑、卷帘门上卷): 正对板面看, 朝模型相机那一侧, 再向相机方向偏一点
                    ext = g["hi"] - g["lo"]
                    kk = int(np.argmin(ext))
                    if ext[kk] < 0.35 * float(ext.max()):
                        nrm = np.zeros(3)
                        nrm[kk] = 1.0 if dv[kk] >= 0 else -1.0
                        tl = dv - (dv @ nrm) * nrm
                        tl = tl / np.linalg.norm(tl) if np.linalg.norm(tl) > 1e-6 else np.zeros(3)
                        dv = nrm + 0.35 * tl
                        dv = dv / np.linalg.norm(dv)
                cam.location = Vector((tgt + dv * dist).tolist())
                point_at(cam, Vector(tgt.tolist()))
                lamp.location = Vector((tgt + dv * min(dist, 1.2 * r)).tolist())   # 灯放在目标前方(相机可能在另一侧墙外, 裁剪面不挡光)
                sc.camera = cam
                p = os.path.join(out_dir, "d%d_%02d_%04d.png" % (k, len(tiles), f))
                ok = render(p)
                sc.camera = old_cam
                if not ok:
                    continue
                tiles.append(read_rgb(p))
                os.remove(p)
                rows.append(f)
            if tiles:
                fn = "detail_%d.png" % k
                write_sheet(tiles, os.path.join(out_dir, fn))
                out.append({"file": fn, "frames": rows, "actor": g["actor"], "host": g["host"], "parts": g["parts"],
                            "rel": g["rel"], "rel_frac": g["rel_frac"], "radius": round(r, 4), "track": bool(track), "seed": g.get("seed"),
                            "view": ("viewed from the model camera side, the camera follows this part group frame by frame (constant direction), the frame includes the adjacent torso/arm" if track else
                                     ("viewed from the model camera side, the camera pans with the body %s" % g["host"]) if g["host"] else "viewed from the model camera side, the camera is fixed (single-object actor)")})
    finally:
        sc.camera = old_cam
        bpy.data.objects.remove(lamp)
        bpy.data.objects.remove(cam)
    return {"sheets": out}
