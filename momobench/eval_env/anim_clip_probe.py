# -*- coding: utf-8 -*-
"""V3.1.7 动画穿模候选(在 Blender 里跑): 采样帧上查运动演员之间的穿插, 去掉静态即有的和特效件, 给最严重的几对渲近景。
用法: blender -b model_orig.blend --python anim_clip_probe.py -- <case_dir>
写 <case_dir>/anim_clip.json 与 <case_dir>/aclip/*.png。VLM 确认在 anim_clip_check.py。
  - 帧: 帧范围内均匀 24 帧(含首末帧); 有物理/布料/粒子时顺序走每一帧
  - 演员/运动演员/逐帧 BVH 穿入深度: 复用 anim_extra (与 anim.json 的 motion_clip 同口径)
  - 去掉: 按名字/集合/体积材质/流体域认出的特效件(烟雾水面粒子标签控制器等), 该帧不可见的件
  - 终帧(静态各阶段评的就是终帧)已有同等深度的穿插 = 静态穿模判官的事, 这里不重复计
  - 候选: 深度占比 >= 0.06, 且 >= 2 帧达 0.04 或单帧 >= 0.15; 按 深度×(1+帧数) 取前 3 对(演员对不重复)
  - 每对在最深那帧渲 3 张 Workbench 图: 沿观众方向拉近的场景图 + 只留这两件(小件橙/大件半透明蓝)的两个方位近景
"""
import json, math, os, re, sys, time
import bpy
import numpy as np
from mathutils import Vector

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import anim_extra as AX  # noqa: E402

CASE = sys.argv[sys.argv.index("--") + 1]
NF, RES, BUDGET, TOP = 24, 512, 300.0, 3
SIM_MODS = {"CLOTH", "SOFT_BODY", "FLUID", "PARTICLE_SYSTEM", "DYNAMIC_PAINT"}
FX = re.compile(r"smoke|steam|mist|fog|haze|cloud|puff|vapou?r|spray|splash|ripple|foam|water|ocean|\bsea\b|lake|river|"
                r"pond|liquid|fluid|domain|emitter|particle|spark|dust|fire|flame|ember|glow|aura|halo|god_?ray|"
                r"light_?(beam|shaft|cone)|volume|volumetric|caustic|shadow_?catch|label|\btext|lbl|caption|arrow|"
                r"gizmo|ctrl|control|proxy|collider|bound|helper|widget|wgt|rain|snow|bubble|confetti|trail|ghost|"
                r"holo|grass|foliage", re.I)


def volumetric(m):
    nt = getattr(m, "node_tree", None)
    if nt is None:
        return False
    for n in nt.nodes:
        if n.type == "OUTPUT_MATERIAL" and n.is_active_output:
            return n.inputs["Volume"].is_linked and not n.inputs["Surface"].is_linked
    return False


def is_fx(ob):
    if FX.search(ob.name) or (ob.data is not None and FX.search(ob.data.name)) \
            or any(FX.search(c.name) for c in ob.users_collection):
        return True
    if any(m.type == "FLUID" and m.fluid_type == "DOMAIN" for m in ob.modifiers):
        return True
    mats = [s.material for s in ob.material_slots if s.material]
    return bool(mats) and all(volumetric(m) for m in mats)


def coll_hidden(sc):
    """所有集合都 hide_render(含父集合继承)的物体名。"""
    hid = {}
    def walk(c, h):
        h = h or c.hide_render
        for o in c.objects:
            hid[o.name] = hid.get(o.name, True) and h
        for ch in c.children:
            walk(ch, h)
    walk(sc.collection, False)
    return {n for n, h in hid.items() if h}


def visible(sc, dg, chid):
    out = set()
    for ob in sc.objects:
        if ob.type not in AX.GEO or ob.hide_render or ob.name in chid:
            continue
        if abs(ob.evaluated_get(dg).matrix_world.to_3x3().determinant()) < 1e-12:
            continue                                         # 缩放到 0 = 藏起来了
        out.add(ob.name)
    return out


def unhide(sc):
    """与 render_anim_frames.prep_scene 同: 视口里藏起来/排除的集合不进 depsgraph, 先放出来(渲染可见性不动)。"""
    for vl in sc.view_layers:
        def _en(lc):
            lc.exclude = False
            if lc.collection:
                lc.collection.hide_viewport = False
            for ch in lc.children:
                _en(ch)
        _en(vl.layer_collection)
    for ob in sc.objects:
        ob.hide_viewport = False
        ob.hide_set(False)


def pair_depth(sc, dg, na, nb, bx):
    """一对物体当前帧的穿入深度 / 较小件尺寸 (算法同 anim_extra.motion_clip_frame)。"""
    from mathutils.bvhtree import BVHTree
    if na not in bx or nb not in bx:
        return 0.0
    A, B = bx[na], bx[nb]
    if not (np.all(A[0] <= B[1]) and np.all(B[0] <= A[1])):
        return 0.0
    ta, tb = AX._world_tris(sc.objects[na], dg), AX._world_tris(sc.objects[nb], dg)
    if not ta or not tb:
        return 0.0
    ba, bb = BVHTree.FromPolygons(ta[0].tolist(), ta[1].tolist()), BVHTree.FromPolygons(tb[0].tolist(), tb[1].tolist())
    if not ba.overlap(bb):
        return 0.0
    lo, hi = np.maximum(A[0], B[0]), np.minimum(A[1], B[1])
    S = min(float(np.linalg.norm(A[1] - A[0])), float(np.linalg.norm(B[1] - B[0])))
    da = AX._inside(ta[0], bb, lo, hi, 0.5 * S)[1]
    db = AX._inside(tb[0], ba, lo, hi, 0.5 * S)[1]
    return max(da, db) / max(S, 1e-9)


def moving_actors(aser):
    """同 render_anim_frames: 位移或形变 >= 自身尺寸 2% 的演员, 取前 6。"""
    allb = [b for fr in aser.values() for b in fr.values()]
    D = float(np.linalg.norm(np.max([b[1] for b in allb], 0) - np.min([b[0] for b in allb], 0))) or 1.0
    ms = {}
    for a, fr in aser.items():
        ks = sorted(fr)
        C = np.array([(fr[k][0] + fr[k][1]) / 2 for k in ks])
        E = np.array([fr[k][1] - fr[k][0] for k in ks])
        size = float(np.linalg.norm(E, axis=1).max())
        mv = float(np.linalg.norm(C - C[0], axis=1).max()) + 0.5 * float(np.abs(E - E[0]).max())
        if size >= 0.001 * D and mv >= 0.02 * size:
            ms[a] = mv / D
    return sorted(ms, key=lambda a: -ms[a])[:6]


def group(hits, final):
    by = {}
    for h in hits:
        k = frozenset((h["a"], h["b"]))
        r = by.setdefault(k, {"a": h["a"], "b": h["b"], "actor_a": h["actor_a"], "actor_b": h["actor_b"], "frames": [],
                              "max_depth_frac": 0.0, "max_depth_m": 0.0, "inside_frac": 0.0, "worst": None})
        if h["depth_frac"] >= 0.04:
            r["frames"].append(h["frame"])
        if h["depth_frac"] > r["max_depth_frac"]:
            r.update(max_depth_frac=h["depth_frac"], max_depth_m=h["depth_m"], worst=h["frame"])
        r["inside_frac"] = max(r["inside_frac"], h["inside_frac"])
    cands, static = [], []
    for k, r in by.items():
        if r["max_depth_frac"] < 0.06 or not (len(r["frames"]) >= 2 or r["max_depth_frac"] >= 0.15):
            continue
        r["final_depth_frac"] = round(final.get(k, 0.0), 3)
        r["n_frames"] = len(r["frames"])
        (static if r["final_depth_frac"] >= 0.7 * r["max_depth_frac"] else cands).append(r)
    cands.sort(key=lambda r: -r["max_depth_frac"] * (1 + r["n_frames"]))
    top, used = [], set()
    for r in cands:
        ak = frozenset((r["actor_a"] or r["a"], r["actor_b"] or r["b"]))
        if ak not in used:
            used.add(ak)
            top.append(r)
        if len(top) == TOP:
            break
    static.sort(key=lambda r: -r["max_depth_frac"])
    return top, cands, static


def setup_render(sc):
    r = sc.render
    r.engine = "BLENDER_WORKBENCH"
    r.resolution_x = r.resolution_y = RES
    r.resolution_percentage = 100
    r.film_transparent = False
    if hasattr(r.image_settings, "media_type"):
        r.image_settings.media_type = "IMAGE"
    r.image_settings.file_format = "PNG"
    r.image_settings.color_mode = "RGB"
    sh = sc.display.shading
    sh.light, sh.color_type, sh.show_backface_culling = "STUDIO", "RANDOM", False
    cd = bpy.data.cameras.new("ACLIP_CAM")
    cd.lens = 50
    cam = bpy.data.objects.new("ACLIP_CAM", cd)
    sc.collection.objects.link(cam)
    return cam


def shoot(sc, cam, path):
    sc.camera = cam
    sc.render.filepath = path
    try:
        bpy.ops.render.render(write_still=True)
        return os.path.isfile(path)
    except Exception as e:  # noqa: BLE001
        print("ACLIP_RENDER_FAIL", os.path.basename(path), str(e)[:80])
        return False


def aim(cam, c, d, dist):
    """相机放在 c + d*dist, 看向 c。"""
    cam.location = c + d.normalized() * dist
    cam.rotation_euler = (cam.location - c).to_track_quat("Z", "Y").to_euler()
    cam.data.clip_start, cam.data.clip_end = dist * 0.01, dist * 40


def closeups(sc, cam, scam, r, bx, i, odir):
    """r 这一对在当前帧渲 3 张:
    ctx = 沿观众(场景相机)方向拉近到这对件, 场景全保留, 看观众能不能看到;
    v1/v2 = 只留这两件, 小件不透明橙色、大件半透明蓝色, 两个方位, 看清插进去多少。返回文件名列表。"""
    out, sh = [], sc.display.shading
    A, B = bx[r["a"]], bx[r["b"]]
    da, db = float(np.linalg.norm(A[1] - A[0])), float(np.linalg.norm(B[1] - B[0]))
    small, big = (r["a"], r["b"]) if da <= db else (r["b"], r["a"])
    lo, hi = np.maximum(A[0], B[0]), np.minimum(A[1], B[1])
    S = bx[small]
    c = Vector(((lo + hi) / 2 * 0.5 + (S[0] + S[1]) / 2 * 0.5).tolist())
    rad = max(0.6 * min(da, db), 0.75 * float(np.linalg.norm(hi - lo)), 1e-3)
    dist = rad / math.tan(math.atan(18 / 50)) * 1.3
    view = (scam.matrix_world.translation - c) if scam is not None else Vector((1, -1, 0.7))
    if view.length < 1e-6:
        view = Vector((1, -1, 0.7))
    tag = "p%d_f%d" % (i, r["worst"])
    sh.color_type = "MATERIAL"
    aim(cam, c, view, 2.5 * dist)
    if shoot(sc, cam, os.path.join(odir, tag + "_ctx.png")):
        out.append(tag + "_ctx.png")
    keep = {}
    for ob in sc.objects:
        if ob.type in AX.GEO:
            keep[ob.name] = (ob.hide_render, tuple(ob.color))
            ob.hide_render = ob.name not in (small, big)
    sc.objects[small].color = (1.0, 0.45, 0.1, 1.0)
    sc.objects[big].color = (0.45, 0.65, 0.95, 0.3)
    sh.color_type = "OBJECT"
    try:
        h = Vector((view.x, view.y, 0))
        a0 = math.atan2(h.y, h.x) if h.length > 1e-6 else math.radians(45)
        for j, da_ in enumerate((0.0, math.pi)):          # 观众一侧 + 背面
            a, el = a0 + da_, math.radians(20)
            d = Vector((math.cos(el) * math.cos(a), math.cos(el) * math.sin(a), math.sin(el)))
            aim(cam, c, d, dist)
            fn = "%s_v%d.png" % (tag, j + 1)
            if shoot(sc, cam, os.path.join(odir, fn)):
                out.append(fn)
    finally:
        for n, (hr, col) in keep.items():
            sc.objects[n].hide_render, sc.objects[n].color = hr, col
        sh.color_type = "RANDOM"
    return out


def main():
    t0 = time.time()
    sc = bpy.context.scene
    unhide(sc)
    fs, fe = sc.frame_start, sc.frame_end
    odir = os.path.join(CASE, "aclip")
    os.makedirs(odir, exist_ok=True)
    for f in os.listdir(odir):
        os.remove(os.path.join(odir, f))
    res = {"frame_start": fs, "frame_end": fe, "pairs": [], "level": "none"}

    def done(**kw):
        res.update(kw)
        res["seconds"] = round(time.time() - t0, 1)
        json.dump(res, open(os.path.join(CASE, "anim_clip.json"), "w"), ensure_ascii=False, indent=1)
        print("ACLIP_OK level=%s pairs=%d %.1fs" % (res["level"], len(res["pairs"]), res["seconds"]))

    if fe - fs < 1:
        return done(note="static_scene")
    picks = sorted(set(int(round(x)) for x in np.linspace(fs, fe, NF)))
    seq = sc.rigidbody_world is not None or any(m.type in SIM_MODS for o in sc.objects for m in o.modifiers)
    walk = list(range(fs, fe + 1)) if seq else picks
    chid = coll_hidden(sc)
    fx = {o.name for o in sc.objects if o.type in AX.GEO and is_fx(o)}
    actors = AX.actor_map(sc)
    res.update(picks=picks, seq=seq, n_fx=len(fx), fx_sample=sorted(fx)[:12])
    bxs, aser = {}, {}
    for f in walk:                                   # 第一遍: 各帧可见件的包围盒 -> 运动演员
        sc.frame_set(f)
        if f in picks:
            dg = bpy.context.evaluated_depsgraph_get()
            vis = visible(sc, dg, chid) - fx
            bxs[f] = {k: v for k, v in AX.boxes(sc, dg).items() if k in vis}
            for a, b in AX.actor_boxes(bxs[f], actors).items():
                aser.setdefault(a, {})[f] = b
    if not aser:
        return done(note="no_geometry")
    moving = moving_actors(aser)
    res["moving_actors"] = moving
    if not moving:
        return done(note="no_moving_actor")
    hits, final, n_clip, t_clip = [], {}, 0, 0.0
    for f in walk:                                   # 第二遍: 逐采样帧查穿插; 终帧另补候选对的深度作静态基线
        sc.frame_set(f)
        if f not in picks or (t_clip > BUDGET and f != fe):
            continue
        t1 = time.time()
        dg = bpy.context.evaluated_depsgraph_get()
        acts = {a: [m for m in mem if m in bxs[f]] for a, mem in actors.items()}
        mv = [a for a in moving if acts.get(a)]
        hs = AX.motion_clip_frame(sc, dg, f, acts, mv, bxs[f]) if mv else []
        hits += hs
        n_clip += 1
        if f == fe:
            final = {frozenset((h["a"], h["b"])): h["depth_frac"] for h in hs}
            seen = {frozenset((h["a"], h["b"])) for h in hits if h["frame"] != fe and h["depth_frac"] >= 0.06}
            for k in list(seen - set(final))[:40]:
                final[k] = pair_depth(sc, dg, *sorted(k), bxs[f])
        t_clip += time.time() - t1
    res.update(frames_checked=n_clip, clip_seconds=round(t_clip, 1), budget_hit=t_clip > BUDGET)
    top, cands, static = group(hits, final)
    scale = float(sc.unit_settings.scale_length) or 1.0
    for r in cands:
        r["max_depth_m"] = round(r["max_depth_m"] * scale, 4)
    res.update(n_cand=len(cands), static_pairs=[{k: r[k] for k in ("a", "b", "max_depth_frac", "final_depth_frac")}
                                                for r in static[:6]])
    if not top:
        return done()
    cam, scam = setup_render(sc), (sc.camera if sc.camera is not None and not sc.camera.hide_render else None)
    want = {}
    for i, r in enumerate(top):
        want.setdefault(r["worst"], []).append((i, r))
    for f in (walk if seq else sorted(want)):        # 第三遍: 在每对最深那帧渲图
        sc.frame_set(f)
        for i, r in want.get(f, []):
            r["images"] = closeups(sc, cam, scam, r, bxs[f], i, odir)
    done(pairs=top, level="cand")


if __name__ == "__main__":
    main()
