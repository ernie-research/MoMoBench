#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""自动特写渲染(无头 Blender): 给 dim_judge 的 L6 判官补"看得清细节"的图。

动机: 四维判官实测里最常见的缺陷是 LM_NO_DETAIL(材质无细节)与 SC_PART(部件比例失调),
都是细节类问题, 而评测的 4 张全景图只有 512², 主体在画面里很小, 裁判本来就难确认。
特写用与全景**同一套中性灯光**(三点光+暗中性世界), 所以材质看到的是物体本身而不是模型的布光。

V3.1.7: 先剔除天空球/背景壳(split_shells, 并在渲染时隐藏), 再选目标; 场景里有角色(绑定骨架或头/手/脚命名件)时
再加最多 3 张部位特写(头部/手部/脚部), 供 craft/integrity 判官核对脸、手指、脚掌等细节。
选目标: 按 体积占比^0.5 × (1+0.3×材质丰富度) 排序, 排除地面件/过小件/整场景包裹件,
并按"材质签名或空间位置不同"去重, 保证 4 张特写拍的是不同东西。
候选不足(如单体手办): 取得分最高的那个物体, 拍它的上/中/下三个局部。

用法: run_blender --background <blend> --python render_closeups.py -- <case_dir> [samples]
产物: <case_dir>/closeups/close_<i>.png, <case_dir>/closeups.json
"""
import bpy, sys, os, json, math, re
import numpy as np
from mathutils import Vector
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import engine_pick

ARGV = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
CASE = ARGV[0]
SAMPLES = int(ARGV[1]) if len(ARGV) > 1 else 32
RES, NCLOSE, ELEV = 768, 4, math.radians(25)
AZ = [45, 225, 135, 315]
GEO_TYPES = {"MESH", "CURVE", "SURFACE", "FONT", "META"}
TEX_NODES = {"TEX_NOISE", "TEX_VORONOI", "TEX_WAVE", "TEX_MUSGRAVE", "TEX_IMAGE",
             "TEX_BRICK", "TEX_CHECKER", "TEX_MAGIC", "BUMP", "NORMAL_MAP"}
# V3.1.7: 天空球/星空/影棚无缝背景等包裹壳(与 arena/glb_arena.py 同一套名字规则)
SKYNAME = re.compile(r"\bsky|dome\b|star ?field|\bstars\b|starry|cosmic|space ?backdrop|cyclo|\bcyc\b|sweep|backdrop|\bstudio\b", re.I)
# V3.1.7: 角色部位特写(头/手/脚), 骨骼名或物体名命中即可
PARTS = (("head", re.compile(r"head|skull|face", re.I)),
         ("hand", re.compile(r"hand|wrist|palm|fist", re.I)),
         ("foot", re.compile(r"foot|feet|toe|ankle|shoe|boot", re.I)))
# V3.1.7 关节衔接特写(只在有骨架时拍): 机位对准骨骼起点(关节处), 看部件是直接插接/叠放还是有过渡
JOINTS = (("neck", re.compile(r"neck", re.I)),
          ("shoulder", re.compile(r"shoulder|clavicle|upper.?arm|arm.?upper|^arm|\barm", re.I)),
          ("hip", re.compile(r"thigh|upper.?leg|leg.?upper|^leg|\bleg", re.I)))
JOINT_EXCL = re.compile(r"fore|lower|low|ik|pole|ctrl|twist|end|tip|hand|foot", re.I)
PART_ZH = {"head": "head/face", "hand": "hand", "foot": "foot",
           "neck": "neck joint", "shoulder": "shoulder joint", "hip": "hip joint"}
PART_R = {"head": 0.13, "hand": 0.09, "foot": 0.10, "neck": 0.10, "shoulder": 0.10, "hip": 0.11}
PART_AZ = {"head": 20, "hand": 55, "foot": 35, "neck": 35, "shoulder": 70, "hip": 40}


def prep_scene(sc):
    """与 render_views.main 同口径: 打开集合、清 marker、CPU 合成器、排除 GP。不动 hide_render。"""
    for mk in list(sc.timeline_markers):
        mk.camera = None
    sc.timeline_markers.clear()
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
        if ob.type == "GREASEPENCIL":
            ob.hide_render = True
    r = sc.render
    engine_pick.apply(sc, SAMPLES, 120)
    r.compositor_device = "CPU"
    r.resolution_x = r.resolution_y = RES
    r.resolution_percentage = 100
    r.film_transparent = False
    # Blender 5: 场景输出若是视频(FFMPEG), file_format 只接受视频格式, 先切回 IMAGE
    if hasattr(r.image_settings, "media_type"):
        r.image_settings.media_type = "IMAGE"
    r.image_settings.file_format = "PNG"
    r.image_settings.color_mode = "RGB"


def pure_volume(ob):
    for slot in ob.material_slots:
        m = slot.material
        if not (m and m.use_nodes and m.node_tree):
            continue
        for n in m.node_tree.nodes:
            if n.type == "OUTPUT_MATERIAL" and n.is_active_output:
                if n.inputs["Volume"].is_linked and not n.inputs["Surface"].is_linked:
                    return True
    return False


def mat_info(host):
    mats = [s.material for s in host.material_slots if s.material]
    rich = 0
    for m in mats:
        if m.use_nodes and m.node_tree and any(n.type in TEX_NODES for n in m.node_tree.nodes):
            rich = 1
            break
    return [m.name for m in mats], len(set(m.name for m in mats)) + rich


def collect(dg):
    items = {}
    for inst in dg.object_instances:
        ob = inst.object
        if ob.type not in GEO_TYPES:
            continue
        host = inst.parent.original if (inst.is_instance and inst.parent) else ob.original
        if host.hide_render or pure_volume(host):
            continue
        bb = np.array([list(c) for c in ob.bound_box], dtype=float)
        pts = (np.c_[bb, np.ones(8)] @ np.array(inst.matrix_world).T)[:, :3]
        mn, mx = pts.min(0), pts.max(0)
        it = items.get(host.name)
        if it is None:
            items[host.name] = {"name": host.name, "mn": mn, "mx": mx, "host": host}
        else:
            it["mn"], it["mx"] = np.minimum(it["mn"], mn), np.maximum(it["mx"], mx)
    out = []
    for it in items.values():
        d = it["mx"] - it["mn"]
        if not np.all(np.isfinite(d)) or d.max() <= 0:
            continue
        it["vol"] = float(max(d[0], 1e-9) * max(d[1], 1e-9) * max(d[2], 1e-9))
        it["mats"], it["rich"] = mat_info(it["host"])
        out.append(it)
    return out


def _isflat(i):
    d = i["mx"] - i["mn"]
    return d.min() <= 0.03 * d.max()


def _bvol(lo, hi):
    d = np.maximum(hi - lo, 1e-9)
    return float(d[0] * d[1] * d[2])


def split_shells(items):
    """V3.1.7 包裹壳(天空球/星空/方盒天幕/影棚背景): 在最大的 6 件里找"其余物件中心 ≥70% 落在它盒内,
    且它的体积 ≥ 其余物件并集 3 倍"的件。旧版用 max_dim > 0.7×D2 过滤, 但 D2 本身含天空球, 方盒壳
    (0.577 D2)永远滤不掉, 邻接合簇又把贴着天空球的所有零件并成一簇。返回 (保留件, 壳)。"""
    shells = []
    for i in sorted(items, key=lambda x: -x["vol"])[:6]:
        if _isflat(i):
            continue
        others = [j for j in items if j is not i and j not in shells and not _isflat(j)]
        if not others:
            break
        cs = np.array([(j["mn"] + j["mx"]) / 2 for j in others])
        inside = float(np.all((cs > i["mn"]) & (cs < i["mx"]), 1).mean())
        lo, hi = np.min([j["mn"] for j in others], 0), np.max([j["mx"] for j in others], 0)
        named = bool(SKYNAME.search(i["name"].replace("_", " ")))
        if inside >= (0.5 if named else 0.7) and _bvol(i["mn"], i["mx"]) >= 3 * _bvol(lo, hi):
            shells.append(i)
    return [i for i in items if i not in shells], shells


def _side(name):
    n = name.lower()
    return 0 if re.search(r"(\.|_|\b)l(\b|\.|_|$)|left", n) else 1


def part_targets(sc, items):
    """V3.1.7 角色部位特写目标: 头/手/脚。优先用绑定了 mesh 的骨架(取驱动体积最大的那副)的骨骼位置;
    没有骨架时退回物体名命中(至少两类部位都命中才算角色, 避免把"门把手"当手)。
    返回 [{"part", "center", "r", "front", "src"}]。"""
    byname = {i["name"]: i for i in items}
    best, bvol = None, 0.0
    for a in sc.objects:
        if a.type != "ARMATURE":
            continue
        ms = [o for o in sc.objects if o.type == "MESH" and o.name in byname
              and any(m.type == "ARMATURE" and m.object == a for m in o.modifiers)]
        ms += [o for o in sc.objects if o.parent == a and o.name in byname and o not in ms]
        if not ms:
            continue
        lo = np.min([byname[o.name]["mn"] for o in ms], 0)
        hi = np.max([byname[o.name]["mx"] for o in ms], 0)
        v = _bvol(lo, hi)
        if v > bvol:
            best, bvol, blo, bhi = a, v, lo, hi
    out = []
    if best is not None:
        H = float(max(bhi[2] - blo[2], np.linalg.norm(bhi - blo) * 0.5, 1e-4))
        mw = best.matrix_world
        fr = np.array(mw.to_3x3() @ Vector((0, -1, 0)))
        fr[2] = 0
        front = fr / np.linalg.norm(fr) if np.linalg.norm(fr) > 1e-6 else None
        for part, rx in PARTS:
            pbs = [pb for pb in best.pose.bones if rx.search(pb.name)]
            if part == "head":
                pbs = [pb for pb in pbs if not re.search(r"top|end|eye|jaw|brow|lip|ear|tongue|teeth", pb.name, re.I)] or pbs
            if not pbs:
                continue
            pbs.sort(key=lambda pb: (_side(pb.name), not pb.bone.use_deform, len(pb.name)))
            pb = pbs[0]
            h, t = np.array(mw @ pb.head), np.array(mw @ pb.tail)
            r = PART_R[part] * H
            r = max(r, 0.6 * float(np.linalg.norm(t - h)))
            out.append({"part": part, "center": (h + t) / 2, "r": r, "front": front, "src": "bone:" + pb.name})
        for part, rx in JOINTS:
            pbs = [pb for pb in best.pose.bones if rx.search(pb.name) and not JOINT_EXCL.search(pb.name)]
            if not pbs:
                continue
            pbs.sort(key=lambda pb: (_side(pb.name), not pb.bone.use_deform, len(pb.parent_recursive)))
            pb = pbs[0]
            out.append({"part": part, "center": np.array(mw @ pb.head), "r": PART_R[part] * H, "front": front,
                        "src": "bone:" + pb.name})
        return out
    hits = {}
    for part, rx in PARTS:
        c = [i for i in items if rx.search(i["name"]) and not _isflat(i)]
        if c:
            c.sort(key=lambda i: (_side(i["name"]), -i["vol"]))
            hits[part] = c[0]
    if len(hits) < 2:
        return []
    for part, i in hits.items():
        out.append({"part": part, "center": (i["mn"] + i["mx"]) / 2,
                    "r": max(0.6 * float(np.linalg.norm(i["mx"] - i["mn"])), 1e-4), "front": None,
                    "src": "object:" + i["name"]})
    return out


def pick_targets(items):
    """返回 [(item, kind, z_frac)]; kind=object 拍整件, region 拍某高度的局部。"""
    allmn = np.min([i["mn"] for i in items], 0)
    allmx = np.max([i["mx"] for i in items], 0)
    ext = allmx - allmn
    D = float(np.linalg.norm(ext))
    foot = float(ext[0] * ext[1]) or 1e-9
    vol_total = sum(i["vol"] for i in items) or 1e-9
    def is_ground(i):
        d = i["mx"] - i["mn"]
        return d[2] <= 0.03 * max(d[0], d[1], 1e-9) and d[0] * d[1] / foot >= 0.30
    objs = [i for i in items if not is_ground(i)]     # 去掉地面后的"物件区", 过滤阈值以它为准
    if objs:
        D2 = float(np.linalg.norm(np.max([i["mx"] for i in objs], 0) - np.min([i["mn"] for i in objs], 0)))
    else:
        D2 = D
    cand = []
    for i in objs:
        d = i["mx"] - i["mn"]
        if d.max() < 0.02 * D2 or d.max() > 0.7 * D2:
            continue                                  # 过小 / 整场景包裹件
        if d.min() <= 0.05 * d.max() and d.max() >= 0.4 * D2:
            continue                                  # 大面积薄板: 背景墙/幕布, 不是被评对象
        cand.append(i)
    # 按空间邻接把零件并成"物件簇"(人偶=头+躯干+四肢+底座), 避免只拍到单个零件看不出上下文
    g = 0.03 * D2
    par = list(range(len(cand)))
    def find(a):
        while par[a] != a:
            par[a] = par[par[a]]
            a = par[a]
        return a
    for a in range(len(cand)):
        for b in range(a + 1, len(cand)):
            A, B = cand[a], cand[b]
            if np.all(A["mn"] - g <= B["mx"]) and np.all(B["mn"] - g <= A["mx"]):
                par[find(a)] = find(b)
    groups = {}
    for k, i in enumerate(cand):
        groups.setdefault(find(k), []).append(i)
    clusters = []
    for mem in groups.values():
        vol = sum(m["vol"] for m in mem)
        mats = sorted({x for m in mem for x in m["mats"]})
        rich = min(max(m["rich"] for m in mem) + (1 if len(mats) > 1 else 0), 3)
        big = max(mem, key=lambda m: m["vol"])
        clusters.append({"name": big["name"] if len(mem) == 1 else "%s+%d" % (big["name"], len(mem) - 1),
                         "members": [m["name"] for m in mem], "host": None, "mats": mats,
                         "mn": np.min([m["mn"] for m in mem], 0), "mx": np.max([m["mx"] for m in mem], 0),
                         "score": math.sqrt(vol / vol_total) * (1 + 0.3 * rich)})
    clusters.sort(key=lambda c: -c["score"])
    if not clusters:                                  # 没有候选: 退回全部几何的并集
        clusters = [{"name": "all", "members": [], "host": None, "mats": [],
                     "mn": allmn, "mx": allmx, "score": 1.0}]
    shots = [(c, "object", None) for c in clusters[:NCLOSE]]
    # 簇不足 4 个: 用最高分簇的局部补满 (1 簇=整体+上/中/下)
    extra = {1: (0.5,), 2: (0.75, 0.3), 3: (0.82, 0.5, 0.18)}.get(NCLOSE - len(shots), ())
    shots += [(clusters[0], "region", z) for z in extra]
    return shots, D, D2

def seg_hits_box(p0, p1, mn, mx):
    """线段 p0->p1 与 AABB 相交(slab 法); 起点在盒内也算相交。"""
    d = p1 - p0
    t0, t1 = 0.0, 1.0
    for k in range(3):
        if abs(d[k]) < 1e-12:
            if p0[k] < mn[k] or p0[k] > mx[k]:
                return False
            continue
        a, b = (mn[k] - p0[k]) / d[k], (mx[k] - p0[k]) / d[k]
        t0, t1 = max(t0, min(a, b)), min(t1, max(a, b))
        if t0 > t1:
            return False
    return True


def point_at(obj, target):
    obj.rotation_euler = (obj.location - target).to_track_quat("Z", "Y").to_euler()


def neutral_lights(sc, center, radius):
    """与 render_views.setup_lights 同参数: 三点光 + 暗中性世界。"""
    world = bpy.data.worlds.new("EVAL_WORLD")
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs[0].default_value = (0.05, 0.05, 0.05, 1)
        bg.inputs[1].default_value = 1.0
    sc.world = world
    for name, energy, dv in (("Key", 3.0, Vector((1, -1, 1))), ("Fill", 1.2, Vector((-1, -0.5, 0.5))),
                             ("Rim", 2.0, Vector((0, 1, 1)))):
        ld = bpy.data.lights.new(name, "SUN")
        ld.energy = energy
        lo = bpy.data.objects.new(name, ld)
        sc.collection.objects.link(lo)
        lo.location = center + dv.normalized() * radius * 4
        point_at(lo, center)
    # 模型自己的灯会改变材质观感, 与全景图口径一致: 渲染时关掉
    for ob in sc.objects:
        if ob.type == "LIGHT" and ob.name not in ("Key", "Fill", "Rim"):
            ob.hide_render = True


def main():
    sc = bpy.context.scene
    prep_scene(sc)
    dg = bpy.context.evaluated_depsgraph_get()
    scale = float(sc.unit_settings.scale_length) or 1.0
    items = collect(dg)
    out_dir = os.path.join(CASE, "closeups")
    os.makedirs(out_dir, exist_ok=True)
    for f in os.listdir(out_dir):
        if f.startswith("close_"):
            os.remove(os.path.join(out_dir, f))
    meta = {"shots": [], "res": RES, "samples": SAMPLES}
    items, shells = split_shells(items) if items else ([], [])
    for sh in shells:                               # 包裹壳既不当目标, 也不留在画面里挡住评测方的太阳光
        sh["host"].hide_render = True
    meta["hidden_shells"] = [sh["name"] for sh in shells]
    if not items:
        meta["error"] = "empty_scene"
    else:
        shots, D, D2 = pick_targets(items)
        for pt in part_targets(sc, items):
            c, r = pt["center"], pt["r"]
            pseudo = {"name": pt["src"], "mn": c - r, "mx": c + r, "mats": [], "members": [], "host": None}
            shots.append((pseudo, "part", pt))
        allmn = np.min([i["mn"] for i in items], 0)
        allmx = np.max([i["mx"] for i in items], 0)
        center = Vector(((allmn + allmx) / 2).tolist())
        for ob in sc.objects:                       # 巨型体积雾盒会吞掉特写相机
            if ob.type == "MESH" and pure_volume(ob):
                cs = np.array([ob.matrix_world @ Vector(c) for c in ob.bound_box])
                if float(np.linalg.norm(cs.max(0) - cs.min(0))) > 0.5 * D:
                    ob.hide_render = True
        neutral_lights(sc, center, D / 2)
        cd = bpy.data.cameras.new("CLOSE_CAM")
        cd.lens = 50
        cam = bpy.data.objects.new("CLOSE_CAM", cd)
        sc.collection.objects.link(cam)
        sc.camera = cam
        tanh = math.tan(2 * math.atan(cd.sensor_width / (2 * cd.lens)) / 2)
        # 遮挡候选: 物件区内的大件(背景墙/隔板等); 地面件(扁平)不算, 相机在它上方不会被挡
        big = [i for i in items if (i["mx"] - i["mn"]).max() >= 0.5 * D2
               and (i["mx"] - i["mn"])[2] > 0.03 * max((i["mx"] - i["mn"])[0], (i["mx"] - i["mn"])[1], 1e-9)]
        for idx, (it, kind, z) in enumerate(shots):
            d = it["mx"] - it["mn"]
            c = (it["mn"] + it["mx"]) / 2
            az_deg, el = AZ[idx % 4], ELEV
            if kind == "part":
                r = z["r"]
                el = math.radians(12)
                if z["front"] is not None:            # 从角色正面偏一点拍: 脸/手/脚都朝向镜头
                    off = PART_AZ[z["part"]]
                    az_deg = math.degrees(math.atan2(z["front"][1], z["front"][0])) + off
            elif kind == "region":
                c = np.array([c[0], c[1], it["mn"][2] + z * d[2]])
                r = 0.22 * float(np.linalg.norm(d))
            else:
                r = 0.5 * float(np.linalg.norm(d))
            r = max(r, 1e-4)
            a = math.radians(az_deg)
            dv = Vector((math.cos(el) * math.cos(a), math.cos(el) * math.sin(a), math.sin(el)))
            cv = Vector(c.tolist())
            dist = r / tanh * 1.25
            cam.location = cv + dv * dist
            point_at(cam, cv)
            cd.clip_start, cd.clip_end = max(dist * 0.02, 1e-4), dist * 10 + D * 2
            cp = np.array(cam.location)
            hid = [o for o in big if o["name"] not in (it.get("members") or [it["name"]]) and seg_hits_box(cp, c, o["mn"], o["mx"])]
            for o in hid:
                o["host"].hide_render = True
            bpy.context.view_layer.update()
            path = os.path.join(out_dir, "close_%d.png" % idx)
            sc.render.filepath = path
            try:
                bpy.ops.render.render(write_still=True)
                ok = True
            except Exception as e:
                ok = False
                print("CLOSEUP_FAIL", it["name"], str(e)[:100])
            for o in hid:
                o["host"].hide_render = False
            if ok:
                meta["shots"].append({"file": "close_%d.png" % idx, "kind": kind, "target": it["name"],
                                      "region_z": z if kind == "region" else None,
                                      "part": z["part"] if kind == "part" else None,
                                      "dims_m": [round(float(x) * scale, 3) for x in d],
                                      "materials": it["mats"][:4], "az": round(az_deg, 1),
                                      "hid_occluders": [o["name"] for o in hid]})
    with open(os.path.join(CASE, "closeups.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)
    print("CLOSEUPS_OK n=%d" % len(meta["shots"]))


main()
