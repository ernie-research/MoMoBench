#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""空间与呈现审计(无头 Blender): 为 4 个新评估维度准备"可测量的证据" + 原生灯光渲染。

四个维度(详见 dim_judge.py / score_engine.py):
  L1_support  支撑与物理合理  —— 悬空件 / 孤岛 / 沉入地面(包围盒接触图, 确定性)
  L1_layout   布局与空间关系  —— 主要物件两两关系(on / inside / beside+间距)
  L1_scale    比例与尺度      —— 每个物件的真实尺寸(米, 已乘单位比例), 供裁判做"度量感知"的比例判断
  L2_lightmat 光照与材质质感  —— 模型**自带**相机/灯光/世界的渲染(不是评测用的固定灯), 加曝光统计

关键点: eval_render 里的 4 视角是评测方统一加的固定灯光, 看不出模型自己的布光,
所以光照与材质必须另渲一组"原生渲染"(保留模型的灯、世界、材质, 只换成 Cycles CPU + 降分辨率)。

用法: run_blender --background <blend> --python spatial_audit.py -- <case_dir> [samples]
产物: <case_dir>/spatial.json, <case_dir>/native_render/cam_*.png
"""
import bpy, sys, os, json, math, re, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import engine_pick

ARGV = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
CASE = ARGV[0]
SAMPLES = int(ARGV[1]) if len(ARGV) > 1 else 32
MAXCAM, LONG_SIDE = 3, 640
GEO_TYPES = {"MESH", "CURVE", "SURFACE", "FONT", "META"}


def host_of(inst):
    return inst.parent.original if (inst.is_instance and inst.parent) else inst.object.original


def collect_items(dg):
    """按宿主物体归并(含 geonodes / 粒子实例)的世界系包围盒, 单位=Blender unit。"""
    items = {}
    for inst in dg.object_instances:
        ob = inst.object
        if ob.type not in GEO_TYPES:
            continue
        host = host_of(inst)
        if host.hide_render:
            continue
        mw = np.array(inst.matrix_world)
        bb = np.array([list(c) for c in ob.bound_box], dtype=float)
        pts = (np.c_[bb, np.ones(8)] @ mw.T)[:, :3]
        mn, mx = pts.min(0), pts.max(0)
        it = items.get(host.name)
        if it is None:
            items[host.name] = {"name": host.name, "mn": mn, "mx": mx}
        else:
            it["mn"] = np.minimum(it["mn"], mn)
            it["mx"] = np.maximum(it["mx"], mx)
    out = []
    for it in items.values():
        d = it["mx"] - it["mn"]
        if not np.all(np.isfinite(d)) or d.max() <= 0:
            continue
        it["vol"] = float(max(d[0], 1e-9) * max(d[1], 1e-9) * max(d[2], 1e-9))
        out.append(it)
    return out


MAX_TRIS, TOTAL_TRIS, MESH_BUDGET = 400000, 6000000, 120.0   # 单宿主/全场三角形上限, 网格距离总耗时上限(秒); 超出退回包围盒判定


def collect_meshes(dg, names):
    """宿主名 -> (世界系顶点 (N,3), 三角形 (M,3), BVHTree); 三角形超 MAX_TRIS 的宿主不收, 它参与的接触退回包围盒。"""
    from mathutils.bvhtree import BVHTree
    cache, acc, over, tot = {}, {}, set(), [0]
    for inst in dg.object_instances:
        ob = inst.object
        if ob.type not in GEO_TYPES:
            continue
        h = host_of(inst).name
        if h not in names or h in over:
            continue
        key = (ob.name, ob.data.as_pointer() if ob.data else 0)
        if key not in cache:
            cache[key] = None
            try:
                me = ob.to_mesh()
                me.calc_loop_triangles()
                co = np.empty(len(me.vertices) * 3, np.float32)
                me.vertices.foreach_get("co", co)
                tri = np.empty(len(me.loop_triangles) * 3, np.int32)
                me.loop_triangles.foreach_get("vertices", tri)
                tri = tri.reshape(-1, 3)   # invalid meshes can index past their vertices -> BVHTree segfault (kimi q05060)
                tri = tri[((tri >= 0) & (tri < len(me.vertices))).all(axis=1)]
                cache[key] = (co.reshape(-1, 3).astype(np.float64), tri)
                ob.to_mesh_clear()
            except Exception:  # noqa: BLE001
                pass
        g = cache[key]
        if g is None or not len(g[1]):
            continue
        L = acc.setdefault(h, [[], [], 0, 0])
        if L[3] + len(g[1]) > MAX_TRIS or tot[0] + len(g[1]) > TOTAL_TRIS:
            over.add(h); tot[0] -= L[3]; acc.pop(h, None); continue
        tot[0] += len(g[1])
        mw = np.array(inst.matrix_world)
        L[0].append(g[0] @ mw[:3, :3].T + mw[:3, 3]); L[1].append(g[1] + L[2])
        L[2] += len(g[0]); L[3] += len(g[1])
    out = {}
    for h, L in acc.items():
        V, T = np.concatenate(L[0]), np.concatenate(L[1])
        out[h] = (V, T, BVHTree.FromPolygons(V.tolist(), T.tolist()))
    return out


def mesh_gap(ma, mb, A, B, tol):
    """两宿主网格是否接触: 三角面相交, 或一方顶点到另一方表面 <= tol, 或一方顶点落在另一方闭合表面内侧。
    只查离对方包围盒 <= tol 的顶点(到包围盒的距离是到网格距离的下界)。返回 0 = 接触, 否则 > tol 的距离估计。"""
    from mathutils import Vector
    if A[2].overlap(B[2]):
        return 0.0
    best = math.inf
    for (P, _, _), other, tree in ((A, mb, B[2]), (B, ma, A[2])):
        lo = np.linalg.norm(np.maximum(0.0, np.maximum(other["mn"] - P, P - other["mx"])), axis=1)
        inbox = np.all((P > other["mn"]) & (P < other["mx"]), axis=1)
        for i in np.flatnonzero(lo <= tol)[:20000]:
            q = Vector(P[i])
            loc, nrm, _, d = tree.find_nearest(q)
            if loc is None:
                continue
            if d <= tol or (inbox[i] and (q - loc).dot(nrm) < 0):
                return 0.0
            best = min(best, d)
    return best if best < math.inf else max(box_gap(ma, mb), tol)   # 没有顶点进 tol 范围: 只知道下界


def boxes_touch(a, b, tol):
    return bool(np.all(a["mn"] - tol <= b["mx"]) and np.all(b["mn"] - tol <= a["mx"]))


def box_gap(a, b):
    g = np.maximum(0.0, np.maximum(a["mn"] - b["mx"], b["mn"] - a["mx"]))
    return float(np.linalg.norm(g))


def analyze_support(items, scale, dg=None):
    """接触图: 与地面或任何其它物件不接触 = 悬空候选; 连通分量 = 孤岛。
    先用包围盒(膨胀 tol)筛候选对, 两边都有网格时再按网格最近距离确认 (11-17: 包围盒相交但网格离开的件,
    如浮在杯身包围盒里的把手、悬在墙顶上方的屋顶, 以前算接触)。
    只给**候选**, 是否真属于错误(飞行器/悬挂物是合理的)交给裁判结合题面判定 —— 与穿模同机制。"""
    t_start, gaps, n_apart, mesh_err = time.time(), {}, [0], None
    if not items:
        return {}, []
    allmn = np.min([i["mn"] for i in items], 0)
    allmx = np.max([i["mx"] for i in items], 0)
    ext = allmx - allmn
    diag = float(np.linalg.norm(ext))
    tol = max(0.006 * diag, 1e-6)
    foot = float(ext[0] * ext[1]) or 1e-9
    ground, rest = [], []
    for i in items:
        d = i["mx"] - i["mn"]
        flat = d[2] <= 0.03 * max(d[0], d[1], 1e-9)
        if flat and (d[0] * d[1]) / foot >= 0.30:
            ground.append(i)
        else:
            rest.append(i)
    zg = max((g["mx"][2] for g in ground), default=float(allmn[2]))
    allm = [i for i in rest if (i["mx"] - i["mn"]).max() >= 0.01 * diag]
    allm.sort(key=lambda i: -i["vol"])
    main = allm[:80]                     # 只对体积前 80 的件报悬空
    # 接触图用更多件(不设尺寸下限): 场景很大时椅面、扶手垫这类小件低于 1% 对角线, 但要靠它们把大件连到地面.
    # main 放在前 n 位, 并查集下标与 main 一致
    ids = {id(i) for i in main}
    G = main + sorted((i for i in rest if id(i) not in ids), key=lambda i: -i["vol"])[:1500 - len(main)]
    n, N = len(main), len(G)
    meshes = {}
    if dg is not None:
        try:
            meshes = collect_meshes(dg, {i["name"] for i in G + ground})
        except Exception as e:  # noqa: BLE001
            mesh_err = repr(e)[:200]
    parent = list(range(N + 1))          # N 号 = 地面
    MN, MX = np.array([i["mn"] for i in G]), np.array([i["mx"] for i in G])
    near = (np.all(MN[:, None] - tol <= MX[None], 2) & np.all(MN[None] - tol <= MX[:, None], 2)) if N else None

    def touch(x, y):
        if not boxes_touch(x, y, tol):
            return False
        A, B = meshes.get(x["name"]), meshes.get(y["name"])
        if A is None or B is None or time.time() - t_start > MESH_BUDGET:
            return True
        g = mesh_gap(x, y, A, B, tol)
        gaps[(x["name"], y["name"])] = gaps[(y["name"], x["name"])] = g
        n_apart[0] += g > 0
        return g == 0

    def low(x):                          # 网格最低点 (旋转物体的包围盒比网格低)
        M = meshes.get(x["name"])
        return float(M[0][:, 2].min()) if M is not None else x["mn"][2]

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for a in range(N):
        ma = G[a]
        if low(ma) <= zg + tol or any(touch(ma, g) for g in ground):
            parent[find(a)] = find(N)
        for b in np.flatnonzero(near[a, a + 1:]) + a + 1:
            if find(a) != find(b) and touch(ma, G[b]):
                parent[find(a)] = find(b)
    comps = {}
    for a in range(n):
        comps.setdefault(find(a), []).append(a)
    grounded = find(N)
    floating, below = [], []
    for r, mem in comps.items():
        if r == grounded:
            continue
        for a in mem:
            m = main[a]
            gap = min([gaps.get((m["name"], G[b]["name"]), box_gap(m, G[b])) for b in range(N) if b != a]
                      + [max(0.0, low(m) - zg)])
            floating.append({"name": m["name"], "gap_m": round(gap * scale, 3),
                             "comp_size": len(mem)})
    for a in range(n):
        if main[a]["mx"][2] < zg - tol:
            below.append(main[a]["name"])
    floating.sort(key=lambda f: -f["gap_m"])
    vol_total = sum(m["vol"] for m in main) or 1e-9
    fl_names = {f["name"] for f in floating}
    return {"n_main": n, "n_graph": N, "n_ground_like": len(ground), "ground_z_m": round(zg * scale, 3),
            "tol_m": round(tol * scale, 4), "n_components_ungrounded": len([r for r in comps if r != grounded]),
            "n_floating": len(floating),
            "floating_ratio": round(len(floating) / max(n, 1), 3),
            "floating_vol_share": round(sum(m["vol"] for m in main if m["name"] in fl_names) / vol_total, 3),
            "floating_top": floating[:10], "below_ground": below[:10],
            "contact": "mesh" if meshes else "bbox", "n_mesh_items": sum(m["name"] in meshes for m in main),
            "n_pairs_bbox_touch_mesh_apart": n_apart[0], "mesh_seconds": round(time.time() - t_start, 1),
            "mesh_budget_hit": time.time() - t_start > MESH_BUDGET, "mesh_error": mesh_err}, main


def analyze_scale_layout(items, main, scale):
    allmn = np.min([i["mn"] for i in items], 0)
    allmx = np.max([i["mx"] for i in items], 0)
    ext = (allmx - allmn) * scale
    vol_total = sum(i["vol"] for i in items) or 1e-9
    rows = []
    for i in sorted(items, key=lambda i: -i["vol"])[:24]:
        d = (i["mx"] - i["mn"]) * scale
        c = ((i["mx"] + i["mn"]) / 2 - allmn) * scale
        rows.append({"name": i["name"], "dims_m": [round(float(x), 3) for x in d],
                     "center_m": [round(float(x), 2) for x in c],
                     "vol_share": round(i["vol"] / vol_total, 3)})
    small = [i["name"] for i in items if ((i["mx"] - i["mn"]) * scale).max() < 0.01][:8]
    huge = [i["name"] for i in items if ((i["mx"] - i["mn"]) * scale).max() > 500][:8]
    rel = []
    top = main[:10]
    for a in range(len(top)):
        for b in range(len(top)):
            if a == b:
                continue
            A, B = top[a], top[b]
            diag = float(np.linalg.norm(A["mx"] - A["mn"]))
            tol = 0.02 * max(diag, 1e-6)
            xy_ov = (min(A["mx"][0], B["mx"][0]) > max(A["mn"][0], B["mn"][0]) and
                     min(A["mx"][1], B["mx"][1]) > max(A["mn"][1], B["mn"][1]))
            if xy_ov and abs(A["mn"][2] - B["mx"][2]) <= tol and A["vol"] < B["vol"]:
                rel.append("%s sits on top of %s (contact)" % (A["name"], B["name"]))
            elif np.all(A["mn"] >= B["mn"] - tol) and np.all(A["mx"] <= B["mx"] + tol) and A["vol"] < B["vol"]:
                rel.append("%s is inside the bounding box of %s" % (A["name"], B["name"]))
            elif a < b:
                rel.append("%s and %s are %.2f m apart" % (A["name"], B["name"], box_gap(A, B) * scale))
    return {"scene_extent_m": [round(float(x), 2) for x in ext],
            "scene_diag_m": round(float(np.linalg.norm(ext)), 2),
            "tiny_objects_lt1cm": small, "huge_objects_gt500m": huge,
            "objects": rows, "relations": rel[:40]}

def _rgb(c):
    return [round(float(x), 3) for x in list(c)[:3]]


def analyze_lights_world(scene):
    """模型自带的灯光 / 世界 / 相机 —— 光照维度的客观证据。"""
    lights = []
    for ob in scene.objects:
        if ob.type != "LIGHT" or ob.hide_render:
            continue
        ld = ob.data
        row = {"name": ob.name, "type": ld.type, "energy": round(float(ld.energy), 2),
               "color": _rgb(ld.color)}
        if ld.type == "SUN":
            row["energy_unit"] = "W/m2"
        if ld.type in {"POINT", "SPOT", "AREA"}:
            row["energy_unit"] = "W"
        if ld.type == "AREA":
            row["size_m"] = round(float(ld.size), 2)
        lights.append(row)
    emissive = 0
    for ob in scene.objects:
        if ob.type not in GEO_TYPES or ob.hide_render:
            continue
        for slot in ob.material_slots:
            m = slot.material
            if not (m and m.use_nodes and m.node_tree):
                continue
            for n in m.node_tree.nodes:
                if n.type == "EMISSION" or (n.type == "BSDF_PRINCIPLED" and
                                            "Emission Strength" in n.inputs and
                                            n.inputs["Emission Strength"].default_value > 0 and
                                            max(_rgb(n.inputs["Emission Color"].default_value)) > 0):
                    emissive += 1
                    break
    w = scene.world
    world = {"present": w is not None, "uses_nodes": bool(w and w.use_nodes),
             "background": None, "strength": None, "hdri": False}
    if w and w.use_nodes and w.node_tree:
        for n in w.node_tree.nodes:
            if n.type == "TEX_ENVIRONMENT" or n.type == "TEX_SKY":
                world["hdri"] = True
            if n.type == "BACKGROUND":
                world["background"] = _rgb(n.inputs["Color"].default_value)
                world["strength"] = round(float(n.inputs["Strength"].default_value), 3)
    elif w:
        world["background"] = _rgb(w.color)
    cams = [{"name": o.name, "lens_mm": round(float(o.data.lens), 1),
             "type": o.data.type, "active": o is scene.camera}
            for o in scene.objects if o.type == "CAMERA" and not o.hide_render]
    return {"n_lights": len(lights), "lights": lights[:12],
            "n_emissive_materials": emissive, "world": world, "cameras": cams[:8]}


def _is_placeholder(m):
    """未做任何设计的默认材质: 无节点 / Principled 全默认且无连线。"""
    if m is None:
        return True
    if not (m.use_nodes and m.node_tree):
        return True
    nodes = [n for n in m.node_tree.nodes if n.type not in {"OUTPUT_MATERIAL", "OUTPUT_WORLD"}]
    if len(nodes) != 1 or nodes[0].type != "BSDF_PRINCIPLED":
        return False
    p = nodes[0]
    if any(s.is_linked for s in p.inputs):
        return False
    try:
        base = _rgb(p.inputs["Base Color"].default_value)
        rough = float(p.inputs["Roughness"].default_value)
        metal = float(p.inputs["Metallic"].default_value)
    except KeyError:
        return False
    return (all(abs(c - 0.8) < 0.01 for c in base) and abs(rough - 0.5) < 0.01
            and metal < 0.01)


def analyze_materials(scene):
    """材质覆盖: 有几何的物体里, 无材质 / 默认占位材质 / 带程序化或贴图节点的占比。"""
    n = no_mat = ph = rich = 0
    kinds = set()
    for ob in scene.objects:
        if ob.type not in GEO_TYPES or ob.hide_render:
            continue
        n += 1
        mats = [s.material for s in ob.material_slots]
        if not any(mats):
            no_mat += 1
            continue
        if all(_is_placeholder(m) for m in mats):
            ph += 1
            continue
        for m in mats:
            if m and m.use_nodes and m.node_tree:
                for nd in m.node_tree.nodes:
                    if nd.type in {"TEX_NOISE", "TEX_VORONOI", "TEX_WAVE", "TEX_MUSGRAVE",
                                   "TEX_IMAGE", "TEX_BRICK", "TEX_CHECKER", "TEX_MAGIC",
                                   "BUMP", "NORMAL_MAP", "VALTORGB", "TEX_GRADIENT"}:
                        rich += 1
                        kinds.add(nd.type)
                        break
                else:
                    continue
                break
    d = max(n, 1)
    return {"n_geo_objects": n, "no_material_ratio": round(no_mat / d, 3),
            "placeholder_ratio": round(ph / d, 3), "textured_ratio": round(rich / d, 3),
            "texture_node_kinds": sorted(kinds)[:10]}

def exposure_stats(path):
    """渲染图曝光/对比统计(显示空间 0..1): 供裁判判断过曝/欠曝/平光。"""
    img = bpy.data.images.load(path)
    try:
        w, h = img.size
        px = np.empty(w * h * 4, dtype=np.float32)
        img.pixels.foreach_get(px)
    finally:
        bpy.data.images.remove(img)
    px = px.reshape(-1, 4)[:, :3]
    luma = px @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
    mx, mn = px.max(1), px.min(1)
    sat = np.where(mx > 1e-4, (mx - mn) / np.maximum(mx, 1e-4), 0.0)
    return {"mean_luma": round(float(luma.mean()), 3),
            "p5": round(float(np.percentile(luma, 5)), 3),
            "p95": round(float(np.percentile(luma, 95)), 3),
            "frac_clipped_hi": round(float((luma >= 0.98).mean()), 3),
            "frac_crushed_lo": round(float((luma <= 0.02).mean()), 3),
            "mean_saturation": round(float(sat.mean()), 3)}


def make_fallback_camera(scene, items):
    """模型没放相机时, 补一个 3/4 俯视相机 (仍保留模型自带灯光与世界)。"""
    from mathutils import Vector
    allmn = np.min([i["mn"] for i in items], 0)
    allmx = np.max([i["mx"] for i in items], 0)
    c = Vector(((allmn + allmx) / 2).tolist())
    r = float(np.linalg.norm(allmx - allmn)) or 1.0
    cd = bpy.data.cameras.new("_fallback_cam")
    cd.lens = 35
    cd.clip_end = max(1000.0, r * 20)
    ob = bpy.data.objects.new("_fallback_cam", cd)
    scene.collection.objects.link(ob)
    ob.location = c + Vector((0.9, -1.1, 0.7)) * r * 1.25
    ob.rotation_euler = (c - ob.location).to_track_quat("-Z", "Y").to_euler()
    return ob


def native_render(scene, items, out_dir):
    """保留模型自带灯/世界/材质, 只换成 Cycles CPU + 降分辨率/采样。"""
    os.makedirs(out_dir, exist_ok=True)
    for f in os.listdir(out_dir):
        if f.startswith("cam_"):
            os.remove(os.path.join(out_dir, f))
    cams = [o for o in scene.objects if o.type == "CAMERA" and not o.hide_render]
    cams.sort(key=lambda o: (o is not scene.camera, o.name))
    fallback = False
    if not cams:
        if not items:
            return {"rendered": [], "error": "empty_scene"}
        cams, fallback = [make_fallback_camera(scene, items)], True
    cams = cams[:MAXCAM]

    r = scene.render
    rx, ry = max(r.resolution_x, 1), max(r.resolution_y, 1)
    k = LONG_SIDE / float(max(rx, ry))
    r.resolution_x, r.resolution_y, r.resolution_percentage = int(rx * k), int(ry * k), 100
    r.film_transparent = False
    # Blender 5: 场景输出若是视频(FFMPEG), file_format 只接受视频格式, 先切回 IMAGE
    if hasattr(r.image_settings, "media_type"):
        r.image_settings.media_type = "IMAGE"
    r.image_settings.file_format = "PNG"
    r.image_settings.color_mode = "RGB"
    engine_used = engine_pick.apply(scene, SAMPLES, 150)
    cy = scene.cycles
    try:
        cy.use_denoising = True
    except Exception:
        pass

    done, errs = [], []
    for i, cam in enumerate(cams):
        scene.camera = cam
        path = os.path.join(out_dir, "cam_%d.png" % i)
        r.filepath = path
        t0 = time.time()
        try:
            bpy.ops.render.render(write_still=True)
            st = exposure_stats(path)
            st.update({"file": os.path.basename(path), "camera": cam.name,
                       "is_scene_active_cam": (not fallback and i == 0),
                       "seconds": round(time.time() - t0, 1)})
            done.append(st)
        except Exception as e:
            errs.append("%s: %s" % (cam.name, str(e)[:120]))
    return {"rendered": done, "camera_fallback": fallback, "errors": errs,
            "samples": SAMPLES, "long_side": LONG_SIDE, "engine": engine_used}


def main():
    scene = bpy.context.scene
    dg = bpy.context.evaluated_depsgraph_get()
    scale = float(scene.unit_settings.scale_length) or 1.0
    items = collect_items(dg)
    res = {"unit_scale": scale, "unit_system": scene.unit_settings.system,
           "n_items": len(items), "scene_empty": not items}
    if items:
        res["support"], main_items = analyze_support(items, scale, dg)
        res["scale_layout"] = analyze_scale_layout(items, main_items, scale)
    else:
        res["support"], res["scale_layout"] = {}, {}
    res["lighting"] = analyze_lights_world(scene)
    res["materials"] = analyze_materials(scene)
    try:
        res["native_render"] = native_render(scene, items, os.path.join(CASE, "native_render"))
    except Exception as e:
        res["native_render"] = {"rendered": [], "error": str(e)[:200]}
    with open(os.path.join(CASE, "spatial.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    print("SPATIAL_OK items=%d rendered=%d" % (len(items), len(res["native_render"].get("rendered", []))))


main()
