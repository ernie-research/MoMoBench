import bpy, sys, json, re
from mathutils.bvhtree import BVHTree

# 背景/地面物体: 与之接触属正常(落地/摆放), 不算穿模, 从两两检测中剔除
BG_RX = re.compile(r"floor|ground|backdrop|cyclo|studio_?bg|background|wall|plane_?bg|base_?plane", re.I)

# 已知"正常装配嵌套"名字白名单: 这些部件之间互相嵌入是设计使然(非真穿模), 规则降级。
# 轮辋/轮胎互套、护甲叠片、袖口领口套手臂、眼球虹膜瞳孔套眼眶、仪表黄铜圈套表盘、格栅竖条套车头。
WHITELIST_RX = re.compile(
    r"wheel|tire|tyre|rim|hub|brake|disc|"
    r"armor|armour|plate|pauldron|guard|bracer|gauntlet|vambrace|"
    r"sleeve|cuff|collar|strap|belt|band|buckle|"
    r"eye|iris|pupil|lash|brow|"
    r"gauge|dial|bezel|needle|knob|switch|button|"
    r"grille|grill|slat|louver|louvre|vent|mesh|"
    r"tooth|teeth|gear|bolt|screw|rivet|washer|nut|"
    r"saddle|seat|pedal|spoke|chain|"
    r"lace|seam|stitch|trim|"
    r"lens|glass|screen", re.I)

# 穿模严重度 → 总分乘法因子(与 score_engine.compute_clip / clip_verdicts 对齐)
LEVELS = {"none": 1.0, "minor": 0.9, "moderate": 0.75, "severe": 0.55}
ORDER = {"none": 0, "minor": 1, "moderate": 2, "severe": 3}

# surf 梯度阈值: 以"体量较小一方被切到的面占比(surf_small)"定级。
# 2026-10-13 新增, 动机见 classify_pair 注释: 包含度(contain_frac)在法线翻转/开放网格上
# 不可靠(q08194 整场景大量假 1.000), 而 surf_small 是纯拓扑量, 稳健得多。
SURF_SEV, SURF_MOD, SURF_MIN = 0.60, 0.35, 0.15

def is_bg(name, aabb):
    if BG_RX.search(name):
        return True
    # 极扁平且横向尺度很大的物体视为地面/背景板
    dx, dy, dz = aabb[3]-aabb[0], aabb[4]-aabb[1], aabb[5]-aabb[2]
    dims = sorted([dx, dy, dz])
    if dims[2] > 1e-6 and dims[0] / dims[2] < 0.03 and dims[2] > 1.0:
        return True
    return False


def not_visible(ob):
    """渲染/视口里看不到的物体(隐藏、排除、所在集合被隐藏)。共面检测只看"看得到"的面:
    变体题常把几套同位置的部件靠可见性切换, 隐藏的那套不会和显示的那套 z-fight。"""
    try:
        if ob.hide_render or ob.hide_viewport or not ob.visible_get():
            return True
        return any(c.hide_render or c.hide_viewport for c in ob.users_collection)
    except Exception:
        return False


def mat_sig(m):
    """材质外观签名: 无贴图/无连线输入时取基础色+发光+透明度(1/20 量化), 否则取去掉 .NNN 后缀的材质名。"""
    if m is None:
        return "none"
    try:
        if m.use_nodes and m.node_tree:
            nt = m.node_tree
            if any(n.type.startswith("TEX_") or n.type in ("ATTRIBUTE", "VERTEX_COLOR") for n in nt.nodes):
                return "n:" + re.sub(r"\.\d{3}$", "", m.name)
            sh = [n for n in nt.nodes if n.type in ("BSDF_PRINCIPLED", "BSDF_DIFFUSE", "EMISSION", "BSDF_GLOSSY")]
            if len(sh) != 1 or any(i.is_linked for i in sh[0].inputs):
                return "n:" + re.sub(r"\.\d{3}$", "", m.name)
            ins = sh[0].inputs
            col = ins.get("Base Color") or ins.get("Color")
            c = tuple(col.default_value)[:3] if col is not None else (0, 0, 0)
            e = ins.get("Emission Strength") or ins.get("Strength")
            a = ins.get("Alpha")
            key = [round(x * 20) for x in c] + [sh[0].type, round(float(e.default_value) if e else 0, 1),
                                                  round(float(a.default_value) * 20) if a else 20]
            return "c:" + ",".join(map(str, key))
        return "c:" + ",".join(str(round(x * 20)) for x in tuple(m.diffuse_color)[:3])
    except Exception:  # noqa: BLE001
        return "n:" + m.name


def eval_tris(ob, dg):
    """返回世界坐标三角面列表 [(v0,v1,v2),...]、AABB、以及世界坐标顶点列表。"""
    try:
        obe = ob.evaluated_get(dg)
        me = obe.to_mesh()
    except Exception:
        return None, None, None, None
    if me is None or len(me.polygons) == 0:
        try: obe.to_mesh_clear()
        except Exception: pass
        return None, None, None, None
    mw = ob.matrix_world
    me.calc_loop_triangles()
    verts = [mw @ v.co for v in me.vertices]
    tris = [(lt.vertices[0], lt.vertices[1], lt.vertices[2]) for lt in me.loop_triangles]
    polys = [(verts[a], verts[b], verts[c]) for (a, b, c) in tris]
    # 11-25: 每个三角形的材质外观签名, 供 zfight_scan 跳过"同外观重合"(两层颜色一样, 谁在前都看不出闪)
    sigs = [mat_sig(s.material) for s in obe.material_slots] or ["none"]
    msig = [sigs[min(lt.material_index, len(sigs) - 1)] for lt in me.loop_triangles]
    # AABB
    xs = [v.x for v in verts]; ys = [v.y for v in verts]; zs = [v.z for v in verts]
    aabb = (min(xs), min(ys), min(zs), max(xs), max(ys), max(zs))
    try: obe.to_mesh_clear()
    except Exception: pass
    return polys, aabb, verts, msig

def aabb_overlap(a, b, pad=0.0):
    return (a[0] <= b[3]+pad and a[3] >= b[0]-pad and
            a[1] <= b[4]+pad and a[4] >= b[1]-pad and
            a[2] <= b[5]+pad and a[5] >= b[2]-pad)


def aabb_vol(a):
    return max(a[3]-a[0], 0.0) * max(a[4]-a[1], 0.0) * max(a[5]-a[2], 0.0)


def contain_frac(verts, bvh, sample=150):
    """估计 verts 有多大比例落在 bvh 所表示的网格"内部"。
    用 find_nearest 取最近面, 若点在该面法线背侧(dot<0) 判为内部。近似但对大致闭合网格够用。
    薄接触/缝隙 ≈ 0; 一个物体被另一个深度包住 → 接近 1。"""
    if bvh is None or not verts:
        return 0.0
    n = len(verts)
    step = max(1, n // sample)
    picks = verts[::step][:sample]
    if not picks:
        return 0.0
    inside = 0
    for p in picks:
        try:
            loc, nor, idx, dist = bvh.find_nearest(p)
        except Exception:
            continue
        if loc is None or nor is None:
            continue
        if (p - loc).dot(nor) < 0.0:        # 点在最近面的背侧 = 内部
            inside += 1
    return inside / len(picks)


def classify_pair(nameA, nameB, frac_a, frac_b, contain_ab, contain_ba, volr,
                  vol_a=None, vol_b=None):
    """基于规则把一对相交物体分级为 none/minor/moderate/severe。
    思路: 真穿模 = 两个"可比体量、非已知装配关系"的部件深度互穿;
    已知装配嵌套(白名单)降级; 体量悬殊的"大块吞小体"属尺度/占位失败, 不在此重复惩罚(交给图像端)。

    2026-10-13 修订(起因: q08194 神奇女侠裙片穿大腿被漏判, 见 memory/blender_eval_env.md):
      1) 体量豁免(volr>=8)原先无条件返回 none, 把"小件被大件深度穿透"也一并豁免掉了。
         真·尺度失败里小件只被大块的面**浅浅切到**(实测 q06996 巨型踏板方块 surf_small=0.024),
         而真穿模里小件被**实实在在穿透**(q08194 裙片 surf_small=0.833)。
         故豁免加前置条件 surf_small < SURF_MOD。
      2) 原先只用包含度 mc 定级, 但 contain_frac 依赖"点在最近面法线背侧"判内外,
         遇到法线翻转/开放网格会大面积假阳(q08194 全场景一堆假 1.000)或假阴(薄片)。
         改为 contain 梯度与 surf 梯度**取较严者**, 让纯拓扑量兜底。
    """
    wl = bool(WHITELIST_RX.search(nameA) or WHITELIST_RX.search(nameB))
    mc = max(contain_ab, contain_ba)        # 最深包含度
    surf = max(frac_a, frac_b)              # 表面相交面占比
    # 体量较小一方被切到的面占比: 区分"小件被穿透"(真穿模) 与"小件被大块浅切"(尺度失败)
    if vol_a is None or vol_b is None:
        surf_small = surf
    elif vol_a <= vol_b:
        surf_small = frac_a
    else:
        surf_small = frac_b
    if wl:
        # 白名单装配: 即便深嵌也只记极轻微
        return ("minor" if mc >= 0.6 else "none"), wl, mc, surf, surf_small
    if volr >= 8.0 and surf_small < SURF_MOD:
        # 体量悬殊且小件仅被浅切: 大块吞没小主体 = 尺度/占位失败,
        # 图像端(deform/aesthetic)已覆盖, 不重复以穿模惩罚
        return "none", wl, mc, surf, surf_small
    by_contain = ("severe" if mc >= 0.5 else
                  "moderate" if mc >= 0.2 else
                  "minor" if (surf >= 0.15 and mc >= 0.05) else "none")
    by_surf = ("severe" if surf_small >= SURF_SEV else
               "moderate" if surf_small >= SURF_MOD else
               "minor" if surf_small >= SURF_MIN else "none")
    sev = by_contain if ORDER[by_contain] >= ORDER[by_surf] else by_surf
    return sev, wl, mc, surf, surf_small

def main():
    argv = sys.argv[sys.argv.index('--')+1:]
    out = argv[0]
    dg = bpy.context.evaluated_depsgraph_get()
    objs = []
    for ob in bpy.data.objects:
        if ob.type != 'MESH':
            continue
        polys, aabb, verts, msig = eval_tris(ob, dg)
        if polys is None:
            continue
        objs.append({"name": ob.name, "polys": polys, "verts": verts, "aabb": aabb,
                     "nf": len(polys), "vol": aabb_vol(aabb), "hidden": not_visible(ob), "msig": msig,
                     "bg": is_bg(ob.name, aabb)})

    # 为每个物体建 BVH（展平顶点）
    bvhs = []
    for o in objs:
        flat = []
        idx = []
        for i, (a, b, c) in enumerate(o["polys"]):
            base = len(flat)
            flat.extend([a, b, c])
            idx.append((base, base+1, base+2))
        try:
            o["bvh"] = BVHTree.FromPolygons(flat, idx, all_triangles=True)
        except Exception as e:
            o["bvh"] = None
            o["bvh_err"] = str(e)
        bvhs.append(o)

    tot_faces = sum(o["nf"] for o in objs if not o["bg"])
    pairs_tested = 0
    worst = []
    clip_tris_per_obj = {o["name"]: 0 for o in objs}
    n = len(objs)
    for i in range(n):
        for j in range(i+1, n):
            A, B = objs[i], objs[j]
            if A["bg"] or B["bg"]:          # 跳过与地面/背景的接触
                continue
            if A["bvh"] is None or B["bvh"] is None:
                continue
            if not aabb_overlap(A["aabb"], B["aabb"]):
                continue
            pairs_tested += 1
            ov = A["bvh"].overlap(B["bvh"])
            if not ov:
                continue
            ta = set(p[0] for p in ov)
            tb = set(p[1] for p in ov)
            clip_tris_per_obj[A["name"]] += len(ta)
            clip_tris_per_obj[B["name"]] += len(tb)
            fa = len(ta) / A["nf"] if A["nf"] else 0
            fb = len(tb) / B["nf"] if B["nf"] else 0
            # 规则分级: 包含度(深度) + 体量比 + 名字白名单
            cab = contain_frac(A["verts"], B["bvh"])   # A 顶点落在 B 内部的比例
            cba = contain_frac(B["verts"], A["bvh"])   # B 顶点落在 A 内部的比例
            volr = (max(A["vol"], B["vol"]) / max(min(A["vol"], B["vol"]), 1e-9))
            sev, wl, mc, surf, surf_small = classify_pair(
                A["name"], B["name"], fa, fb, cab, cba, volr, A["vol"], B["vol"])
            worst.append({"a": A["name"], "b": B["name"],
                          "tris_a": len(ta), "tris_b": len(tb),
                          "frac_a": round(fa, 4), "frac_b": round(fb, 4),
                          "surf_small": round(surf_small, 4),
                          "contain_ab": round(cab, 3), "contain_ba": round(cba, 3),
                          "vol_ratio": round(volr, 2), "whitelist": wl,
                          "sev": sev})
    # 排序: 先按严重度, 同级按"小件被穿透占比"降序。
    # (原按绝对三角数排序, 会让 148 三角的轻微接触压住 16 三角的真穿模 —— q08194 就是这么漏的)
    worst.sort(key=lambda d: (-ORDER[d["sev"]], -d["surf_small"],
                              -(d["tris_a"] + d["tris_b"])))
    # 每物体: 自身被穿插的面占比; case 级取最大(最严重的单个部件, 排除背景)
    obj_ratio = {}
    for o in objs:
        if o["bg"] or o["nf"] == 0:
            continue
        obj_ratio[o["name"]] = clip_tris_per_obj[o["name"]] / o["nf"]
    clip_geo = max(obj_ratio.values()) if obj_ratio else 0.0
    # 场景级穿插负担: 跨部件穿插三角占非背景总面比例
    clip_scene = (sum(clip_tris_per_obj[o["name"]] for o in objs if not o["bg"]) / tot_faces) if tot_faces else 0.0
    # ---- 几何"候选"severity(仅预筛, 不作最终罚分): 纯几何无法区分正常装配嵌套与真穿模,
    #      故这里只给候选级别+候选 pair 列表, 最终严重度由图像端 VLM 看图确认(见 eval_pipeline.py)。----
    order = ORDER
    geo_sev = "none"
    for w in worst:
        if order[w["sev"]] > order[geo_sev]:
            geo_sev = w["sev"]
    # 候选 pair: 非白名单且达到 moderate+ 的深度互穿, 供 VLM 定点核查(最多 6 个)
    cand = [w for w in worst if (not w["whitelist"]) and order[w["sev"]] >= order["moderate"]]
    cand.sort(key=lambda w: -max(w["contain_ab"], w["contain_ba"], w["surf_small"]))
    candidate_pairs = [{"a": w["a"], "b": w["b"],
                        "contain": round(max(w["contain_ab"], w["contain_ba"]), 3),
                        "surf": w["surf_small"],
                        "vol_ratio": w["vol_ratio"], "geo_sev": w["sev"]} for w in cand[:6]]
    geo_candidate = len(candidate_pairs) > 0
    res = {"tot_faces": tot_faces, "n_objs": n,
           "bg_objs": [o["name"] for o in objs if o["bg"]],
           "pairs_tested": pairs_tested,
           "clip_geo": round(clip_geo, 4), "clip_scene": round(clip_scene, 4),
           "worst_obj": max(obj_ratio, key=obj_ratio.get) if obj_ratio else None,
           # 几何预筛(候选), 非最终裁定
           "geo_sev": geo_sev, "geo_candidate": geo_candidate,
           "candidate_pairs": candidate_pairs,
           "worst_pairs": worst[:10]}
    # V3.1.4: 共面/重复面(z-fighting)检测, 独立于穿模裁定, 结果在 res["zfight"]
    try:
        import os, sys as _sys
        _sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import zfight_scan
        res["zfight"] = zfight_scan.scan(objs, WHITELIST_RX)
    except Exception as e:
        res["zfight"] = {"sev": "none", "cov": 0.0, "error": repr(e)[:200]}
    with open(out, 'w') as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    print("CLIP_DONE", out, "clip_geo=%.3f geo_sev=%s cand=%d zfight=%s/%s" % (
        clip_geo, geo_sev, len(candidate_pairs), res["zfight"].get("sev"), res["zfight"].get("cov")))

main()
