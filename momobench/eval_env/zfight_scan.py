# -*- coding: utf-8 -*-
"""共面/重复面(z-fighting)检测(V3.1.4), 由 clip_detect.py 在 Blender 内调用。

动画里"闪烁"的常见几何根因: 两层同朝向的面落在同一平面上(重复复制的网格、贴在表面上不留间隙的贴花/面片、
并排放置却齐平重叠的盒子), 光栅化/浮点相交时谁在前随帧、随相机抖动 —— 肉眼看就是闪。
只数"同朝向"的重合面: 反向重合(盒子底面坐在桌面上)是正常接触, 看不见, 不计。

两路证据:
  1) 跨物体: 每个物体随机取最多 NS 个三角形, 以三角形重心去其它物体的 BVH 做 find_nearest;
     最近距离 < eps 且法线同向(dot > COS_T) 记作重合, 按三角形面积加权。
  2) 物体内重复面: 世界系重心落在同一 4*eps 栅格且法线同向的三角形(把同一网格复制后没合并顶点的典型症状)。
eps = EPS_REL * 场景(非背景)包围盒对角线; 场景用 Cycles 时改用 EPS_REL_CYCLES(只认真正重合)。

严重度按"重合面积占非背景总面积"定级(cov): >=0.25 severe, >=0.10 moderate, >=0.03 minor。
另有一条: 最差的一对里较小物体 >=50% 面积重合, 且 cov >= 0.05, 至少 moderate。
11-25: 单个物体(占非背景面积 >=2%)自身 >=15% 面积与非背景件重合或物体内双层, 至少 minor。
名字白名单不再用(11-25): 跨物体重合要求最近点在法线方向上(两层面真叠着), 并排齐平/边缘相接不算。
背景件(地面/墙)只当被比对的一方, 不进分母。
隐藏/不可见的物体不参与(变体题常把几套同位置部件靠可见性切换)。
11-25: 两层材质外观相同(同材质或同一纯色)的重合不计: 谁在前都一样, 看不出闪(描边壳叠描边壳、复制没合并但同材质的网格)。
这是确定性的几何量, 不经 VLM, 作为独立乘法因子(见 score_engine.compute_zfight)。
"""
import random
import re
import numpy as np
from mathutils import Vector

EPS_REL = 2e-4
# 11-25: Cycles 逐光线求交, 留了亚毫米间隙的贴花/包边(astra-sc q07185 车架贴花隔 0.6 mm、sol-sc q01270 袖口反光条隔 2 mm)
# 渲出来不闪; 只有真正重合(间隙 ~0, 复制没合并的网格、glm-flash q01311 墙顶与托板顶)才出错。EEVEE 走深度缓冲,
# 0.1~0.5 mm 的夹层就会闪(deepseek q04618 门板, clip 0.1~200), 仍用 EPS_REL
EPS_REL_CYCLES = 1e-6


def _eps_rel():
    try:
        import bpy
        return EPS_REL_CYCLES if bpy.context.scene.render.engine == "CYCLES" else EPS_REL
    except Exception:
        return EPS_REL
COS_T = 0.985
NS = 300
SEV_T = (("severe", 0.25), ("moderate", 0.10), ("minor", 0.03))


def _arr(o):
    a = o.get("_np")
    if a is None:
        a = np.array([[v[:] for v in t] for t in o["polys"]], dtype=np.float64)
        o["_np"] = a
    return a


def _tri_geo(a):
    cr = np.cross(a[:, 1] - a[:, 0], a[:, 2] - a[:, 0])
    ln = np.linalg.norm(cr, axis=1)
    ok = ln > 1e-18
    nrm = np.zeros_like(cr)
    nrm[ok] = cr[ok] / ln[ok][:, None]
    return a.mean(1), nrm, ln * 0.5


def _vis(a, b):
    """两层重合面看得出闪吗: 材质外观签名相同(同色同材质)则看不出, 不计; 缺签名按看得出。"""
    return a is None or b is None or a != b


def _inside(aabb, p, pad):
    return (aabb[0] - pad <= p[0] <= aabb[3] + pad and aabb[1] - pad <= p[1] <= aabb[4] + pad
            and aabb[2] - pad <= p[2] <= aabb[5] + pad)


def scan(objs, skip_rx=None):
    """skip_rx: 已不用(11-25 起改按几何判定), 保留参数以兼容 clip_detect 的调用。"""
    real =[o for o in objs if not o["bg"] and not o.get("hidden") and o["nf"] > 0 and o["bvh"] is not None]
    # 11-25: 背景件(名字含 wall/floor/ground 或大而扁)只当被比对的一方, 不进分母。glm-flash q01311 屋身 Wall.005 顶面
    # 和 BracketPlate 顶面完全重合, 成片里一直闪, 旧版因 Wall 算背景、Plate 命中白名单两头都漏
    targets = real + [o for o in objs if o["bg"] and not o.get("hidden") and o["nf"] > 0 and o["bvh"] is not None]
    if not real:
        return {"sev": "none", "cov": 0.0, "eps": 0.0, "note": "no objects"}
    lo = np.min([o["aabb"][:3] for o in real], 0)
    hi = np.max([o["aabb"][3:] for o in real], 0)
    diag = float(np.linalg.norm(hi - lo)) or 1.0
    eps_rel = _eps_rel()
    eps = eps_rel * diag
    rnd = random.Random(7)
    tot_area, coin_area = 0.0, 0.0
    pair_hits, dup_objs, per_obj, obj_area, per_obj_nb = {}, [], {}, {}, {}
    for o in real:
        C, N, A = _tri_geo(_arr(o))
        ms = o.get("msig") or [None] * len(C)
        area_o = float(A.sum())
        if area_o <= 0:
            continue
        # 2) 物体内重复面
        key = np.round(C / (4 * eps)).astype(np.int64)
        _, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
        inv = np.asarray(inv).reshape(-1)
        dup = np.zeros(len(C), dtype=bool)
        for g in np.nonzero(cnt > 1)[0]:
            idx = np.nonzero(inv == g)[0]
            if len(idx) > 64:
                idx = idx[:64]
            for i in range(len(idx)):
                for j in range(i + 1, len(idx)):
                    if (float(N[idx[i]] @ N[idx[j]]) > COS_T and float(np.linalg.norm(C[idx[i]] - C[idx[j]])) < 2 * eps
                            and _vis(ms[idx[i]], ms[idx[j]])):
                        dup[idx[i]] = dup[idx[j]] = True
        # 1) 跨物体重合(按面积加权的随机抽样)
        pick = list(range(len(C)))
        if len(pick) > NS:
            pick = rnd.sample(pick, NS)
        samp_area = float(A[pick].sum()) or 1.0
        # 2b) 物体内贴面(11-25): 同一网格里两层同朝向的面相距 < eps, 但不是逐顶点重复(栅格法看不到),
        # 如门板木条和背后的暗色底板做在一个网格里(deepseek q04618 门上大块闪烁)。
        # 抽样三角形重心去本物体 BVH 找 eps 内的其他面: 同向、且最近点就在法线方向上(侧向偏移 < 0.2 eps,
        # 排除共面相邻面), 并跳过与它共用 1~2 个顶点的邻面。
        Pa = _arr(o)
        layer = np.zeros(len(C), dtype=bool)
        for i in pick:
            if dup[i]:
                continue
            try:
                hits = o["bvh"].find_nearest_range(Vector(C[i].tolist()), eps)
            except Exception:
                break
            for loc, nor, j, dist in hits:
                if j is None or j == i or nor is None or float(N[i] @ np.array(nor[:])) <= COS_T:
                    continue
                v = np.array(loc[:]) - C[i]
                lat = v - (v @ N[i]) * N[i]
                if float(np.linalg.norm(lat)) > 0.2 * eps:
                    continue
                if not _vis(ms[i], ms[j] if j < len(ms) else None):
                    continue
                sh = sum(1 for a in Pa[i] if np.min(np.abs(Pa[j] - a).max(1)) < 1e-9)
                if sh in (1, 2):
                    continue
                layer[i] = True
                break
        layer_area = float(A[layer].sum()) / samp_area * area_o
        dup_area = float(A[dup].sum()) + layer_area
        hit_area, hit_by, hit_nb = 0.0, {}, 0.0
        for i in pick:
            p = Vector(C[i].tolist())
            for q in targets:
                if q is o or not _inside(q["aabb"], p, eps):
                    continue
                try:
                    loc, nor, idx, dist = q["bvh"].find_nearest(p, eps)
                except Exception:
                    continue
                if loc is None or nor is None:
                    continue
                # 11-25: 最近点要在法线方向上(侧向偏移 < 0.2 eps): 只有两层面真叠在一起才算; 并排齐平、边缘相接
                # (屏幕与边框、并排的墙砖)最近点在对方边上, 不算。有了这条, 不再按名字白名单跳过(贴面装配真叠着也会闪)
                v = np.array(loc[:]) - C[i]
                if float(np.linalg.norm(v - (v @ N[i]) * N[i])) > 0.2 * eps:
                    continue
                qm = q.get("msig")
                if float(N[i] @ np.array(nor[:])) > COS_T and _vis(ms[i], qm[idx] if qm and idx is not None and idx < len(qm) else None):
                    hit_area += float(A[i])
                    if not q["bg"]:
                        hit_nb += float(A[i])
                    hit_by[q["name"]] = hit_by.get(q["name"], 0.0) + float(A[i])
                    break
        cross_area = hit_area / samp_area * area_o
        co = min(area_o, cross_area + dup_area)
        tot_area += area_o
        coin_area += co
        per_obj[o["name"]] = co / area_o
        per_obj_nb[o["name"]] = min(area_o, hit_nb / samp_area * area_o + dup_area) / area_o
        obj_area[o["name"]] = area_o
        if dup_area / area_o >= 0.1:
            dup_objs.append({"obj": o["name"], "dup_frac": round(dup_area / area_o, 3)})
        for b, ar in hit_by.items():
            pair_hits[(o["name"], b)] = round(ar / samp_area, 3)
    cov = coin_area / tot_area if tot_area else 0.0
    sev = next((s for s, t in SEV_T if cov >= t), "none")
    worst = sorted(pair_hits.items(), key=lambda kv: -kv[1])[:5]
    if sev in ("none", "minor") and cov >= 0.05 and worst and worst[0][1] >= 0.5:
        sev = "moderate"
    # 11-25: 单个显眼物体自身大片重合(deepseek q04618 门板 19% 双层, 占全场面积 3%), 全场 cov 被稀释到 0.03 以下也记 minor。
    # 只算物体内双层和与非背景件的重合(与地面/幕布的重合常是法线翻转的接触, 不算)
    big = [n for n in per_obj_nb if per_obj_nb[n] >= 0.15 and obj_area[n] / tot_area >= 0.02]
    if sev == "none" and big:
        sev = "minor"
    return {"sev": sev, "cov": round(cov, 4), "big_objs": big[:5], "eps": round(eps, 9), "eps_rel": eps_rel, "diag": round(diag, 3),
            "worst_pairs": [{"a": k[0], "b": k[1], "frac_of_a": v} for k, v in worst],
            "dup_objs": sorted(dup_objs, key=lambda d: -d["dup_frac"])[:5],
            "worst_obj": max(per_obj, key=per_obj.get) if per_obj else None,
            "obj_hits": [{"obj": n, "frac": round(per_obj[n], 3), "area_share": round(obj_area[n] / tot_area, 4)}
                         for n in sorted(per_obj, key=lambda n: -per_obj[n] * obj_area[n])[:5] if per_obj[n] > 0]}
