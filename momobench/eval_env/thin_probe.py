# -*- coding: utf-8 -*-
"""单层纸片件 probe (V3.1.8-dev, 11-25). argv: -- out.json
逐个可见网格(首帧求值, 世界系): PCA 三边 ext, 开放边数 n_open, 有无 Solidify, 局部壁厚 t_med
(抽样面沿 -法线射线打本物体的首个命中距离, 打不到再试 +法线(法线翻了), 都打不到记 0; 面积加权中位数),
单层候选的贴面比例 over (抽样面 ±法线 3%最长边内打到别的物体 = 贴在宿主表面的标签/贴花/包边),
封口比例 sealed (开放边界点 3%最长边内有别的物体 = 多件拼成的封闭体的一块面),
中心离场景最低点的高度 z_rel 与最薄轴是否竖直 flat (贴地面片/车辙/贴花).
"""
import bpy, sys, json, random
import numpy as np
from mathutils.bvhtree import BVHTree

out = sys.argv[sys.argv.index("--") + 1]
sc = bpy.context.scene
sc.frame_set(sc.frame_start)
dg = bpy.context.evaluated_depsgraph_get()
rows, zmin, zmax, objs, cand = [], 1e18, -1e18, [], []
for o in sc.objects:
    if o.type != "MESH" or not o.visible_get() or o.hide_render:
        continue
    e = o.evaluated_get(dg)
    me = e.to_mesh()
    if len(me.vertices) < 3 or not me.polygons:
        e.to_mesh_clear()
        continue
    mw = e.matrix_world
    W = [mw @ v.co for v in me.vertices]
    A = np.array(W)
    if not np.isfinite(A).all():
        e.to_mesh_clear()
        continue
    zmin, zmax = min(zmin, float(A[:, 2].min())), max(zmax, float(A[:, 2].max()))
    C = A - A.mean(0)
    try:
        _, _, vt = np.linalg.svd(C, full_matrices=False)
    except Exception:
        e.to_mesh_clear()
        continue
    ext = [float(np.ptp(C @ ax)) for ax in vt]
    order = sorted(range(len(ext)), key=lambda i: -ext[i])
    thin_ax = vt[order[-1]]
    ext0 = ext[order[0]] or 1.0
    cnt = {}
    for p in me.polygons:
        for k in p.edge_keys:
            cnt[k] = cnt.get(k, 0) + 1
    n_open = sum(1 for c in cnt.values() if c == 1)
    bv = BVHTree.FromPolygons(W, [p.vertices[:] for p in me.polygons])
    R = random.Random(5)
    ps = [p for p in me.polygons if p.area > 0]
    ps = R.sample(ps, 300) if len(ps) > 300 else ps
    m3 = mw.to_3x3()
    ts, smp = [], []
    for p in ps:
        n = m3 @ p.normal
        if n.length < 1e-9:
            continue
        n.normalize()
        c = mw @ p.center
        smp.append((c, n))
        t = 0.0
        for sg in (-1, 1):
            loc, _, idx, d = bv.ray_cast(c + n * sg * 1e-5 * ext0, n * sg, ext0)
            if loc is not None and idx != p.index:
                t = d
                break
        ts.append((t, p.area))
    area = sum(p.area for p in me.polygons)
    P = [p.vertices[:] for p in me.polygons]
    bnd = sorted({i for k, c in cnt.items() if c == 1 for i in k})
    bnd = [W[i] for i in (R.sample(bnd, 60) if len(bnd) > 60 else bnd)]
    e.to_mesh_clear()
    if not ts:
        continue
    ts.sort()
    tot, acc, tm = sum(a for _, a in ts), 0.0, ts[-1][0]
    for t, a in ts:
        acc += a
        if acc >= tot / 2:
            tm = t
            break
    rows.append({"name": o.name, "ext": sorted([round(x, 4) for x in ext], reverse=True), "n_open": n_open,
                 "solid": any(m.type == "SOLIDIFY" and m.show_render for m in o.modifiers),
                 "t_med": round(tm, 4), "area": round(area, 4), "zc": float(A[:, 2].mean()),
                 "flat": abs(float(thin_ax[2])) > 0.9})
    if n_open and tm == 0:      # 单层面片候选: 记下抽样面, 后面看它是否贴在别的物体表面上(标签/贴花/包边)
        cand.append((len(rows) - 1, len(objs), smp[:120], ext0, bnd))
    objs.append((W, P))
# 贴面: 抽样面沿 ±法线 eps 内打到别的物体 = 贴在宿主表面上的标签/贴花/苔藓/包边, over = 这类样本占比
if cand:
    V, F, own = [], [], []
    for k, (W, P) in enumerate(objs):
        off = len(V)
        V += W
        F += [tuple(i + off for i in f) for f in P]
        own += [k] * len(P)
    G = BVHTree.FromPolygons(V, F)
    for ri, k, smp, e0, bnd in cand:
        eps = 0.03 * e0 + 0.002
        hit = 0
        for c, n in smp:
            # mathutils is float32: a step below the coordinate's ulp never moves q -> endless loop (sol-sc q00277)
            st = max(1e-5 * e0, 1e-6 * max(abs(x) for x in c), 1e-7)
            for sg in (-1, 1):
                q = c + n * sg * st
                loc, _, idx, _ = G.ray_cast(q, n * sg, eps)
                for _ in range(64):     # skip own faces (double-sided / stacked layers), bounded
                    if loc is None or own[idx] != k or (loc - c).length >= eps:
                        break
                    q = loc + n * sg * st
                    loc, _, idx, _ = G.ray_cast(q, n * sg, max(eps - (q - c).length, 0.0))
                if loc is not None and own[idx] != k:
                    hit += 1
                    break
        rows[ri]["over"] = round(hit / max(1, len(smp)), 2)
        # 封口: 开放边界点 eps 内就有别的物体表面 = 多件拼成的封闭体上的一块面(箱盖端板/山墙), 不是孤立纸片
        rows[ri]["sealed"] = round(sum(1 for v in bnd if any(own[x[2]] != k for x in G.find_nearest_range(v, eps)))
                                   / max(1, len(bnd)), 2)
H = max(zmax - zmin, 1e-6)
for r in rows:
    r["z_rel"] = round((r.pop("zc") - zmin) / H, 3)
json.dump({"objs": rows, "zmin": zmin, "zmax": zmax}, open(out, "w"), indent=0)
print("THIN_OK", len(rows))
