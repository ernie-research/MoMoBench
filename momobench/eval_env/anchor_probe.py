# -*- coding: utf-8 -*-
"""布面挂接 / 穿顶 probe (V3.1.8-dev, 11-26). argv: -- out.json
帐篷布/门帘/旗/帆/横幅这类软件 (名字匹配 CLOTH) 两件事:
1) 挂接: 首帧该件顶点里离 非布件、非地面 的物体表面 eps (3% 最长边 + 2 mm) 以内的 = 锚点 (挂在杆/架/宿主上);
   没有就取最高 10% 顶点 (无宿主, 看绝对位移). 逐采样帧 (<= 48) 量锚点相对宿主上对应点的漂移 / ext0
   (宿主自己在动, 比如车篷跟车走, 不算漂移). drift_frames = 漂移 > 15% ext0 的帧.
2) 穿顶: 该件顶点向上射线命中最多的别的物体 = 顶 (>= 30% 顶点打到它). 逐帧看该件顶点向下射线先打到顶的
   (= 顶点在顶面之上, 布从屋顶戳出去 / 门帘没裁到屋顶斜面), 高出 eps 以上的顶点占比 poke 与最大高出 poke_h / ext0.
"""
import bpy, sys, json, re
from mathutils import Vector
from mathutils.bvhtree import BVHTree

out = sys.argv[sys.argv.index("--") + 1]
CLOTH = re.compile(r"canvas|flap|tent|cloth|banner|flag|pennant|sail|curtain|drape|awning|canopy|tarp|cover|veil|cape|fabric", re.I)
POLE = re.compile(r"pole|frame|mast|post|stake|rope|ridge|rod|staff|peg|strut|bracket|support|finial|spire|crown|tree|foliage|leaf|leaves|bush", re.I)
GROUND = re.compile(r"ground|terrain|floor|landscape|\bbase\b|_base|base_", re.I)
sc = bpy.context.scene
fs, fe = sc.frame_start, sc.frame_end
UP, DN = Vector((0, 0, 1)), Vector((0, 0, -1))


def mesh(o, dg):
    e = o.evaluated_get(dg)
    me = e.to_mesh()
    W = [e.matrix_world @ v.co for v in me.vertices]
    F = [p.vertices[:] for p in me.polygons]
    e.to_mesh_clear()
    return W, F


def sheet(W):
    """布是片: 主成分最薄方向 < 最长的 12%, 中间方向 > 最长的 15% (排除实心块和细杆)"""
    import numpy as np
    A = np.array([tuple(p) for p in W])
    C = A - A.mean(0)
    try:
        vt = np.linalg.svd(C, full_matrices=False)[2]
    except Exception:
        return False
    e = sorted((float(np.ptp(C @ ax)) for ax in vt), reverse=True)
    return e[0] > 0 and e[2] < 0.12 * e[0] and e[1] > 0.15 * e[0]


def ext(W):
    return max(max(p[i] for p in W) - min(p[i] for p in W) for i in range(3)) if W else 0.0


sc.frame_set(fs)
dg = bpy.context.evaluated_depsgraph_get()
meshes = [o for o in sc.objects if o.type == "MESH" and o.visible_get() and not o.hide_render]
cand = [o.name for o in meshes if CLOTH.search(o.name) and not POLE.search(o.name)]
res = {"fs": fs, "fe": fe, "parts": []}
if cand:
    geo = {o.name: mesh(o, dg) for o in meshes}
    cand = [n for n in cand if len(geo[n][0]) >= 3 and sheet(geo[n][0])]
    ex = {n: ext(W) for n, (W, _) in geo.items()}
    step = max(1, (fe - fs) // 48)
    frames = list(range(fs, fe + 1, step))
    rows = {}
    for n in cand:
        W, F = geo[n]
        if len(W) < 3 or not F:
            continue
        e0 = ex[n] or 1.0
        eps = 0.03 * e0 + 0.002

        def flat_big(m):
            Wm = geo[m][0]
            hz = max(max(p.x for p in Wm) - min(p.x for p in Wm), max(p.y for p in Wm) - min(p.y for p in Wm))
            return GROUND.search(m) or (hz > 4 * e0 and max(p.z for p in Wm) - min(p.z for p in Wm) < 0.1 * hz)
        V, Fc, own, vix = [], [], [], []
        for m, (W2, F2) in geo.items():
            if m == n or not F2 or m in cand or flat_big(m):
                continue
            off = len(V)
            V += W2
            vix += [(m, i) for i in range(len(W2))]
            Fc += [tuple(i + off for i in f) for f in F2]
            own += [m] * len(F2)
        anc, host = [], {}
        if Fc:
            G = BVHTree.FromPolygons(V, Fc)
            for i, p in enumerate(W):
                loc, _, idx, d = G.find_nearest(p, eps)
                if loc is not None:
                    f = Fc[idx]
                    j = min(f, key=lambda k: (V[k] - loc).length)
                    anc.append((i, vix[j]))
                    host[own[idx]] = host.get(own[idx], 0) + 1
        src = "contact"
        zs = [p.z for p in W]
        up = [a for a in anc if W[a[0]].z >= min(zs) + 0.5 * (max(zs) - min(zs))]
        if up:      # 布是从上面挂住的: 下摆碰到底梁/箱子只是碰着, 挂接点取上半部的接触点
            anc = up
        if not anc:
            zs = [p.z for p in W]
            zt = max(zs) - 0.1 * (max(zs) - min(zs))
            anc = [(i, None) for i, p in enumerate(W) if p.z >= zt]
            src = "top"
        # 顶: 别的物体(含布件, 不含自己和地面)里, 被本件顶点向上射线打到最多的
        V2, F3, own2 = [], [], []
        for m, (W2, F2) in geo.items():
            if m == n or not F2 or flat_big(m):
                continue
            off = len(V2)
            V2 += W2
            F3 += [tuple(i + off for i in f) for f in F2]
            own2 += [m] * len(F2)
        roof, G2 = None, None
        if F3:
            G2 = BVHTree.FromPolygons(V2, F3)
            sub = W[::max(1, len(W) // 200)]
            hit = {}
            for p in sub:
                loc, _, idx, d = G2.ray_cast(p + UP * 1e-4 * e0, UP, 3 * e0)
                if loc is not None:
                    hit[own2[idx]] = hit.get(own2[idx], 0) + 1
            if hit:
                r = max(hit, key=hit.get)
                if hit[r] >= 0.3 * len(sub) and ex[r] >= 0.5 * e0 and not POLE.search(r):    # 架子/杆在布上方是外骨架, 不是顶
                    roof = r
        lay = 0.0
        if roof:    # 贴着顶铺的一层(条纹/贴花/罩布): 大部分顶点就在顶面 eps 内, 不算戳穿
            Gr = BVHTree.FromPolygons(*geo[roof])
            lay = sum(1 for p in W if Gr.find_nearest(p, eps)[0] is not None) / len(W)
            if lay >= 0.6:
                roof = None
        closed = False
        if roof:
            cnt = {}
            for f in geo[roof][1]:
                for k in range(len(f)):
                    e = tuple(sorted((f[k], f[(k + 1) % len(f)])))
                    cnt[e] = cnt.get(e, 0) + 1
            closed = all(c == 2 for c in cnt.values())
        inside = False
        if roof and closed:     # 中心在封闭宿主实体里面 = 裹在宿主上的(鞍布/罩衣), 不是挂在顶下面的布
            c0 = sum(W, Vector()) / len(W)
            loc, nr, _, _ = Gr.ray_cast(c0, UP, 3 * e0)
            inside = loc is not None and nr.z > 0
        rows[n] = {"W0": W, "anc": anc, "e0": e0, "eps": eps, "src": src, "roof": roof,
                   "host": max(host, key=host.get) if host else None, "lay": lay, "closed": closed, "inside": inside, "G2": G2, "mv": [], "dr": [], "pk": []}
    need = {m for r in rows.values() for _, h in r["anc"] if h for m in [h[0]]} | {r["roof"] for r in rows.values() if r["roof"]}
    H0 = {m: geo[m][0] for m in need}
    for f in frames:
        sc.frame_set(f)
        dg = bpy.context.evaluated_depsgraph_get()
        Hf = {m: mesh(bpy.data.objects[m], dg) for m in need}
        Rb = {m: BVHTree.FromPolygons(*Hf[m]) for m in {r["roof"] for r in rows.values() if r["roof"]} if Hf[m][1]}
        for n, r in rows.items():
            W, Fn = mesh(bpy.data.objects[n], dg)
            if len(W) != len(r["W0"]):
                continue
            d = [(a - b).length for a, b in zip(W, r["W0"])]
            r["mv"].append(max(d))
            dd = []
            for i, h in r["anc"]:
                v = W[i] - r["W0"][i]
                if h and len(Hf[h[0]][0]) == len(H0[h[0]]):
                    v = v - (Hf[h[0]][0][h[1]] - H0[h[0]][h[1]])
                dd.append(v.length)
            r["dr"].append((f, max(dd)))
            if r["roof"] in Rb:
                B = Rb[r["roof"]]
                sub = W[::max(1, len(W) // 200)]
                hs = []
                for p in sub:
                    loc, nr, _, dz = B.ray_cast(p + UP * 1e-4 * r["e0"], DN, 2 * r["e0"])
                    # 封闭的顶(实心梁/楣/帐篷体): 向下先打到的是朝下的面 = 顶点在实体里面(插进去挂着), 不算在顶面之上
                    # 还要求该点悬空(eps 内没贴着别的物体): 贴在另一片布/顶上的条纹、包边不算
                    if loc is not None and dz > r["eps"] and not (r["closed"] and nr.z < 0) \
                            and r["G2"].find_nearest(p, r["eps"])[0] is None:
                        hs.append(dz)
                # 真戳穿: 这一帧布面和顶面确实相交(只是叠在上方有间隙的多层布/贴片不算)
                if hs and not BVHTree.FromPolygons(W, Fn).overlap(B):
                    hs = []
                r["pk"].append((f, len(hs) / len(sub), max(hs or [0])))
    for n, r in rows.items():
        e0 = r["e0"]
        pk = [x for x in r["pk"] if x[1] > 0.05]
        res["parts"].append({"name": n, "ext0": round(e0, 3), "n_vert": len(r["W0"]), "n_anchor": len(r["anc"]), "src": r["src"],
                             "host": r["host"], "roof": r["roof"], "lay": round(r["lay"], 2), "closed": r["closed"], "inside": r["inside"], "move_max": round(max(r["mv"] or [0]) / e0, 3),
                             "drift_max": round(max([x for _, x in r["dr"]] or [0]) / e0, 3),
                             "drift_frames": [f for f, x in r["dr"] if x > 0.15 * e0][:40], "n_frames": len(r["dr"]),
                             "poke0": round(r["pk"][0][1], 3) if r["pk"] else None,
                             "poke_max": round(max([x[1] for x in r["pk"]] or [0]), 3),
                             "poke_h": round(max([x[2] for x in r["pk"]] or [0]) / e0, 3),
                             "poke_frames": [f for f, _, _ in pk][:40]})
json.dump(res, open(out, "w"), indent=0)
print("ANCHOR_OK", len(res["parts"]))
