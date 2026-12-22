"""手部穿模实测 (V3.1.7, 2026-11-23): 24 个采样帧上, 名字像手/手指的网格有多少比例顶点落在别的网格里面(3 方向射线奇偶, 2 票算在里面).
blender -b f.blend --python hand_probe.py -- out.json   输出每对 (手部件|其它件) 的逐帧比例; 判定在 hand_check.py."""
import bpy, sys, json, re
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

out = sys.argv[sys.argv.index('--') + 1]
sc = bpy.context.scene
# handle/handrail/handbrake 不是手; WGT-* 是骨架控制器形状, 不渲染
HAND = re.compile(r'hand(?!le|rail|brake|_?bar)|palm(?!_?tree|_?leaf|_?frond)|finger|thumb|knuckle|fist', re.I)   # grip/claw 常是刀柄、抓娃娃机, 不算
meshes = [o for o in sc.objects if o.type == 'MESH' and not o.hide_render and not o.name.upper().startswith(("WGT", "WIDGET"))]
hands = [o for o in meshes if HAND.search(o.name)]
others = [o for o in meshes if not HAND.search(o.name)]
fs, fe = sc.frame_start, sc.frame_end
frames = sorted(set(int(round(fs + i * (fe - fs) / 23)) for i in range(24)))
dirs = [Vector(d).normalized() for d in ((1, .13, .07), (-.11, 1, .17), (.05, -.09, 1))]


def world(o, dg):
    e = o.evaluated_get(dg)
    m = e.to_mesh()
    M = e.matrix_world
    v = [M @ x.co for x in m.vertices]
    f = [tuple(p.vertices) for p in m.polygons]
    e.to_mesh_clear()
    return v, f


def inside(bvh, p, maxd):
    votes = 0
    for d in dirs:
        n, q = 0, p
        for _ in range(40):
            h = bvh.ray_cast(q, d, maxd)
            if h[0] is None:
                break
            n += 1
            q = h[0] + d * 1e-4
        votes += n % 2
    return votes >= 2


rows = {}
for f in frames:
    sc.frame_set(f)
    dg = bpy.context.evaluated_depsgraph_get()
    H = {o.name: world(o, dg) for o in hands}
    for o in others:
        v, fa = world(o, dg)
        if len(fa) < 4:
            continue
        V = np.array(v)
        lo, hi = V.min(0), V.max(0)
        bvh = None
        for hn, (hv, _) in H.items():
            P = np.array(hv)
            if len(P) == 0:
                continue
            m = np.all((P >= lo) & (P <= hi), 1)
            if not m.any():
                continue
            if bvh is None:
                bvh = BVHTree.FromPolygons(v, fa)
            idx = np.nonzero(m)[0]
            if len(idx) > 200:
                idx = idx[np.linspace(0, len(idx) - 1, 200).astype(int)]
            k = sum(inside(bvh, Vector(P[i]), float(np.linalg.norm(hi - lo)) * 2) for i in idx)
            fr = k / len(P)
            if fr > 0:
                rows.setdefault("%s|%s" % (hn, o.name), {})[f] = round(fr, 3)
res = []
for k, d in rows.items():
    vals = [d.get(f, 0.0) for f in frames]
    res.append({"pair": k, "max": max(vals), "min": min(vals), "first": vals[0], "series": vals})
res.sort(key=lambda r: -(r["max"] - r["min"]))
json.dump({"frames": frames, "n_hands": len(hands), "pairs": res}, open(out, "w"), indent=1)
print("HAND_IN_DONE", len(hands), len(res))
