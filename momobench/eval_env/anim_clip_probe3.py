# -*- coding: utf-8 -*-
"""动画穿模探针 v3 (11-25 进 eval_env, anim_clip_check 调用; 由 dev/aclip_exp2 实验版转正)。相对 v1 (eval_env_v317/anim_clip_probe.py) 的改动:
  1) 特效名按"词"匹配 (EndGrain/Driver/Train/Member/Boundary 不再被当成特效); 线框/包围盒显示的辅助件算特效
  2) 运动演员上限 6 -> MAXACT
  3) 演员内部也查: 同一演员的两个部件之间有相对运动/形变才查 (手穿身体、头发穿头、车轮穿车身、机械臂自碰)
  4) 新指标 new_frac: 顶点相对基准帧(首个采样帧)"从外面进到里面"的最大深度 / 较小件尺寸。
     首帧就嵌着的(装配嵌套、包住整个场景的背景壳、握着的物体)不算, 只算运动中新出现的。
  5) 包围盒被大件整个包住时不再跳过 (整栋房子一个网格时角色穿墙也要能查到)
同时保留 v1 的 depth_frac, 输出里两套都有, 方便对照。
用法: blender -b x.blend --python anim_clip_probe2.py -- <case_dir>   写 <case_dir>/anim_clip2.json, aclip2/*.png
"""
import json, math, os, re, sys, time
import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree

sys.path.insert(0, os.environ.get("AX_DIR", os.path.dirname(os.path.abspath(__file__))))
import anim_extra as AX  # noqa: E402
import anim_clip_probe as P1  # noqa: E402  (复用 v1 的可见性/渲染函数; 导入时不跑 main)

CASE = sys.argv[sys.argv.index("--") + 1]
NF, BUDGET, TOP, MAXACT = 24, float(os.environ.get("AC_BUDGET", 420)), 3, 12
NF_DENSE = int(os.environ.get("AC_NF", 96))   # 11-25: 24 个采样帧之间的短暂穿模会漏, 稠密补帧(先查 24 帧, 预算内再补中间帧)
MAX_BETWEEN, MAX_WITHIN, MAX_WITHIN_MV, SAMPLE = 80, 60, 40, 1200
FX_SET = set(("smoke steam mist fog haze cloud clouds puff puffs vapor vapour spray splash ripple ripples foam water "
              "ocean sea lake river pond liquid fluid domain emitter particle particles spark sparks dust fire flame "
              "flames ember embers glow aura halo godray godrays volume volumetric caustic caustics label labels text "
              "lbl caption arrow gizmo ctrl control proxy collider bound bounds helper widget wgt rain snow bubble "
              "bubbles confetti trail trails ghost holo hologram grass foliage wisp wisps mote motes plume shockwave"
              ).split())


def words(s):
    s = re.sub(r"([a-z])([A-Z])", r"\1 \2", s)
    return [w.lower() for w in re.split(r"[^A-Za-z]+", s) if w]


def fx_name(s):
    ws = words(s)
    if any(w in FX_SET for w in ws):
        return True
    return bool(re.search(r"\b(god ray|light (beam|shaft|cone)|shadow catch)", " ".join(ws)))


def is_fx(ob):
    if fx_name(ob.name) or (ob.data is not None and fx_name(ob.data.name)) \
            or any(fx_name(c.name) for c in ob.users_collection):
        return True
    if any(m.type == "FLUID" and m.fluid_type == "DOMAIN" for m in ob.modifiers):
        return True
    if ob.display_type in ("WIRE", "BOUNDS"):
        return True
    mats = [s.material for s in ob.material_slots if s.material]
    return bool(mats) and all(P1.volumetric(m) for m in mats)


def sdist(pts, bvh, cap):
    """每点到 bvh 的有符号距离: 正 = 外侧, 负 = 内侧(最近面法线背侧); 超过 cap 记 +cap。"""
    out = np.full(len(pts), cap)
    for i, p in enumerate(pts):
        v = Vector(p)
        loc, nor, _, d = bvh.find_nearest(v, cap)
        if loc is not None:
            out[i] = -d if (v - loc).dot(nor) < 0 else d
    return out


def moving_actors(aser, cap):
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
    return sorted(ms, key=lambda a: -ms[a])[:cap]


def rel_moving(bxs, picks, a, b):
    """两件在采样帧之间的相对运动/形变幅度 (中心相对位移或尺寸变化, 场景单位; 不到较小件 1% 记 0)。"""
    rel, S = [], 1e9
    for f in picks:
        if a in bxs[f] and b in bxs[f]:
            A, B = bxs[f][a], bxs[f][b]
            rel.append(np.concatenate([(A[0] + A[1]) / 2 - (B[0] + B[1]) / 2, A[1] - A[0], B[1] - B[0]]))
            S = min(S, float(np.linalg.norm(A[1] - A[0])), float(np.linalg.norm(B[1] - B[0])))
    if len(rel) < 2:
        return False
    R = np.array(rel)
    m = float(np.abs(R - R[0]).max())
    # 有相对运动(>= 较小件 1%)时返回绝对幅度(场景单位), 否则 0。排序用绝对量: 按较小件归一时雀斑/眼白这类小件会排到最前
    return m if m >= 0.01 * max(S, 1e-9) else 0.0


def overlap(A, B):
    return bool(np.all(A[0] <= B[1]) and np.all(B[0] <= A[1]))

FAR = 1e18


def vol(lo, hi):
    d = np.maximum(hi - lo, 0)
    return float(d[0] * d[1] * d[2])


class Geo:
    """当前帧网格/BVH 缓存 + 基准帧(首个采样帧)网格, 用来算"新进到里面"的顶点。"""

    def __init__(self, sc):
        self.sc, self.base, self.bbvh, self.bsd, self.cur, self.dg = sc, {}, {}, {}, {}, None
        self.bminv, self.minv, self.kd = {}, {}, {}

    def _tris(self, n, dg):
        ob = self.sc.objects.get(n)
        return AX._world_tris(ob, dg) if ob is not None and ob.type in AX.GEO else None

    def _minv(self, n, dg):
        M = np.array(self.sc.objects[n].evaluated_get(dg).matrix_world)
        try:
            return np.linalg.inv(M)
        except np.linalg.LinAlgError:
            return None

    def snap_base(self, dg, names):
        for n in names:
            t = self._tris(n, dg)
            if t is not None:
                self.base[n], self.bminv[n] = t, self._minv(n, dg)

    def frame(self, dg):
        self.dg, self.cur, self.minv = dg, {}, {}

    def get(self, n):
        if n not in self.cur:
            t = self._tris(n, self.dg)
            self.cur[n] = (t, BVHTree.FromPolygons(t[0].tolist(), t[1].tolist()) if t is not None else None)
        return self.cur[n]

    def _bvh0(self, nb):
        if nb not in self.bbvh:
            t = self.base[nb]
            self.bbvh[nb] = BVHTree.FromPolygons(t[0].tolist(), t[1].tolist())
        return self.bbvh[nb]

    def base_kd(self, na, nb):
        """基准帧 na 插在 nb 里面的顶点, 换到 nb 自身坐标系建 KD 树 + 各点深度。没有基准 = None。
        用来认\"同一块地方原来就插着\"(转动的轮子/齿轮顶点会换位置, 但占的地方不变)。"""
        k = (na, nb)
        if k not in self.kd:
            self.kd[k] = None
            if na in self.base and nb in self.base and self.bminv.get(nb) is not None:
                co, cb = self.base[na][0], self.base[nb][0]
                m = np.all((co >= cb.min(0)) & (co <= cb.max(0)), 1)
                pts = co[m]
                if len(pts) > 4 * SAMPLE:
                    pts = pts[np.linspace(0, len(pts) - 1, 4 * SAMPLE).astype(int)]
                dep = -sdist(pts, self._bvh0(nb), FAR) if len(pts) else np.zeros(0)
                keep = dep > 0
                Mi = self.bminv[nb]
                loc = pts[keep] @ Mi[:3, :3].T + Mi[:3, 3]
                kd = KDTree(max(len(loc), 1))
                for i, p in enumerate(loc):
                    kd.insert(Vector(p), i)
                kd.balance()
                self.kd[k] = (kd, dep[keep], abs(np.linalg.det(Mi[:3, :3])) ** (1 / 3))
        return self.kd[k]

    def spatial_base(self, na, nb, pts, r):
        """pts(世界坐标, na 当前在 nb 里面的点) 附近 r 内基准帧插在 nb 里的最大深度; 没有基准 = None。"""
        b = self.base_kd(na, nb)
        if b is None:
            return None
        if nb not in self.minv:
            self.minv[nb] = self._minv(nb, self.dg)
        Mi = self.minv[nb]
        if Mi is None:
            return None
        kd, dep, sc0 = b
        loc = pts @ Mi[:3, :3].T + Mi[:3, 3]
        rl = r * abs(np.linalg.det(Mi[:3, :3])) ** (1 / 3)
        out = np.zeros(len(pts))
        if len(dep):
            for i, p in enumerate(loc):
                hs = kd.find_range(Vector(p), rl)
                if hs:
                    out[i] = max(dep[h[1]] for h in hs)
        return out

    def base_sd(self, na, nb, idx, n_now):
        """na 的 idx 顶点在基准帧相对 nb 的有符号距离。基准帧没有 na 或 nb = 全在外面;
        顶点数变了(拓扑变化) = None (逐点对不上, 只用 spatial_base)。"""
        if na not in self.base or nb not in self.base:
            return np.full(len(idx), np.inf), False
        co = self.base[na][0]
        if len(co) != n_now:
            return None, True
        if nb not in self.bbvh:
            t = self.base[nb]
            self.bbvh[nb] = BVHTree.FromPolygons(t[0].tolist(), t[1].tolist())
        arr = self.bsd.setdefault((na, nb), np.full(len(co), np.nan))
        need = idx[np.isnan(arr[idx])]
        if len(need):
            arr[need] = sdist(co[need], self.bbvh[nb], FAR)
        return arr[idx], False


def side(G, na, nb, lo, hi, cap):
    """na 落在交盒里的顶点 vs nb 的面。返回 (v1 深度, v1 内侧占比, 新增深度, 新增点数, topo)。
    v1 深度: 在内侧且最近面距离 < cap 的最大深度 (同 anim_extra._inside)。
    新增深度: 内侧顶点(同 v1 口径)比基准帧多插进去的最大深度; 基准帧没这件 = 当作原来在外面。"""
    co = G.get(na)[0][0]
    idx = np.where(np.all((co >= lo) & (co <= hi), 1))[0]
    if len(idx) == 0:
        return 0.0, 0.0, 0.0, 0, False
    if len(idx) > SAMPLE:
        idx = idx[np.linspace(0, len(idx) - 1, SAMPLE).astype(int)]
    dep = -sdist(co[idx], G.get(nb)[1], FAR)
    ins = (dep > 0) & (dep < cap)
    d1 = float(dep[ins].max()) if ins.any() else 0.0
    base, topo = G.base_sd(na, nb, idx, len(co))
    grow = np.zeros(len(idx))
    if ins.any():
        g = dep[ins].copy()
        if base is not None:                                     # 逐点: 比基准帧同一顶点多插进去的深度
            g = np.minimum(g, dep[ins] - np.maximum(0.0, -base[ins]))
        sb = G.spatial_base(na, nb, co[idx][ins], 0.05 * 2 * cap)  # 按位置: 比基准帧同一处多插进去的深度
        if sb is not None:
            g = np.minimum(g, dep[ins] - sb)
        grow[ins] = g
    dn = float(grow.max()) if len(grow) else 0.0
    return d1, float(ins.mean()), max(dn, 0.0), int((grow > 0.01 * cap).sum()), topo


def pair_hit(G, na, nb, bx):
    (ta, ba), (tb, bb) = G.get(na), G.get(nb)
    if ba is None or bb is None:
        return None
    A, B = bx[na], bx[nb]
    nested = (np.all(B[0] <= A[0]) and np.all(A[1] <= B[1])) or (np.all(A[0] <= B[0]) and np.all(B[1] <= A[1]))
    if not nested and not ba.overlap(bb):
        return None                                  # 面不相交、也不是整个装在里面
    lo, hi = np.maximum(A[0], B[0]), np.minimum(A[1], B[1])
    S = max(min(float(np.linalg.norm(A[1] - A[0])), float(np.linalg.norm(B[1] - B[0]))), 1e-9)
    ra, rb = side(G, na, nb, lo, hi, 0.5 * S), side(G, nb, na, lo, hi, 0.5 * S)
    d1, dn = max(ra[0], rb[0]), max(ra[2], rb[2])
    if d1 <= 0 and dn <= 0:
        return None
    return {"a": na, "b": nb, "depth_m": round(d1, 4), "depth_frac": round(d1 / S, 3),
            "inside_frac": round(max(ra[1], rb[1]), 3), "new_m": round(dn, 4), "new_frac": round(dn / S, 3),
            "new_n": ra[3] + rb[3], "topo": bool(ra[4] or rb[4])}

def frame_pairs(bx, actors, owner, moving, relmv):
    """当前帧要查的对: (between 列表, within 列表), 各按 (是否整个装在里面, -交盒体积) 排, 截断。"""
    def key(A, B):
        lo, hi = np.maximum(A[0], B[0]), np.minimum(A[1], B[1])
        nested = (np.all(B[0] <= A[0]) and np.all(A[1] <= B[1])) or (np.all(A[0] <= B[0]) and np.all(B[1] <= A[1]))
        return (bool(nested), -vol(lo, hi))
    mvset, btw, wit = set(moving), [], []
    for a in moving:
        mem = [m for m in actors[a] if m in bx]
        for oa in mem:
            A = bx[oa]
            for nb, B in bx.items():
                o = owner.get(nb)
                if o == a or (o in mvset and nb < oa) or not overlap(A, B):
                    continue
                btw.append((key(A, B), oa, nb))
        for i, x in enumerate(mem):
            for y in mem[i + 1:]:
                k = (x, y) if x < y else (y, x)
                if relmv.get(k) and overlap(bx[x], bx[y]):
                    wit.append((key(bx[x], bx[y]), k[0], k[1]))
    btw.sort(key=lambda t: t[0])
    wit.sort(key=lambda t: t[0])
    # 11-25: 部件多的角色(gpt-6.1 q00603 有 3 万多对相对运动件)按交盒体积只取前 60 对, 全被发绺/眼球这类大交盒占满,
    # 挥手的手和头/身体从来没查过。另按相对运动幅度再取 MAX_WITHIN_MV 对: 穿模多半出在相对动得最多的两件之间
    rest = sorted(wit[MAX_WITHIN:], key=lambda t: -relmv.get((t[1], t[2]), 0.0))
    return [t[1:] for t in btw[:MAX_BETWEEN]], [t[1:] for t in wit[:MAX_WITHIN] + rest[:MAX_WITHIN_MV]]


def rel_table(bxs, picks, actors, moving):
    out = {}
    for a in moving:
        mem = sorted({m for f in picks for m in actors[a] if m in bxs.get(f, {})})
        for i, x in enumerate(mem):
            for y in mem[i + 1:]:
                out[(x, y)] = rel_moving(bxs, picks, x, y)
    return out


def group(hits, final, owner):
    by = {}
    for h in hits:
        k = frozenset((h["a"], h["b"]))
        r = by.setdefault(k, {"a": h["a"], "b": h["b"], "actor_a": owner.get(h["a"]), "actor_b": owner.get(h["b"]),
                              "within_actor": owner.get(h["a"]) == owner.get(h["b"]), "frames": [], "frames_v1": [],
                              "max_new_frac": 0.0, "max_new_m": 0.0, "max_depth_frac": 0.0, "max_depth_m": 0.0,
                              "inside_frac": 0.0, "worst": None, "worst_v1": None, "topo": False})
        if h["new_frac"] >= 0.04:
            r["frames"].append(h["frame"])
        if h["depth_frac"] >= 0.04:
            r["frames_v1"].append(h["frame"])
        if h["new_frac"] > r["max_new_frac"]:
            r.update(max_new_frac=h["new_frac"], max_new_m=h["new_m"], worst=h["frame"])
        if h["depth_frac"] > r["max_depth_frac"]:
            r.update(max_depth_frac=h["depth_frac"], max_depth_m=h["depth_m"], worst_v1=h["frame"])
        r["inside_frac"] = max(r["inside_frac"], h["inside_frac"])
        r["topo"] = r["topo"] or h["topo"]
    rows = []
    for k, r in by.items():
        if r["max_new_frac"] < 0.04 and r["max_depth_frac"] < 0.06:
            continue
        f = final.get(k) or {}
        r["final_new_frac"] = f.get("new_frac", 0.0)
        r["final_depth_frac"] = f.get("depth_frac", 0.0)
        r["n_frames"], r["n_frames_v1"] = len(r["frames"]), len(r["frames_v1"])
        r["static_new"] = r["final_new_frac"] >= 0.7 * r["max_new_frac"] > 0
        # 11-25: 一直插到终帧的新增穿插, 只有静态穿模判官真看过这一对(clip.json candidate_pairs)才让给静态那边;
        # 静态没挑中的(gpt-6.1 q00603 挥手时上臂穿进无袖球衣, 终帧仍举着手)仍算动画穿模候选
        if r["static_new"] and STATIC is not None and k not in STATIC:
            r["static_new"], r["static_unjudged"] = False, True
        r["score"] = round(r["max_new_frac"] * (1 + r["n_frames"]), 4)
        rows.append(r)
    rows.sort(key=lambda r: -r["score"])
    top, used = [], set()
    for r in rows:
        if r["static_new"] or r["max_new_frac"] < 0.06 or not (r["n_frames"] >= 2 or r["max_new_frac"] >= 0.15):
            continue
        # 11-25: 同系列件(TrackAnchor_-1_9_w / TrackAnchor_1_10 ...)算一对, 免得 40 个螺栓把真正的夹爪穿工件挤出前 3
        ak = ("W", _fam(r["a"]), _fam(r["b"])) if r["within_actor"] else \
            frozenset((_fam(r["actor_a"] or r["a"]), _fam(r["actor_b"] or r["b"])))
        if ak not in used:
            used.add(ak)
            top.append(r)
        if len(top) == TOP:
            break
    return top, rows

def _static_pairs():
    """静态穿模判官看过的对; 没有 clip.json(离线实验) = None, 沿用旧口径(终帧还在的都让给静态)。"""
    try:
        d = json.load(open(os.path.join(CASE, "clip.json")))
    except (OSError, ValueError):
        return None
    return {frozenset((p["a"], p["b"])) for p in d.get("candidate_pairs") or []}


STATIC = _static_pairs()


def _fam(n):
    return re.sub(r"(?:[._ ]+[-+]?\d+(?:\.\d+)?)+(?:_[A-Za-z])?$", "", n) or n


def main():
    t0 = time.time()
    sc = bpy.context.scene
    P1.unhide(sc)
    fs, fe = sc.frame_start, sc.frame_end
    odir = os.path.join(CASE, "aclip3")
    os.makedirs(odir, exist_ok=True)
    for f in os.listdir(odir):
        os.remove(os.path.join(odir, f))
    res = {"version": "probe2", "frame_start": fs, "frame_end": fe, "pairs": [], "level": "none"}

    def done(**kw):
        res.update(kw)
        res["seconds"] = round(time.time() - t0, 1)
        json.dump(res, open(os.path.join(CASE, "anim_clip3.json"), "w"), ensure_ascii=False, indent=1)
        print("ACLIP2_OK level=%s pairs=%d %.1fs" % (res["level"], len(res["pairs"]), res["seconds"]))

    if fe - fs < 1:
        return done(note="static_scene")
    base = sorted(set(int(round(x)) for x in np.linspace(fs, fe, NF)))
    picks = sorted(set(base) | set(int(round(x)) for x in np.linspace(fs, fe, min(NF_DENSE, fe - fs + 1))))
    seq = sc.rigidbody_world is not None or any(m.type in P1.SIM_MODS for o in sc.objects for m in o.modifiers)
    walk = list(range(fs, fe + 1)) if seq else picks
    chid = P1.coll_hidden(sc)
    fx = {o.name for o in sc.objects if o.type in AX.GEO and is_fx(o)}
    actors = AX.actor_map(sc)
    owner = {m: a for a, mem in actors.items() for m in mem}
    res.update(picks=picks, seq=seq, n_fx=len(fx), fx_sample=sorted(fx)[:20])
    bxs, aser = {}, {}
    for f in walk:                                   # 第一遍: 包围盒 -> 运动演员
        sc.frame_set(f)
        if f in picks:
            dg = bpy.context.evaluated_depsgraph_get()
            vis = P1.visible(sc, dg, chid) - fx
            bxs[f] = {k: v for k, v in AX.boxes(sc, dg).items() if k in vis}
            for a, b in AX.actor_boxes(bxs[f], actors).items():
                aser.setdefault(a, {})[f] = b
    if not aser:
        return done(note="no_geometry")
    moving = moving_actors(aser, MAXACT)
    res["moving_actors"] = moving
    if not moving:
        return done(note="no_moving_actor")
    relmv = rel_table(bxs, picks, actors, moving)
    fp = {f: frame_pairs(bxs[f], actors, owner, moving, relmv) for f in picks}
    names = {n for b, w in fp.values() for p in b + w for n in p}
    res.update(n_rel_pairs=sum(1 for v in relmv.values() if v), n_between=sum(len(b) for b, _ in fp.values()),
               n_within=sum(len(w) for _, w in fp.values()))
    G = Geo(sc)
    hits, final, n_clip, t_clip = [], {}, 0, 0.0
    order = walk if seq else [f for f in base if f != fe] + [f for f in picks if f not in set(base)] + [fe]   # 终帧最后查: 静态基线要覆盖补帧里的候选对
    for f in order:                                  # 第二遍: 首个采样帧存基准, 各采样帧查穿插(先 24 基础帧, 再补帧)
        sc.frame_set(f)
        if f not in picks or (t_clip > BUDGET and f != fe):
            continue
        t1 = time.time()
        dg = bpy.context.evaluated_depsgraph_get()
        G.frame(dg)
        if f == picks[0]:
            G.snap_base(dg, names & set(bxs[f]))
        hs = []
        for na, nb in fp[f][0] + fp[f][1]:
            h = pair_hit(G, na, nb, bxs[f])
            if h:
                h["frame"] = f
                hs.append(h)
        hits += hs
        n_clip += 1
        if f == fe:
            final = {frozenset((h["a"], h["b"])): h for h in hs}
            seen = {frozenset((h["a"], h["b"])) for h in hits
                    if h["frame"] != fe and (h["new_frac"] >= 0.04 or h["depth_frac"] >= 0.06)}
            for k in list(seen - set(final))[:60]:
                a, b = sorted(k)
                if a in bxs[f] and b in bxs[f] and overlap(bxs[f][a], bxs[f][b]):
                    final[k] = pair_hit(G, a, b, bxs[f]) or {}
        t_clip += time.time() - t1
    G.cur = {}
    res.update(n_dense=len(picks), frames_checked=n_clip, clip_seconds=round(t_clip, 1), budget_hit=t_clip > BUDGET)
    top, rows = group(hits, final, owner)
    scale = float(sc.unit_settings.scale_length) or 1.0
    for r in rows:
        r["max_depth_m"] = round(r["max_depth_m"] * scale, 4)
        r["max_new_m"] = round(r["max_new_m"] * scale, 4)
    res.update(n_rows=len(rows), rows=rows[:40])
    if not top:
        return done()
    cam = P1.setup_render(sc)
    scam = sc.camera if sc.camera is not None and not sc.camera.hide_render else None
    want = {}
    for i, r in enumerate(top):
        want.setdefault(r["worst"], []).append((i, r))
    for f in (walk if seq else sorted(want)):        # 第三遍: 每对最深那帧渲图
        sc.frame_set(f)
        for i, r in want.get(f, []):
            r["images"] = P1.closeups(sc, cam, scam, r, bxs[f], i, odir)
    done(pairs=top, level="cand")


if __name__ == "__main__":
    main()
