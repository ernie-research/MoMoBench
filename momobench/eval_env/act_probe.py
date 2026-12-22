# -*- coding: utf-8 -*-
"""动作完成度 probe (V3.1.8-dev, 11-26, 在 Blender 里跑, 确定性, 不调 VLM)。argv: -- out.json
沿场景时间轴稠密采样(最多 NS 帧), 每个演员(骨架 = 各骨头首尾点; 其它会动的物体 = 世界包围盒 8 角)算相邻采样帧的
平均位移 / 演员尺寸 = 速度。输出:
  - 全局活动曲线 (各演员速度之和) 的活跃区间 active_lo..active_hi (> 10% 的 p95), 尾部静止占比 tail_static_frac;
  - end_speed_ratio: 场景末帧附近 3 个采样的活动 / p95 (高 = 动作在末帧还没停, 可能被截断);
  - after_end_ratio: 关键帧超出 frame_end 时, frame_end 之后的运动量 / 区间内运动量 (高 = 动作做到一半被时间轴截掉);
  - bins: 时间轴分 NB 段, 每段活动量和最活跃的 3 个部件(骨头/物体名), 给 VLM 看"每段在动什么"。
"""
import bpy, sys, json, math
from mathutils import Vector

out = sys.argv[sys.argv.index("--") + 1]
sc = bpy.context.scene
NS, NB, MAXOBJ = 160, 12, 300
fs, fe = sc.frame_start, sc.frame_end


def key_range():
    lo, hi = None, None
    acts = set()
    for ob in bpy.data.objects:
        for idb in (ob, getattr(ob.data, "shape_keys", None) if ob.data else None):
            ad = getattr(idb, "animation_data", None) if idb else None
            if not ad:
                continue
            if ad.action:
                acts.add(ad.action)
            for tr in ad.nla_tracks:
                for st in tr.strips:
                    if st.action and not tr.mute:
                        acts.add(st.action)
    for a in acts:
        try:
            r = a.frame_range
        except Exception:  # noqa: BLE001
            continue
        lo = r[0] if lo is None else min(lo, r[0])
        hi = r[1] if hi is None else max(hi, r[1])
    return lo, hi


def actors():
    arms = [o for o in sc.objects if o.type == "ARMATURE"]
    others = [o for o in sc.objects if o.type in ("MESH", "EMPTY", "CURVE", "SURFACE", "META", "FONT")
              and not any(o.parent == a for a in arms) and not o.hide_render][:MAXOBJ]
    return arms, others


def pts(arms, others):
    d = {}
    for a in arms:
        mw = a.matrix_world
        for b in a.pose.bones:
            d["%s/%s" % (a.name, b.name)] = [mw @ b.head, mw @ b.tail]
    for o in others:
        mw = o.matrix_world
        d[o.name] = [mw @ Vector(c) for c in o.bound_box]
    return d


def main():
    klo, khi = key_range()
    hi = fe
    if khi is not None and khi > fe:
        hi = int(min(khi, fe + 2 * (fe - fs)))
    n = min(NS, hi - fs + 1)
    frames = sorted({int(round(fs + i * (hi - fs) / max(1, n - 1))) for i in range(n)})
    arms, others = actors()
    series = []
    for f in frames:
        sc.frame_set(f)
        series.append(pts(arms, others))
    # 只保留真正在动的部件; 尺寸 = 演员(骨架/物体)在首帧的包围盒对角线
    size = {}
    for k, v in series[0].items():
        actor = k.split("/")[0]
        size.setdefault(actor, []).extend(v)
    diag = {}
    for a, ps in size.items():
        lo = Vector((min(p.x for p in ps), min(p.y for p in ps), min(p.z for p in ps)))
        hi_ = Vector((max(p.x for p in ps), max(p.y for p in ps), max(p.z for p in ps)))
        diag[a] = max((hi_ - lo).length, 1e-3)
    sp = []      # per step: {part: speed}
    for i in range(1, len(frames)):
        st = {}
        for k, v in series[i].items():
            u = series[i - 1].get(k)
            if not u:
                continue
            m = sum((p - q).length for p, q in zip(v, u)) / len(v) / diag[k.split("/")[0]]
            if m > 1e-5:
                st[k] = m
        sp.append(st)
    act = [sum(s.values()) for s in sp]
    mids = [(frames[i] + frames[i + 1]) / 2 for i in range(len(sp))]
    inr = [i for i, m in enumerate(mids) if m <= fe]
    a_in = sorted(act[i] for i in inr) or [0]
    p95 = a_in[int(.95 * (len(a_in) - 1))]
    res = {"frame_start": fs, "frame_end": fe, "key_lo": klo, "key_hi": khi, "n_samples": len(frames),
           "n_moving_parts": len({k for s in sp for k in s})}
    if p95 <= 1e-4:
        res.update(static=True)
    else:
        on = [i for i in inr if act[i] > .1 * p95]
        alo, ahi = mids[on[0]], mids[on[-1]]
        tail = [act[i] for i in inr[-3:]]
        res.update(static=False, active_lo=round(alo, 1), active_hi=round(ahi, 1),
                   tail_static_frac=round((fe - ahi) / max(1, fe - fs), 3),
                   end_speed_ratio=round(sum(tail) / len(tail) / p95, 3),
                   after_end_ratio=round(sum(act[i] for i in range(len(sp)) if mids[i] > fe) / max(1e-9, sum(act[i] for i in inr)), 3))
        bins = []
        for b in range(NB):
            b0, b1 = fs + b * (fe - fs) / NB, fs + (b + 1) * (fe - fs) / NB
            idx = [i for i in inr if b0 <= mids[i] < b1 or (b == NB - 1 and mids[i] == b1)]
            tot = {}
            for i in idx:
                for k, v in sp[i].items():
                    tot[k] = tot.get(k, 0) + v
            top = sorted(tot.items(), key=lambda x: -x[1])[:3]
            bins.append({"f": [int(b0), int(b1)], "act": round(sum(act[i] for i in idx) / max(1e-9, p95 * max(1, len(idx))), 2),
                         "top": [[k.split("/")[-1], round(v / max(1, len(idx)) / p95, 2)] for k, v in top]})
        res["bins"] = bins
    json.dump(res, open(out, "w"), ensure_ascii=False, indent=1)


main()
