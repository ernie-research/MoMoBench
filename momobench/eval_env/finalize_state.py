#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""终态帧预处理(V3.1.4): 把 final.blend 跳到动画终态帧, 另存一份"评测副本"。

动机: 题面要求做动画的 case, 模型常把 blend 存在起始帧 —— 零件还散落在初始位置, 最后才拼成成品。
静态各阶段(四视角/特写/原生渲染/audit/facts/inspect/clip)读的是 blend 里存的当前帧, 于是评到的是
散件态而不是成品。这里把终态当成"交付物": 加载 -> 跳到 frame_end(含刚体/布料等模拟则从起始帧顺序步进,
否则缓存不成立) -> 另存。不删任何动画数据(audit 仍能数关键帧/骨架/物理), 不改任何物体, 只改当前帧。
动画层(render_anim_frames)读原文件 model_orig.blend, 不受影响。

保护: 终态帧若没有任何可见几何(物体飞出/被隐藏), 退回原始帧, 并在报告里写明。

用法: blender --background <orig.blend> --python finalize_state.py -- <out.blend> <report.json>
"""
import bpy, sys, json, time

ARGV = sys.argv[sys.argv.index("--") + 1:]
OUT, REPORT = ARGV[0], ARGV[1]
GEO = {"MESH", "CURVE", "SURFACE", "FONT", "META"}
SIM_MODS = {"CLOTH", "SOFT_BODY", "FLUID", "PARTICLE_SYSTEM", "DYNAMIC_PAINT"}
STEP_BUDGET = 420      # 秒: 顺序步进的时间预算, 超了就停在已到达的帧
MAX_SEQ_FRAMES = 2500

sc = bpy.context.scene
fs, fe, f0 = sc.frame_start, sc.frame_end, sc.frame_current
rep = {"frame_start": fs, "frame_end": fe, "frame_saved": f0, "mode": "unchanged", "frame_final": f0}


def geo_stats():
    dg = bpy.context.evaluated_depsgraph_get()
    n, lo, hi = 0, [1e30] * 3, [-1e30] * 3
    for ob in sc.objects:
        if ob.type not in GEO or ob.hide_render:
            continue
        try:
            ev = ob.evaluated_get(dg)
            for c in ev.bound_box:
                w = ev.matrix_world @ __import__("mathutils").Vector(c)
                for i in range(3):
                    lo[i], hi[i] = min(lo[i], w[i]), max(hi[i], w[i])
            n += 1
        except Exception:
            pass
    return n, [round(x, 3) for x in lo], [round(x, 3) for x in hi]


def main():
    if fe - fs < 1:
        rep["mode"] = "static_scene"
    else:
        seq = sc.rigidbody_world is not None or any(m.type in SIM_MODS for o in sc.objects for m in o.modifiers)
        rep["sequential_sim"] = seq
        n0, lo0, hi0 = geo_stats()
        rep["start_stats"] = [n0, lo0, hi0]
        t0 = time.time()
        reached = fs
        if seq:
            last = min(fe, fs + MAX_SEQ_FRAMES)
            rw = sc.rigidbody_world
            if rw is not None and rw.point_cache is not None:
                # 缓存范围对齐到动画范围; 另存后重载不会保留未烘焙的内存缓存, 所以必须烘焙
                rw.point_cache.frame_start, rw.point_cache.frame_end = fs, last
            for f in range(fs, last + 1):
                sc.frame_set(f)
                reached = f
                if time.time() - t0 > STEP_BUDGET:
                    rep["step_budget_hit"] = True
                    break
            try:
                sc.frame_set(fs)
                r = bpy.ops.ptcache.bake_all(bake=True)
                rep["baked"] = sorted(r)
                sc.frame_set(reached)
            except Exception as ex:
                rep["bake_error"] = repr(ex)[:120]
        else:
            sc.frame_set(fe)
            reached = fe
        n1, lo1, hi1 = geo_stats()
        rep["final_stats"] = [n1, lo1, hi1]
        if n1 == 0 and n0 > 0:
            sc.frame_set(f0)
            rep["mode"] = "fallback_saved_frame(no visible geometry at final frame)"
        else:
            rep["mode"] = "jumped_to_final" if reached != f0 else "unchanged"
            rep["frame_final"] = reached
    bpy.ops.wm.save_as_mainfile(filepath=OUT, copy=True)
    json.dump(rep, open(REPORT, "w"), ensure_ascii=False, indent=1)
    print("FINALIZE_OK", rep["mode"], rep["frame_saved"], "->", rep["frame_final"])


main()
