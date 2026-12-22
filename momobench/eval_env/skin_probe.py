# -*- coding: utf-8 -*-
"""蒙皮拉伸探测 (2026-11-25, V3.1.8-dev, 在 Blender 里跑, 确定性, 不调 VLM)。
动机: 蒙皮权重刷错时, 一部分顶点跟着骨骼走、另一部分留在原地(或跟错骨), 连接两边的边被拉成长条
(gemini q07185 骑手皮肤拉丝, glm-5.3 q00277 机械臂网格一半不跟导轨, kimi q00603 男孩关节撕裂)。
做法: 每个采样帧上, 所有骨架切到静息姿态取一次各蒙皮网格(带 Armature 修改器)的局部坐标边长, 再切回原姿态取一次;
  比值 > STRETCH 的边记为坏边(只看拉长)。同帧比较, 形态键/其他修改器两边都生效, 只差骨骼姿态; 用局部坐标, 物体整体缩放/位移不算。
  只看拓扑不变的网格(静息与当前顶点数/边数相同)。
  覆盖: 候选是场景里所有带 Armature 修改器的网格(不管首帧是否隐藏); 每个采样帧只检查当帧实际渲染可见的
  (逐帧遍历 view layer 集合 + 求值后 hide_render)。隐藏期间不记任何结果, 重新出现时以该帧为新的非骨骼形变基线
  (reference_frames), 避免把隐藏期间的姿态变化算成拉伸。没露过面的网格记入 uncovered_meshes。
  - 坏边还要绝对够长: 当前长度 >= 网格包围盒对角线的 MIN_ABS (排除细小褶皱处的长短变化)
  - 网格级: 坏边占比 >= SHARE_MIN 的帧数
用法: blender -b model.blend --python skin_probe.py -- <case_dir>  -> <case_dir>/skin.json
输出: level/meshes 之外, coverage/n_visible_skinned/uncovered_meshes 说明证据覆盖到哪些网格、采样了多少可见帧,
  topology_skipped/invalid_frames/budget_hit_at 说明哪些帧不可比或被预算截断(不可比 ≠ 无缺陷)。
"""
import json, os, sys, time
import bpy
import numpy as np

CASE = sys.argv[sys.argv.index("--") + 1]
NF = int(os.environ.get("SKIN_NF", 48))
STRETCH, MIN_ABS, SHARE_MIN = 2.5, 0.02, 0.002
SK_STRETCH = 10.0    # 非骨骼形变(形态键/其他修改器)相对首个采样帧的拉长门槛; 正常眨眼/张嘴 <= 5.2, 坏形态键几十上百
BUDGET = float(os.environ.get("SKIN_BUDGET", 300))
SIM_MODS = {"CLOTH", "SOFT_BODY", "FLUID", "PARTICLE_SYSTEM", "DYNAMIC_PAINT"}


def skinned(sc):
    out = []
    for ob in sc.objects:
        if ob.type != "MESH":
            continue
        if any(m.type == "ARMATURE" and m.object is not None and m.show_render for m in ob.modifiers):
            if not any(m.type in SIM_MODS for m in ob.modifiers):
                out.append(ob)
    return out


def render_visible(dg):
    eligible = set()
    def visit(lc):
        if lc.exclude or lc.collection.hide_render:
            return
        eligible.update(o.name for o in lc.collection.objects)
        for child in lc.children:
            visit(child)
    visit(bpy.context.view_layer.layer_collection)
    return {o.name for o in bpy.context.scene.objects if o.name in eligible
            and not o.evaluated_get(dg).hide_render}


def edge_len(ob, dg):
    ev = ob.evaluated_get(dg)
    me = ev.to_mesh()
    try:
        nv, ne = len(me.vertices), len(me.edges)
        if nv == 0 or ne == 0:
            return None, None, None
        co = np.empty(nv * 3, dtype=np.float64)
        me.vertices.foreach_get("co", co)
        co = co.reshape(-1, 3)
        ed = np.empty(ne * 2, dtype=np.int64)
        me.edges.foreach_get("vertices", ed)
        ed = ed.reshape(-1, 2)
        L = np.linalg.norm(co[ed[:, 0]] - co[ed[:, 1]], axis=1)
        diag = float(np.linalg.norm(co.max(0) - co.min(0)))
        return L, diag, ed
    finally:
        ev.to_mesh_clear()


def main():
    t0 = time.time()
    sc = bpy.context.scene
    fs, fe = sc.frame_start, sc.frame_end
    res = {"meshes": [], "level": "none"}
    obs = skinned(sc)
    res["n_skinned"] = len(obs)
    if fe - fs < 1 or not obs:
        res["note"] = "static_scene" if fe - fs < 1 else "no_skinned_mesh"
        return dump(res, t0)
    arms = {m.object for ob in obs for m in ob.modifiers if m.type == "ARMATURE" and m.object is not None}
    old = {a: a.data.pose_position for a in arms}

    def lens(rest_pose, visible_obs):
        for a in arms:
            a.data.pose_position = "REST" if rest_pose else old[a]
        bpy.context.view_layer.update()
        dg = bpy.context.evaluated_depsgraph_get()
        return {ob.name: edge_len(ob, dg) for ob in visible_obs}

    # 静息长度在每个采样帧上现取(同帧的形态键/其他修改器都已生效), 只有骨骼姿态不同 ->
    # 形态键做的眨眼/张嘴不算拉伸; 只看拉长(r>STRETCH), 骨骼缩放做的眨眼(压扁)不算
    picks = sorted(set(int(round(x)) for x in np.linspace(fs, fe, min(NF, fe - fs + 1))))
    seq = sc.rigidbody_world is not None or any(m.type in SIM_MODS for o in sc.objects for m in o.modifiers)
    walk = list(range(fs, fe + 1)) if seq else picks
    stat = {ob.name: {"frames": [], "max_share": 0.0, "max_ratio": 0.0, "max_bad_ratio": 0.0,
                      "max_rel_len": 0.0, "visible_samples": 0, "valid_samples": 0,
                      "reference_frames": []} for ob in obs}
    n_chk, R0, previous_visible = 0, {}, set()
    for f in walk:
        sc.frame_set(f)
        if f not in picks:
            continue
        if time.time() - t0 > BUDGET:
            res["budget_hit_at"] = f
            break
        dg = bpy.context.evaluated_depsgraph_get()
        dg.update()
        visible = render_visible(dg)
        current = [ob for ob in obs if ob.name in visible]
        current_names = {ob.name for ob in current}
        R = lens(True, current)
        P = lens(False, current)
        for n in current_names - previous_visible:
            R0[n] = R[n]
            stat[n]["reference_frames"].append(f)
        previous_visible = current_names
        n_chk += 1
        for n in current_names:
            s = stat[n]
            s["visible_samples"] += 1
            (L0, diag, E0), (L, _, E) = R[n], P[n]
            if L0 is None or L is None or diag <= 0 or E0.shape != E.shape or not np.array_equal(E0, E):
                s["topo_changed"] = True
                s.setdefault("topology_skipped", []).append(f)
                continue
            if not np.isfinite(L0).all() or not np.isfinite(L).all() or not np.isfinite(diag):
                s.setdefault("invalid_frames", []).append(f)
                continue
            s["valid_samples"] += 1
            s["n_edges"] = int(len(L0))
            ok = L0 > 1e-6 * diag
            r = np.where(ok, L / np.maximum(L0, 1e-12), 1.0)
            bad = ok & (r > STRETCH) & (L >= MIN_ABS * diag)
            # 形态键/其他修改器造成的撕扯(kimi q00603 Boy_Head 只有一个顶点组, 坏的是 Surprise 形态键, 边拉长 78 倍):
            # 静息姿态下与首个采样帧比, 门槛放高到 SK_STRETCH
            sk = np.zeros(len(L0), dtype=bool)
            rs = np.ones(len(L0))
            B0, _, BE = R0.get(n, (None, None, None))
            if B0 is not None and BE.shape == E0.shape and np.array_equal(BE, E0):
                ok0 = B0 > 1e-6 * diag
                rs = np.where(ok0, L0 / np.maximum(B0, 1e-12), 1.0)
                sk = ok0 & (rs > SK_STRETCH) & (L0 >= MIN_ABS * diag)
                if sk.any():
                    s["max_sk_ratio"] = max(s.get("max_sk_ratio", 0.0), round(float(rs.max()), 2))
                    bad = bad | sk
            share = float(bad.mean())
            s["max_ratio"] = max(s["max_ratio"], round(float(r.max()), 2))
            if bad.any():
                s["max_rel_len"] = max(s["max_rel_len"], round(float(L[bad].max() / diag), 3))
                s["max_bad_ratio"] = max(s["max_bad_ratio"], round(float(np.maximum(r, rs)[bad].max()), 2))
            if share > s["max_share"]:
                s["max_share"], s["worst"] = round(share, 4), f
            if share >= SHARE_MIN:
                s["frames"].append(f)
    for a, p in old.items():
        a.data.pose_position = p
    res.update(picks=len(picks), frames_checked=n_chk)
    rows = []
    res["uncovered_meshes"] = [n for n, s in stat.items() if not s["visible_samples"]]
    res["n_visible_skinned"] = sum(bool(s["visible_samples"]) for s in stat.values())
    res["coverage"] = [{"name": n, **{k: s.get(k) for k in ("visible_samples", "valid_samples", "reference_frames", "topology_skipped", "invalid_frames")}} for n, s in stat.items()]
    for n, s in stat.items():
        if not s["valid_samples"]:
            continue
        frac = len(s["frames"]) / max(s["valid_samples"], 1)
        rows.append(dict(name=n, frame_frac=round(frac, 3), **s))
    rows.sort(key=lambda r: (-r["max_share"] * (1 + r["frame_frac"]), r["name"]))
    res["meshes"] = rows[:20]
    hit = [r for r in rows if r["frames"]]
    # strong: 坏边拉长 >= 20 倍且至少 2 个采样帧。人工核对(11-25): gemini q07185 车架 214 倍、glm-5.3 q00277 软管 193 倍、
    # kimi q00603 头部形态键 204 倍都一眼可见; 3~29 倍(袜口/袖口/气瓶/mimo q00277 软管 29 倍)近景看不出明显撕扯,
    # 只记 mild 不罚。实测分布在 29 与 100 之间断开, 门槛取 50
    if any(r["max_bad_ratio"] >= 50 and len(r["frames"]) >= 2 for r in hit):
        res["level"] = "strong"
    elif hit:
        res["level"] = "mild"
    return dump(res, t0)


def dump(res, t0):
    res["seconds"] = round(time.time() - t0, 1)
    json.dump(res, open(os.path.join(CASE, "skin.json"), "w"), ensure_ascii=False, indent=1)
    print("SKIN_OK level=%s n=%d %.1fs" % (res["level"], len(res["meshes"]), res["seconds"]))


main()
