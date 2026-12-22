#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""基于 facts.json(inspect_blend.py 产物)的结构检查器。

与 score_engine.run_check 里既有 17 种检查器的分工:
  既有检查器多数只看"名字里有没有 xxx"(names_match 等, 约占 L3_script 的 59%), 本模块补上
  "名字之外的结构证据": 几何佐证、修改器/约束参数、骨骼层级与绑定方式、动画跨度、材质节点。
**只新增检查器类型, 不改旧检查器** —— rubric 里没引用这些类型的题, 分数与旧口径逐位相同。
返回 0~1; facts 缺失/该分区出错返回 None (score_engine 会把该项从层内均值里剔掉并重归一)。

args 约定见各函数; 都在 FACTS_CHECKERS 里登记, score_engine.run_check 先查这张表。
"""
import re


def _clamp(x, lo=0.0, hi=1.0):
    return max(lo, min(hi, x))


def _objs(f):
    return (f.get("objects") or {}).get("list")


def obj_geom_match(f, a):
    """名字命中 pattern 的 mesh 里, 有几个**几何上站得住**(非 8 顶点方盒、顶点数/尺寸达标)。
    args: pattern, n=1, min_verts=12, min_dim_m=0.0, allow_box=false"""
    rows = _objs(f)
    if rows is None:
        return None
    pat = re.compile(a["pattern"], re.I)
    mv, md, box_ok = a.get("min_verts", 12), a.get("min_dim_m", 0.0), a.get("allow_box", False)
    good = 0
    for r in rows:
        if r["type"] != "MESH" or not pat.search(r["name"]) or r.get("hide_render"):
            continue
        if (r.get("bare_box") and not box_ok) or r.get("verts", 0) < mv or max(r["dims"]) < md:
            continue
        good += 1
    return _clamp(good / a.get("n", 1)) ** 1.3


def modifier_ge(f, a):
    """args: type(如 SUBSURF/MIRROR/ARRAY/BEVEL/NODES), n=1"""
    rows = _objs(f)
    if rows is None:
        return None
    n = sum(1 for r in rows for m in r.get("modifiers", []) if m["type"] == a["type"])
    return _clamp(n / a.get("n", 1))


def constraint_ge(f, a):
    """物体约束 + 骨骼姿态约束合计。args: type, n=1"""
    rows = _objs(f)
    if rows is None:
        return None
    n = sum(1 for r in rows for c in r.get("constraints", []) if c["type"] == a["type"])
    for arm in f.get("armatures") or []:
        n += sum(1 for c in arm.get("pose_constraints", []) if c["type"] == a["type"])
    return _clamp(n / a.get("n", 1))


def ik_chain(f, a):
    """args: n=1 —— 骨架上 IK 约束数。"""
    arms = f.get("armatures")
    if arms is None:
        return None
    return _clamp(sum(x.get("n_ik", 0) for x in arms) / a.get("n", 1))


def bone_depth_ge(f, a):
    """骨骼层级深度(最长父链)。args: n —— 平铺的"每骨一根"骨架拿不到分。"""
    arms = f.get("armatures")
    if arms is None:
        return None
    return _clamp(max([x.get("max_depth", 0) for x in arms] or [0]) / a["n"])


def rig_bound(f, a):
    """有多少 mesh 真的被骨架带着走。认两种方式: ARMATURE 修改器(且顶点权重覆盖>=50%)、骨骼父级
    (parent_type=BONE)。物体父级只是随骨架物体整体平移、不随骨骼动, 不算蒙皮(与 score_engine.fix_rig
    同口径; 否则往骨架下挂个静态 mesh 就能拿分)。args: n=1 —— 至少 n 个被绑定的 mesh。
    注: audit_blend.rig_stats 只数修改器蒙皮, 骨骼父级的刚性手办会被它判成 0 个蒙皮 mesh。"""
    arms = f.get("armatures")
    if arms is None:
        return None
    bound = set()
    for x in arms:
        for name in x.get("bound_by_modifier", []):
            w = (x.get("weights") or {}).get(name, {})
            if (w.get("vert_coverage") or 0) >= 0.5:
                bound.add(name)
        bound.update(x.get("bound_by_bone_parent", []))
    return _clamp(len(bound) / a.get("n", 1))


def fcurve_span_ge(f, a):
    """某类通道的最大取值跨度。args: kind(location/rotation/scale/pose_bone/material/shape_key),
    min_deg(rotation 用, 度), min_frames=0(动画帧跨度)。"""
    an = f.get("actions")
    if an is None:
        return None
    best = 0.0
    for act in an.get("actions", []):
        ck = act.get("channel_kinds", {})
        if a["kind"] not in ck:
            continue
        if a["kind"] == "rotation" and a.get("min_deg"):
            best = max(best, ck.get("rotation_span_deg", 0) / a["min_deg"])
        else:
            fr = act.get("frame_range") or [0, 0]
            need = a.get("min_frames", 0)
            best = max(best, 1.0 if (fr[1] - fr[0]) >= need else (fr[1] - fr[0]) / need)
    return _clamp(best)


def turntable_deg_ge(f, a):
    """转台: 相机/空物体上有旋转通道, 跨度 >= deg。args: deg=360"""
    an = f.get("actions")
    if an is None:
        return None
    need = a.get("deg", 360)
    users = {u["action"] for u in an.get("users", []) if u.get("action")
             and u["type"] in ("CAMERA", "EMPTY")}
    best = max([x.get("channel_kinds", {}).get("rotation_span_deg", 0)
                for x in an.get("actions", []) if x["name"] in users] or [0])
    return _clamp(best / need)


def sim_present(f, a):
    """args: kinds=[CLOTH,SOFT_BODY,FLUID,PARTICLE_SYSTEM,FIELD,RIGID], n=1
    RIGID = 刚体世界里带约束或有 >=1 个刚体物体。"""
    ph = f.get("physics")
    if ph is None:
        return None
    kinds = set(a.get("kinds", ["CLOTH", "SOFT_BODY", "FLUID", "PARTICLE_SYSTEM", "FIELD", "RIGID"]))
    n = sum(1 for s in ph.get("systems", []) if s["kind"] in kinds)
    if "RIGID" in kinds and ph.get("rigid_world", {}).get("present"):
        n += 1
    return _clamp(n / a.get("n", 1))


def tex_nodes_ge(f, a):
    """带程序化/图像纹理节点的材质数。args: n"""
    ms = f.get("materials")
    if ms is None:
        return None
    tex = {"TEX_NOISE", "TEX_VORONOI", "TEX_WAVE", "TEX_MUSGRAVE", "TEX_IMAGE", "TEX_BRICK",
           "TEX_CHECKER", "TEX_MAGIC", "TEX_GRADIENT", "BUMP", "NORMAL_MAP", "VALTORGB"}
    n = sum(1 for m in ms if tex & set(m.get("node_kinds", {})))
    return _clamp(n / a["n"])


def parent_depth_ge(f, a):
    """物体父子层级深度。args: n —— 全部平铺在根下的拿不到分。"""
    o = f.get("objects")
    if o is None:
        return None
    return _clamp(o.get("max_parent_depth", 0) / a["n"])


# ===================== V3.1 新增 (依赖 inspect_blend 的 rig_deform / editability / render_cfg / anim_ext 分区) =====================
def rig_deforms(f, a):
    """姿态形变实测: 转动骨骼后被绑定的 mesh 在世界空间真的动了(>0.5% 包围盒对角线)的骨骼占比。
    比"有没有骨架/权重"更接近"绑定是否有效"。args: min_moved=2 —— 至少 n 根骨头带得动 mesh 记满。"""
    rows = f.get("rig_deform")
    if rows is None:
        return None
    if not rows or not any(r.get("tested") for r in rows):
        return 0.0
    moved = sum(r.get("moved", 0) for r in rows)
    return _clamp(moved / a.get("min_moved", 2))


_DEFAULT_BONE = re.compile(r"^Bone(\.\d+)?$")


def rig_names_ok(f, a):
    """骨骼命名: 要求的骨骼名(args.names, 不分大小写、忽略 . _ 差异)覆盖率; 没给 names 时看"非默认名"占比,
    并奖励 .L/.R 成对。args: names=[] 。"""
    arms = f.get("armatures")
    if arms is None:
        return None
    allb = [n for x in arms for n in x.get("bone_names", [])]
    if not allb:
        return 0.0
    norm = lambda t: re.sub(r"[._\-\s]", "", t).lower()
    have = {norm(n) for n in allb}
    if a.get("names"):
        return _clamp(sum(1 for n in a["names"] if norm(n) in have) / len(a["names"]))
    nd = sum(1 for n in allb if not _DEFAULT_BONE.match(n)) / len(allb)
    lr = {n[:-2] for n in allb if n.endswith(".L")} & {n[:-2] for n in allb if n.endswith(".R")}
    return _clamp(0.8 * nd + 0.2 * min(1.0, len(lr) / 2))


def rig_weight_cov(f, a):
    """修改器蒙皮的 mesh 平均顶点权重覆盖率(没有任何顶点权重 = 摆设)。无修改器绑定返回 None。"""
    arms = f.get("armatures")
    if arms is None:
        return None
    cov = [w.get("vert_coverage") or 0 for x in arms for w in (x.get("weights") or {}).values()]
    return _clamp(sum(cov) / len(cov)) if cov else None


def render_cfg_match(f, a):
    """渲染配置核对。args 可选: engine(CYCLES|EEVEE 前缀匹配), min_samples, denoise(bool), res=[w,h], fps,
    frames=[start,end], file_format, aspect_tol。逐项通过占比; 没有一项约束返回 None。"""
    c = f.get("render_cfg")
    if c is None:
        return None
    ok, n = 0, 0
    def chk(cond):
        nonlocal ok, n
        n += 1; ok += int(bool(cond))
    if "engine" in a:
        chk(str(c.get("engine", "")).upper().startswith(a["engine"].upper()))
    if "min_samples" in a:
        s = c.get("cycles_samples") if "CYCLES" in str(c.get("engine", "")).upper() else c.get("eevee_samples")
        chk((s or 0) >= a["min_samples"])
    if "denoise" in a:
        chk(bool(c.get("cycles_denoise")) == bool(a["denoise"]))
    if "res" in a:
        chk(list(c.get("res", [])) == list(a["res"]) and c.get("res_percent", 100) == 100)
    if "fps" in a:
        chk(c.get("fps") == a["fps"])
    if "frames" in a:
        chk([c.get("frame_start"), c.get("frame_end")] == list(a["frames"]))
    if "file_format" in a:
        chk(str(c.get("file_format", "")).upper() == a["file_format"].upper())
    return (ok / n) if n else None


def anim_loop_closed(f, a):
    """循环动画首末关键帧取值一致的通道占比(<=2% 跨度算闭合)。args: min_frac=0.8 记满。"""
    x = f.get("anim_ext")
    if x is None:
        return None
    fr = x.get("loop_closed_frac")
    return 0.0 if fr is None else _clamp(fr / a.get("min_frac", 0.8))


def anim_linear_ge(f, a):
    """匀速运动: 关键帧线性插值占比(转台/传送带等恒速题)。args: min_frac=0.8"""
    x = f.get("anim_ext")
    if x is None:
        return None
    fr = x.get("linear_frac")
    return 0.0 if fr is None else _clamp(fr / a.get("min_frac", 0.8))


def nla_strips_ge(f, a):
    """NLA 片段数。args: n=2; blend 可选(REPLACE/COMBINE/ADD/MULTIPLY): 至少有一个片段用该混合类型。"""
    x = f.get("anim_ext")
    if x is None:
        return None
    v = _clamp(x.get("nla_strips", 0) / a.get("n", 2))
    if a.get("blend") and not x.get("nla_blend_types", {}).get(a["blend"]):
        v *= 0.5
    return v


def shape_keys_ge(f, a):
    """形状键数量, 可要求被驱动/被动画。args: n=12, driven=false"""
    x = f.get("anim_ext")
    if x is None:
        return None
    rows = x.get("shape_keys", [])
    if not rows:
        return 0.0
    best = max(rows, key=lambda r: r["n_keys"])
    v = _clamp(best["n_keys"] / a.get("n", 12))
    if a.get("driven"):
        v *= _clamp(best["n_driven"] / max(1, a.get("n", 12)))
    return v


def drivers_valid_ge(f, a):
    """有效驱动器数(is_valid, 即变量目标可解析)。args: n=1, clamped=false(要求表达式带 min/max/clamp)。"""
    x = f.get("anim_ext")
    if x is None:
        return None
    key = "n_drivers_clamped" if a.get("clamped") else "n_drivers_valid"
    return _clamp(x.get(key, 0) / a.get("n", 1))


FACTS_CHECKERS = {fn.__name__: fn for fn in (
    obj_geom_match, modifier_ge, constraint_ge, ik_chain, bone_depth_ge, rig_bound,
    fcurve_span_ge, turntable_deg_ge, sim_present, tex_nodes_ge, parent_depth_ge,
    rig_deforms, rig_names_ok, rig_weight_cov, render_cfg_match, anim_loop_closed, anim_linear_ge,
    nla_strips_ge, shape_keys_ge, drivers_valid_ge)}
