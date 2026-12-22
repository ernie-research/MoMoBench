# -*- coding: utf-8 -*-
"""评测渲染引擎选择(V3.1.7): 默认 Cycles CPU; 场景本身是 EEVEE 且材质里有 EEVEE 专属节点时保留 EEVEE。

动机(q04430): Shader to RGB 卡通材质只在 EEVEE 有效, Cycles 下它输出最暗的色带(皮肤渲成棕色),
评测图与模型交付的 mp4 对不上, 可用性/视频一致性/材质维度都被误扣。其余场景仍统一 Cycles, 口径不变。
用法(在 Blender 脚本里): import engine_pick; eng = engine_pick.apply(scene, samples, time_limit)
"""
import os

# Node.type 是 "SHADERTORGB"(无下划线); 旧写法 "SHADER_TO_RGB" 永远匹配不到, q04430 因此仍走了 Cycles。
EEVEE_ONLY = {"SHADERTORGB"}
EEVEE_ONLY_IDNAME = {"ShaderNodeShaderToRGB"}


def _tree_has(nt, seen):
    if nt is None or nt.name in seen:
        return False
    seen.add(nt.name)
    for n in nt.nodes:
        if n.type in EEVEE_ONLY or n.bl_idname in EEVEE_ONLY_IDNAME:
            return True
        if n.type == "GROUP" and _tree_has(n.node_tree, seen):
            return True
    return False


def eevee_only_materials(sc):
    """场景里实际被几何物体引用、且含 EEVEE 专属节点的材质名。"""
    hits, done = set(), set()
    for ob in sc.objects:
        if ob.hide_render:
            continue
        for slot in getattr(ob, "material_slots", []):
            m = slot.material
            if not m or m.name in done:
                continue
            done.add(m.name)
            if m.use_nodes and m.node_tree and _tree_has(m.node_tree, set()):
                hits.add(m.name)
            # 反壳描边(Solidify 外壳 + 背面剔除材质): Cycles 忽略 use_backface_culling, 外壳会盖住整个物体
            elif getattr(m, "use_backface_culling", False) and any(
                    md.type == "SOLIDIFY" and md.show_render for md in getattr(ob, "modifiers", [])):
                hits.add(m.name)
    return sorted(hits)


def wants_eevee(sc):
    return str(sc.render.engine).startswith("BLENDER_EEVEE") and bool(eevee_only_materials(sc))


FALLBACK_MARK = "engine_fallback.json"


def forced_eevee():
    """11-12 Cycles 崩溃兜底: eval_pipeline.step_render 发现 Cycles 渲染进程崩溃(0 张、无 render_report)时,
    在 case 目录写 engine_fallback.json 并用 EEVEE 重渲; 之后同一 case 的渲染脚本(特写/遮挡/动画帧)都读这个标记,
    整题统一用 EEVEE。环境变量 B3_FORCE_EEVEE=1 效果相同。"""
    if os.environ.get("B3_FORCE_EEVEE") == "1":
        return True
    try:
        import bpy
        d = os.path.dirname(bpy.data.filepath or "")
        return bool(d) and os.path.exists(os.path.join(d, FALLBACK_MARK))
    except Exception:
        return False


def apply(sc, samples, time_limit=60, tune=True):
    """返回实际用的引擎名("EEVEE"/"CYCLES")。tune=False: Cycles 分支只设引擎与设备(render_views 原口径不设自适应/时限)。"""
    r = sc.render
    if forced_eevee():
        r.engine = "BLENDER_EEVEE"
        try:
            sc.eevee.taa_render_samples = max(16, int(samples))
        except Exception:
            pass
        os.environ["B3_ENGINE_USED"] = "EEVEE"
        print("ENGINE_PICK EEVEE (cycles-crash fallback)")
        return "EEVEE"
    if wants_eevee(sc):
        try:
            sc.eevee.taa_render_samples = max(16, int(samples))
        except Exception:
            pass
        os.environ["B3_ENGINE_USED"] = "EEVEE"
        print("ENGINE_PICK EEVEE (eevee-only materials: %s)" % eevee_only_materials(sc)[:6])
        return "EEVEE"
    r.engine = "CYCLES"
    sc.cycles.device = "CPU"
    if tune:
        sc.cycles.samples = samples
        sc.cycles.use_adaptive_sampling = True
        sc.cycles.time_limit = time_limit
    os.environ["B3_ENGINE_USED"] = "CYCLES"
    return "CYCLES"
