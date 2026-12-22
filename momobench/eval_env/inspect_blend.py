#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""深度事实清单(无头 Blender): 把 .blend 里"检查器和裁判会问到的结构事实"一次性确定性导出。

与 audit_blend.py 的分工:
  audit_blend.py  —— 门禁/几何卫生/材质与姿势的"计分用"统计(已接入 score_engine, 不动)。
  inspect_blend.py —— 更细的结构事实, 供三类下游使用:
     1) facts_checks.py 里的新检查器(修改器参数、约束、骨骼绑定方式、动画跨度、材质节点…);
     2) "名字对不对"之外的**几何佐证**(叫 wheel 的物体是不是 8 顶点的方盒);
     3) 开放式检查项交给 LLM 时的输入(读事实清单, 而不是让 Agent 自由执行脚本 → 可复现、可审计)。
全程只读, 不改 .blend。每个分区独立 try, 一个分区失败不影响其它(记入 errors)。

用法: run_blender --background <blend> --python inspect_blend.py -- <case_dir>
产物: <case_dir>/facts.json
"""
import bpy, sys, os, json, math

CAP_OBJ = 600
SHAPE_MODS = {"SUBSURF", "MULTIRES", "BEVEL", "NODES", "DISPLACE", "REMESH", "BOOLEAN", "SCREW", "SKIN",
              "SIMPLE_DEFORM", "LATTICE", "CAST", "SMOOTH", "LAPLACIANSMOOTH", "CORRECTIVE_SMOOTH", "WAVE",
              "SHRINKWRAP", "CURVE", "MESH_DEFORM", "SURFACE_DEFORM", "OCEAN", "WELD", "DECIMATE"}
SKIP_PROPS = {"rna_type", "name", "type", "show_viewport", "show_render", "show_expanded",
              "show_in_editmode", "show_on_cage", "is_override_data", "persistent_uid",
              "is_active", "use_pin_to_last", "show_group_selector", "is_override_data"}


def jsafe(x):
    if isinstance(x, dict):
        return {str(k): jsafe(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, set)):
        return [jsafe(v) for v in x]
    if isinstance(x, float):
        return round(x, 5) if math.isfinite(x) else None
    if isinstance(x, (int, str, bool)) or x is None:
        return x
    try:
        return [jsafe(v) for v in x]
    except TypeError:
        return str(x)


def rnd(v, n=4):
    try:
        return round(float(v), n)
    except Exception:
        return None


def rna_scalars(item, limit=12):
    """取一个 RNA 对象上的标量属性(整数/浮点/布尔/枚举), 用于修改器与约束的关键参数。"""
    out = {}
    for p in item.bl_rna.properties:
        if p.identifier in SKIP_PROPS or len(out) >= limit:
            continue
        if p.type in ("INT", "FLOAT", "BOOLEAN", "ENUM") and not getattr(p, "is_array", False):
            try:
                v = getattr(item, p.identifier)
                out[p.identifier] = rnd(v) if p.type == "FLOAT" else v
            except Exception:
                pass
    tgt = getattr(item, "object", None) or getattr(item, "target", None)
    if tgt is not None and hasattr(tgt, "name"):
        out["target"] = tgt.name
    return out


def primitive_kind(o):
    """V3.1.7 原始体识别: 顶点/面数与 Blender 默认原始体(方盒/圆柱/锥/UV球/ico球/环面)的拓扑公式吻合,
    且没有会改形的修改器(细分/倒角/几何节点/置换…)。只作 craft 维的线索, 编辑模式挪过顶点的也算(拓扑没变)。"""
    me = o.data
    if any(m.type in SHAPE_MODS for m in o.modifiers):
        return None
    v, f = len(me.vertices), len(me.polygons)
    if v == 8 and f == 6:
        return "cube"
    for n in range(3, 129):
        if (v, f) in ((2 * n, n + 2), (2 * n + 2, 3 * n), (2 * n, n)):
            return "cylinder"
        if (v, f) in ((n + 1, n + 1), (n + 2, 2 * n)):
            return "cone"
    for s in range(6, 129):
        if v > 2 and (v - 2) % s == 0 and 4 <= (v - 2) // s + 1 <= 64 and f == s * ((v - 2) // s + 1):
            return "uv_sphere"
    for k in range(1, 6):
        if v == 10 * 4 ** k + 2 and f == 20 * 4 ** k:
            return "ico_sphere"
    if v == f and v >= 9 and len(me.edges) == 2 * v:
        return "torus"
    return None


def objects_section():
    obs = [o for o in bpy.data.objects if o.type in ("MESH", "CURVE", "SURFACE", "FONT", "META",
                                                      "ARMATURE", "EMPTY", "LIGHT", "CAMERA")]
    rows = []
    for o in obs:
        d = o.dimensions
        vol = max(d.x, 1e-6) * max(d.y, 1e-6) * max(d.z, 1e-6)
        r = {"name": o.name, "type": o.type, "parent": o.parent.name if o.parent else None,
             "parent_type": o.parent_type if o.parent else None,
             "parent_bone": o.parent_bone or None,
             "collections": [c.name for c in o.users_collection][:3],
             "dims": [rnd(d.x), rnd(d.y), rnd(d.z)], "loc": [rnd(v) for v in o.location],
             "hide_render": bool(o.hide_render), "_vol": vol}
        if o.type == "MESH" and o.data:
            me = o.data
            r.update(verts=len(me.vertices), faces=len(me.polygons),
                     smooth=sum(1 for p in me.polygons if p.use_smooth) / max(len(me.polygons), 1),
                     bare_box=(len(me.vertices) <= 8 and len(me.polygons) <= 6),
                     vgroups=len(o.vertex_groups), uv_layers=len(me.uv_layers))
            pk = primitive_kind(o)
            if pk:
                r["primitive"] = pk
        if o.type == "FONT":
            r["text"] = str(getattr(o.data, "body", ""))[:80]
        r["materials"] = [s.material.name for s in o.material_slots if s.material][:6]
        if o.modifiers:
            r["modifiers"] = [dict(type=m.type, name=m.name, **rna_scalars(m)) for m in o.modifiers][:8]
        cons = [dict(type=c.type, **rna_scalars(c, 6)) for c in getattr(o, "constraints", [])]
        if cons:
            r["constraints"] = cons[:6]
        if o.animation_data:
            r["animated"] = bool(o.animation_data.action)
            r["drivers"] = len(o.animation_data.drivers)
        if o.rigid_body:
            r["rigid_body"] = o.rigid_body.type
        rows.append(r)
    rows.sort(key=lambda r: -r["_vol"])
    meshes = [r for r in rows if r["type"] == "MESH"]
    vis = [r for r in meshes if not r["hide_render"]]
    pv = sum(r["_vol"] for r in vis if r.get("primitive"))
    tv = sum(r["_vol"] for r in vis) or 1e-12
    pk = {}
    for r in vis:
        if r.get("primitive"):
            pk[r["primitive"]] = pk.get(r["primitive"], 0) + 1
    prim = {"n_primitive": sum(pk.values()), "n_visible_mesh": len(vis), "kinds": pk,
            "count_share": round(sum(pk.values()) / max(len(vis), 1), 3), "vol_share": round(pv / tv, 3)}
    for r in rows:
        r.pop("_vol")
    depth = 0
    for o in obs:
        k, p = 0, o.parent
        while p is not None and k < 50:
            k, p = k + 1, p.parent
        depth = max(depth, k)
    by_type = {}
    for o in obs:
        by_type[o.type] = by_type.get(o.type, 0) + 1
    return {"n_total": len(obs), "by_type": by_type, "max_parent_depth": depth,
            "n_bare_box": sum(1 for r in meshes if r.get("bare_box")), "primitives": prim,
            "n_mesh": len(meshes), "list": rows[:CAP_OBJ]}


def materials_section():
    out = []
    for m in bpy.data.materials:
        if m.users == 0:
            continue
        row = {"name": m.name, "users": m.users, "use_nodes": bool(m.use_nodes)}
        if m.use_nodes and m.node_tree:
            kinds = {}
            for n in m.node_tree.nodes:
                kinds[n.type] = kinds.get(n.type, 0) + 1
            row["node_kinds"] = kinds
            row["n_nodes"] = len(m.node_tree.nodes)
            pb = next((n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
            if pb:
                def val(*names):
                    for nm in names:
                        s = pb.inputs.get(nm)
                        if s is not None:
                            if s.is_linked:
                                return "linked"
                            dv = s.default_value
                            return [rnd(c, 3) for c in dv] if hasattr(dv, "__len__") else rnd(dv, 3)
                    return None
                row["principled"] = {"base_color": val("Base Color"), "metallic": val("Metallic"),
                                     "roughness": val("Roughness"),
                                     "transmission": val("Transmission Weight", "Transmission"),
                                     "emission_strength": val("Emission Strength"),
                                     "alpha": val("Alpha")}
            row["images"] = [n.image.name for n in m.node_tree.nodes
                             if n.type == "TEX_IMAGE" and n.image][:6]
        else:
            row["diffuse"] = [rnd(c, 3) for c in m.diffuse_color]
        out.append(row)
    return out


def fcurves_of(action):
    """Blender 5.0 slotted action (layers->strips->channelbags) 与旧版扁平 fcurves 兼容。"""
    legacy = getattr(action, "fcurves", None)
    if legacy is not None:
        try:
            return list(legacy)
        except Exception:
            pass
    fcs = []
    try:
        for layer in action.layers:
            for strip in layer.strips:
                for cb in getattr(strip, "channelbags", []):
                    fcs.extend(cb.fcurves)
    except Exception:
        pass
    return fcs


def armatures_section():
    out = []
    for a in [o for o in bpy.data.objects if o.type == "ARMATURE"]:
        bones = a.data.bones
        depth = 0
        for b in bones:
            k, p = 0, b.parent
            while p is not None and k < 100:
                k, p = k + 1, p.parent
            depth = max(depth, k)
        bone_names = set(b.name for b in bones)
        pose_cons = []
        for pb in a.pose.bones:
            for c in pb.constraints:
                row = dict(bone=pb.name, type=c.type)
                row.update(rna_scalars(c, 4))
                if c.type == "IK":
                    row["chain_count"] = getattr(c, "chain_count", None)
                pose_cons.append(row)
        # 被这副骨架驱动的 mesh, 三种绑定方式分别计数
        by_mod, by_bone_parent, by_arm_parent, weights = [], [], [], {}
        for o in bpy.data.objects:
            if o.type != "MESH":
                continue
            if any(m.type == "ARMATURE" and m.object == a for m in o.modifiers):
                by_mod.append(o.name)
                vg = [g for g in o.vertex_groups if g.name in bone_names]
                covered = 0
                if vg and len(o.data.vertices):
                    idx = set(g.index for g in vg)
                    covered = sum(1 for v in o.data.vertices
                                  if any(g.group in idx and g.weight > 1e-4 for g in v.groups))
                    covered /= len(o.data.vertices)
                weights[o.name] = dict(matched_groups=len(vg), vert_coverage=rnd(covered, 3))
            if o.parent == a and o.parent_type == "BONE" and o.parent_bone:
                by_bone_parent.append(o.name)
            elif o.parent == a and o.parent_type == "OBJECT":
                by_arm_parent.append(o.name)
        out.append(dict(name=a.name, n_bones=len(bones), max_depth=depth,
                        roots=sum(1 for b in bones if b.parent is None),
                        n_deform=sum(1 for b in bones if b.use_deform),
                        pose_constraints=pose_cons[:20],
                        n_ik=sum(1 for c in pose_cons if c["type"] == "IK"),
                        bound_by_modifier=by_mod[:30], bound_by_bone_parent=by_bone_parent[:30],
                        bound_by_object_parent=by_arm_parent[:30], weights=weights,
                        bone_names=sorted(bone_names)[:80]))
    return out


def actions_section():
    sc = bpy.context.scene
    rows = []
    for a in bpy.data.actions:
        fcs = fcurves_of(a)
        kinds, span, ninter, frames = {}, 0.0, {}, []
        for fc in fcs:
            dp = fc.data_path or ""
            kind = ("pose_bone" if "pose.bones" in dp else
                    "rotation" if "rotation" in dp else
                    "location" if "location" in dp else
                    "scale" if "scale" in dp else
                    "material" if "nodes[" in dp or "materials" in dp else
                    "shape_key" if "key_blocks" in dp else
                    "visibility" if "hide" in dp else "other")
            kinds[kind] = kinds.get(kind, 0) + 1
            vals = [float(k.co[1]) for k in fc.keyframe_points]
            frames += [float(k.co[0]) for k in fc.keyframe_points]
            if vals:
                span = max(span, max(vals) - min(vals))
                if kind == "rotation":
                    span = max(span, 0)
            for k in fc.keyframe_points:
                ninter[k.interpolation] = ninter.get(k.interpolation, 0) + 1
            if kind == "rotation" and vals:
                kinds["rotation_span_deg"] = max(kinds.get("rotation_span_deg", 0),
                                                 round(math.degrees(max(vals) - min(vals)), 1))
        rows.append(dict(name=a.name, users=a.users, n_fcurves=len(fcs), channel_kinds=kinds,
                         frame_range=[min(frames), max(frames)] if frames else None,
                         max_value_span=rnd(span), interpolation=ninter,
                         cyclic=any(any(m.type == "CYCLES" for m in fc.modifiers) for fc in fcs)))
    users = []
    for o in bpy.data.objects:
        ad = o.animation_data
        if ad:
            users.append(dict(obj=o.name, type=o.type, action=ad.action.name if ad.action else None,
                              nla_tracks=len(ad.nla_tracks), drivers=len(ad.drivers)))
    return dict(frame_start=sc.frame_start, frame_end=sc.frame_end, fps=sc.render.fps,
                n_actions=len(rows), actions=rows[:60], users=users[:60],
                markers=len(sc.timeline_markers))


def geonodes_section():
    out = []
    for g in bpy.data.node_groups:
        if g.bl_idname != "GeometryNodeTree":
            continue
        kinds = {}
        for n in g.nodes:
            kinds[n.type] = kinds.get(n.type, 0) + 1
        users = [o.name for o in bpy.data.objects
                 if any(m.type == "NODES" and m.node_group == g for m in o.modifiers)]
        inputs = []
        try:
            for it in g.interface.items_tree:
                if getattr(it, "in_out", "") == "INPUT" and it.item_type == "SOCKET":
                    dv = getattr(it, "default_value", None)
                    inputs.append(dict(name=it.name, default=rnd(dv) if isinstance(dv, float) else
                                       (dv if isinstance(dv, (int, bool, str)) else None)))
        except Exception:
            pass
        out.append(dict(name=g.name, n_nodes=len(g.nodes), n_links=len(g.links),
                        node_kinds=kinds, used_by=users[:10], inputs=inputs[:20]))
    return out


def physics_section():
    sc = bpy.context.scene
    rows = []
    for o in bpy.data.objects:
        for m in o.modifiers:
            if m.type in ("CLOTH", "SOFT_BODY", "FLUID", "COLLISION", "PARTICLE_SYSTEM",
                          "DYNAMIC_PAINT", "OCEAN"):
                row = dict(obj=o.name, kind=m.type)
                if m.type == "FLUID":
                    row["fluid_type"] = getattr(m, "fluid_type", None)
                if m.type == "PARTICLE_SYSTEM":
                    ps = m.particle_system.settings
                    row.update(count=ps.count, ptype=ps.type, frame_end=ps.frame_end)
                rows.append(row)
        if o.field and o.field.type != "NONE":
            rows.append(dict(obj=o.name, kind="FIELD", field=o.field.type,
                             strength=rnd(o.field.strength)))
    rbw = sc.rigidbody_world
    rb = dict(present=rbw is not None)
    if rbw:
        rb.update(substeps=rbw.substeps_per_frame, solver_iters=rbw.solver_iterations,
                  constraints=len(rbw.constraints.objects) if rbw.constraints else 0,
                  cache=[rbw.point_cache.frame_start, rbw.point_cache.frame_end],
                  gravity=[rnd(v) for v in sc.gravity])
    return dict(systems=rows[:40], rigid_world=rb)


def scene_section():
    sc = bpy.context.scene
    r = sc.render
    lights = [dict(name=o.name, type=o.data.type, energy=rnd(o.data.energy),
                   color=[rnd(c, 2) for c in o.data.color], hide_render=bool(o.hide_render))
              for o in bpy.data.objects if o.type == "LIGHT"]
    cams = [dict(name=o.name, lens=rnd(o.data.lens), type=o.data.type,
                 animated=bool(o.animation_data and o.animation_data.action),
                 constraints=[c.type for c in o.constraints],
                 dof=bool(o.data.dof.use_dof)) for o in bpy.data.objects if o.type == "CAMERA"]
    w = sc.world
    world = None
    if w:
        world = dict(name=w.name, use_nodes=bool(w.use_nodes))
        if w.use_nodes and w.node_tree:
            world["node_kinds"] = sorted(set(n.type for n in w.node_tree.nodes))
            bg = next((n for n in w.node_tree.nodes if n.type == "BACKGROUND"), None)
            if bg:
                world["bg_strength"] = rnd(bg.inputs[1].default_value)
                world["bg_linked"] = bg.inputs[0].is_linked
    def tree(lc, d=0):
        c = lc.collection
        return dict(name=c.name, n_objects=len(c.objects), hidden=bool(lc.exclude),
                    children=[tree(ch, d + 1) for ch in lc.children] if d < 4 else [])
    return dict(engine=r.engine, res=[r.resolution_x, r.resolution_y], fps=r.fps,
                unit_scale=rnd(sc.unit_settings.scale_length), camera=sc.camera.name if sc.camera else None,
                lights=lights[:20], cameras=cams[:10], world=world,
                collections=tree(sc.view_layers[0].layer_collection) if sc.view_layers else None,
                n_node_groups=len(bpy.data.node_groups), n_images=len(bpy.data.images),
                n_texts=len(bpy.data.texts), shape_key_objects=sum(
                    1 for o in bpy.data.objects if getattr(o.data, "shape_keys", None)))

# ===================== V3.1 新增分区 (只读; 姿态形变实测 / 可编辑性 / 渲染配置 / 动画扩展) =====================
def _mesh_world_sample(o, dg, max_n=300):
    """求值后 mesh 的世界坐标采样(含修改器/骨架变形); 返回 [(x,y,z)], 以及世界包围盒对角线。"""
    eo = o.evaluated_get(dg)
    me = eo.to_mesh()
    try:
        n = len(me.vertices)
        if n == 0:
            return [], 0.0
        step = max(1, n // max_n)
        mw = eo.matrix_world
        pts = [tuple(mw @ me.vertices[i].co) for i in range(0, n, step)]
    finally:
        eo.to_mesh_clear()
    xs, ys, zs = zip(*pts)
    diag = math.sqrt((max(xs) - min(xs)) ** 2 + (max(ys) - min(ys)) ** 2 + (max(zs) - min(zs)) ** 2)
    return pts, diag


def rig_deform_section():
    """对每副骨架挑最多 4 根可形变骨(优先有父级的), 局部绕 X 转 35 度, 看被绑定的 mesh 在世界空间
    真的动没动。量化的是"绑定是否有效": 修改器+权重全空、骨骼父级指向错误骨、物体父级整体平移
    都会表现为 moved=False。测完恢复姿态, 不改 .blend。"""
    dg_get = bpy.context.evaluated_depsgraph_get
    out = []
    for a in [o for o in bpy.data.objects if o.type == "ARMATURE"]:
        bound = [o for o in bpy.data.objects if o.type == "MESH" and (
            any(m.type == "ARMATURE" and m.object == a for m in o.modifiers) or
            (o.parent == a and o.parent_type == "BONE"))][:8]
        cand = [pb for pb in a.pose.bones if pb.bone.use_deform]
        cand.sort(key=lambda pb: (pb.parent is None, -len(pb.children_recursive)))
        picks = cand[:4]
        row = dict(name=a.name, n_bound_meshes=len(bound), tested=0, moved=0, bones=[])
        if not bound or not picks:
            out.append(row)
            continue
        for pb in picks:
            old_mode, old_rot = pb.rotation_mode, tuple(pb.rotation_euler)
            try:
                pb.rotation_mode = "XYZ"
                bpy.context.view_layer.update()
                dg = dg_get()
                before = [(o.name,) + _mesh_world_sample(o, dg) for o in bound]
                pb.rotation_euler = (old_rot[0] + math.radians(35), old_rot[1], old_rot[2])
                bpy.context.view_layer.update()
                dg = dg_get()
                best = 0.0
                for (nm, pts0, diag0), o in zip(before, bound):
                    pts1, _ = _mesh_world_sample(o, dg)
                    if not pts0 or len(pts0) != len(pts1) or diag0 <= 1e-9:
                        continue
                    d = max(math.dist(p, q) for p, q in zip(pts0, pts1))
                    best = max(best, d / diag0)
            finally:
                pb.rotation_mode = old_mode
                pb.rotation_euler = old_rot
                bpy.context.view_layer.update()
            row["tested"] += 1
            mv = best > 0.005
            row["moved"] += int(mv)
            row["bones"].append(dict(bone=pb.name, max_disp_ratio=rnd(best, 4), moved=mv))
        out.append(row)
    return out


def editability_section():
    """可编辑性的结构事实: 命名是否还是默认名、缩放是否已应用、原点是否合理、孤儿数据、
    网格数据共享(实例化)、集合组织、修改器栈。只数事实, 不下结论(结论在 score_engine)。"""
    import re
    default_obj = re.compile(r"^(Cube|Sphere|Cylinder|Plane|Cone|Torus|Circle|Icosphere|Suzanne|Monkey|Grid|"
                             r"Empty|Curve|BezierCurve|BezierCircle|NurbsCurve|NurbsPath|Text|Mesh|Object|"
                             r"Light|Point|Sun|Spot|Area|Camera|Armature)(\.\d+)?$", re.I)
    default_mat = re.compile(r"^(Material|Material\.\d+|Default OBJ|None)$", re.I)
    default_bone = re.compile(r"^Bone(\.\d+)?$")
    obs = [o for o in bpy.data.objects if o.type in ("MESH", "CURVE", "SURFACE", "FONT", "EMPTY", "ARMATURE", "META")]
    meshes = [o for o in obs if o.type == "MESH"]
    unapplied, negative, origin_off = [], [], []
    for o in meshes:
        sc = o.scale
        if any(abs(abs(v) - 1.0) > 1e-3 for v in sc):
            unapplied.append(o.name)
        if any(v < 0 for v in sc):
            negative.append(o.name)
        bb = [mathutils_vec(c) for c in o.bound_box]
        if bb:
            cx = sum(v[0] for v in bb) / 8; cy = sum(v[1] for v in bb) / 8; cz = sum(v[2] for v in bb) / 8
            diag = max(math.sqrt(sum((a - b) ** 2 for a, b in zip(bb[0], bb[6]))), 1e-6)
            if math.sqrt(cx * cx + cy * cy + cz * cz) / diag > 0.75:
                origin_off.append(o.name)
    orphans = {}
    for attr in ("meshes", "materials", "images", "node_groups", "actions", "textures", "curves"):
        coll = getattr(bpy.data, attr, None)
        if coll is not None:
            n = sum(1 for d in coll if d.users == 0)
            if n:
                orphans[attr] = n
    shared = sum(1 for m in bpy.data.meshes if m.users > 1)
    sc0 = bpy.context.scene
    root_objs = len([o for o in sc0.collection.objects]) if sc0 else 0
    child_cols = [c for c in bpy.data.collections if c.users > 0]
    bones = [b for a in bpy.data.objects if a.type == "ARMATURE" for b in a.data.bones]
    mods = {}
    for o in obs:
        for m in getattr(o, "modifiers", []):
            mods[m.type] = mods.get(m.type, 0) + 1
    mats = [m for m in bpy.data.materials if m.users > 0]
    return dict(
        n_objects=len(obs), n_mesh=len(meshes),
        default_named_objects=sum(1 for o in obs if default_obj.match(o.name)),
        default_named_materials=sum(1 for m in mats if default_mat.match(m.name)), n_materials=len(mats),
        default_named_bones=sum(1 for b in bones if default_bone.match(b.name)), n_bones=len(bones),
        unapplied_scale=len(unapplied), negative_scale=len(negative), origin_off=len(origin_off),
        unapplied_scale_examples=unapplied[:5],
        orphans=orphans, shared_mesh_datablocks=shared,
        n_collections=len(child_cols), empty_collections=sum(1 for c in child_cols if not c.objects and not c.children),
        objects_in_scene_root=root_objs, modifier_types=mods,
        n_obj_with_modifiers=sum(1 for o in obs if getattr(o, "modifiers", None)))


def mathutils_vec(v):
    return (float(v[0]), float(v[1]), float(v[2]))


def render_cfg_section():
    sc = bpy.context.scene
    r = sc.render
    cy = getattr(sc, "cycles", None)
    ev = getattr(sc, "eevee", None)
    vs = sc.view_settings
    d = dict(engine=r.engine, res=[r.resolution_x, r.resolution_y], res_percent=r.resolution_percentage,
             fps=r.fps, frame_start=sc.frame_start, frame_end=sc.frame_end, frame_step=sc.frame_step,
             file_format=r.image_settings.file_format, filepath=str(r.filepath)[:120],
             film_transparent=bool(r.film_transparent), motion_blur=bool(getattr(r, "use_motion_blur", False)),
             view_transform=vs.view_transform, look=vs.look, exposure=rnd(vs.exposure), gamma=rnd(vs.gamma),
             aspect=rnd(r.resolution_x / max(r.resolution_y, 1), 3))
    if cy is not None:
        d.update(cycles_samples=getattr(cy, "samples", None), cycles_denoise=bool(getattr(cy, "use_denoising", False)),
                 cycles_device=getattr(cy, "device", None))
    if ev is not None:
        d.update(eevee_samples=getattr(ev, "taa_render_samples", None))
    ff = getattr(r, "ffmpeg", None)
    if ff is not None and r.image_settings.file_format == "FFMPEG":
        d.update(ffmpeg_format=ff.format, ffmpeg_codec=ff.codec)
    return d


def anim_ext_section():
    """动画扩展事实: 循环闭合(首末关键帧取值是否相同)、匀速(线性插值占比)、NLA 轨道/片段、
    形状键与驱动器的有效性。"""
    loop_total = loop_closed = 0
    lin = tot_k = 0
    for a in bpy.data.actions:
        for fc in fcurves_of(a):
            kp = list(fc.keyframe_points)
            if len(kp) < 2:
                continue
            vals = [float(k.co[1]) for k in kp]
            span = max(vals) - min(vals)
            if span <= 1e-9:
                continue
            loop_total += 1
            if abs(vals[-1] - vals[0]) <= 0.02 * span:
                loop_closed += 1
            for k in kp:
                tot_k += 1
                lin += int(k.interpolation == "LINEAR")
            if any(m.type == "CYCLES" for m in fc.modifiers):
                lin += 0
    nla_tracks = nla_strips = 0
    blends = {}
    for o in bpy.data.objects:
        ad = o.animation_data
        if not ad:
            continue
        for t in ad.nla_tracks:
            nla_tracks += 1
            for st in t.strips:
                nla_strips += 1
                blends[st.blend_type] = blends.get(st.blend_type, 0) + 1
    drivers = []
    for coll in (bpy.data.objects, bpy.data.shape_keys):
        for ow in coll:
            ad = getattr(ow, "animation_data", None)
            if not ad:
                continue
            for dr in ad.drivers:
                d = dr.driver
                expr = (d.expression or "")[:80]
                drivers.append(dict(owner=ow.name, path=dr.data_path[:60], type=d.type, n_vars=len(d.variables),
                                    valid=bool(d.is_valid), clamped=bool(any(w in expr for w in ("min(", "max(", "clamp")))))
    sk = []
    for o in bpy.data.objects:
        k = getattr(o.data, "shape_keys", None) if hasattr(o, "data") and o.data else None
        if k:
            nb = [b for b in k.key_blocks][1:]
            ad = k.animation_data
            sk.append(dict(obj=o.name, n_keys=len(nb),
                           n_driven=len({dr.data_path for dr in ad.drivers}) if ad else 0,
                           n_animated=len(fcurves_of(ad.action)) if ad and ad.action else 0,
                           n_nonzero=sum(1 for b in nb if abs(b.value) > 1e-4)))
    return dict(loop_fcurves=loop_total, loop_closed=loop_closed,
                loop_closed_frac=rnd(loop_closed / loop_total, 3) if loop_total else None,
                linear_frac=rnd(lin / tot_k, 3) if tot_k else None,
                nla_tracks=nla_tracks, nla_strips=nla_strips, nla_blend_types=blends,
                drivers=drivers[:60], n_drivers=len(drivers),
                n_drivers_valid=sum(1 for d in drivers if d["valid"]),
                n_drivers_clamped=sum(1 for d in drivers if d["clamped"]),
                shape_keys=sk[:20])


def _loose_parts(me):
    """网格按边连通拆成独立壳 -> {root: [polygon vertex lists]}。"""
    import numpy as np
    n = len(me.vertices)
    par = np.arange(n)
    def f(x):
        while par[x] != x:
            par[x] = par[par[x]]
            x = par[x]
        return x
    ev = np.empty(len(me.edges) * 2, np.int32)
    me.edges.foreach_get("vertices", ev)
    for a, b in ev.reshape(-1, 2):
        ra, rb = f(a), f(b)
        if ra != rb:
            par[ra] = rb
    out = {}
    for p in me.polygons:
        out.setdefault(f(p.vertices[0]), []).append(list(p.vertices))
    return out


def shells_section():
    """V3.1.7 独立壳统计(拓扑无关): 主体(去掉背景/地面等大件)的每个可见 mesh 按连通拆壳, 每壳算
    体积/凸包体积(凸度)。凸度 ≥0.95 的闭合壳 = 一个"鼓包件"(球/椭球/胶囊/圆角盒一类)。
    输出这类壳的个数与表面积占比。合并成一个网格的原始体也会被拆出来; 只作 craft 线索。"""
    import bmesh, numpy as np
    obs = [o for o in bpy.context.scene.objects if o.type == "MESH" and not o.hide_render and len(o.data.vertices) >= 4]
    if not obs:
        return {}
    bbs = {o.name: np.array([list(o.matrix_world @ mathutils_v(c)) for c in o.bound_box]) for o in obs}
    allp = np.concatenate(list(bbs.values()))
    D = float(np.linalg.norm(allp.max(0) - allp.min(0))) or 1.0
    sub = [o for o in obs if float(np.linalg.norm(bbs[o.name].max(0) - bbs[o.name].min(0))) < 0.5 * D]
    # 有骨架角色时只统计角色身上的 mesh(修改器绑定或挂在骨架下), 底座/道具不算
    def on_rig(o):
        p = o
        while p is not None:
            if p.type == "ARMATURE" or any(m.type == "ARMATURE" and m.object for m in getattr(p, "modifiers", [])):
                return True
            p = p.parent
        return False
    rig = [o for o in sub if on_rig(o)]
    if rig:
        sub = rig
    rows, tot_area, n_sh = [], 0.0, 0
    for o in sub:
        me = o.data
        if len(me.vertices) > 80000:
            continue
        M = o.matrix_world
        co = [M @ v.co for v in me.vertices]
        for ps in list(_loose_parts(me).values())[:200]:
            bm = bmesh.new()
            idx = {}
            for p in ps:
                for v in p:
                    if v not in idx:
                        idx[v] = bm.verts.new(co[v])
            for p in ps:
                try:
                    bm.faces.new([idx[v] for v in p])
                except ValueError:
                    pass
            closed = all(e.is_manifold for e in bm.edges)
            area = sum(fc.calc_area() for fc in bm.faces)
            vol = abs(bm.calc_volume(signed=True)) if closed else 0.0
            hb = bmesh.new()
            for v in bm.verts:
                hb.verts.new(v.co)
            try:
                bmesh.ops.convex_hull(hb, input=list(hb.verts))
                hv = abs(hb.calc_volume(signed=True))
            except Exception:
                hv = 0.0
            bm.free(); hb.free()
            n_sh += 1
            tot_area += area
            cv = vol / hv if (closed and hv > 1e-12) else None
            rows.append((o.name, len(idx), area, cv))
    if not rows or tot_area <= 0:
        return {"n_shells": n_sh}
    simple = [r for r in rows if r[3] is not None and 0.95 <= r[3] <= 1.05]
    sa = sum(r[2] for r in simple)
    return {"n_subject_meshes": len(sub), "rig_only": bool(rig), "n_shells": n_sh, "n_convex_shells": len(simple),
            "convex_area_share": round(sa / tot_area, 3),
            "largest_convex": [[r[0], r[1], round(r[2] / tot_area, 3)] for r in sorted(simple, key=lambda r: -r[2])[:8]],
            "largest_nonconvex": [[r[0], r[1], round(r[2] / tot_area, 3), None if r[3] is None else round(r[3], 2)]
                                  for r in sorted([r for r in rows if r not in simple], key=lambda r: -r[2])[:6]]}


def mathutils_v(c):
    from mathutils import Vector
    return Vector(c)


SECTIONS = (("objects", objects_section), ("materials", materials_section),
            ("armatures", armatures_section), ("actions", actions_section),
            ("geonodes", geonodes_section), ("physics", physics_section),
            ("scene", scene_section), ("rig_deform", rig_deform_section),
            ("editability", editability_section), ("render_cfg", render_cfg_section),
            ("anim_ext", anim_ext_section), ("shells", shells_section))


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    case = argv[0] if argv else "."
    facts, errors = {"blender": bpy.app.version_string}, {}
    for name, fn in SECTIONS:
        try:
            facts[name] = fn()
        except Exception as e:
            errors[name] = "%s: %s" % (type(e).__name__, str(e)[:200])
    facts["errors"] = errors
    with open(os.path.join(case, "facts.json"), "w", encoding="utf-8") as f:
        json.dump(jsafe(facts), f, ensure_ascii=False, indent=1)
    print("INSPECT_OK sections=%d errors=%s" % (len(SECTIONS) - len(errors), sorted(errors)))


main()
