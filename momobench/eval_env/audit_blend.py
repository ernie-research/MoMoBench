import bpy, bmesh, sys, json, math, mathutils

def jsafe(x):
    try:
        json.dumps(x); return x
    except Exception:
        return str(x)

def _obj_aabb(ob):
    """物体在世界空间的轴对齐包围盒 (lo, hi)。bound_box 是局部坐标的 8 个角,
    必须过 matrix_world 才能反映 scale/rotation —— 直接用 dimensions 会漏掉父级变换。"""
    try:
        mw = ob.matrix_world
        pts = [mw @ mathutils.Vector(c) for c in ob.bound_box]
        lo = [min(p[i] for p in pts) for i in range(3)]
        hi = [max(p[i] for p in pts) for i in range(3)]
        if any(math.isnan(x) or math.isinf(x) for x in lo + hi):
            return None
        return lo, hi
    except Exception:
        return None


def mesh_stats():
    """L0 Valid Asset + L1 网格卫生/拓扑：遍历所有 mesh 物体。"""
    tot_v = tot_f = tot_e = 0
    nan = non_manifold = degenerate = loose_verts = 0
    boundary = true_nm = wire = 0
    islands_total = 0
    mesh_objs = 0
    invalid_meshes = 0
    obj_faces = []
    bulk = []
    s_lo = [None] * 3
    s_hi = [None] * 3
    per_obj = []
    for ob in bpy.data.objects:
        if ob.type != 'MESH':
            continue
        me = ob.data
        if me is None:
            continue
        mesh_objs += 1
        # V3.1.3: 边/角点索引越界的损坏网格会让 bm.from_mesh 段错误, 整个 Blender 进程
        # 崩溃, 没有 audit.json, 门禁误判 AUDIT_FAIL(作品其实能正常渲染)。
        # validate() 只改内存里的网格(审计进程不存盘), 修好后再转 bmesh, 并计数。
        try:
            if me.validate():
                invalid_meshes += 1
        except Exception:
            pass
        v = len(me.vertices); f = len(me.polygons)
        tot_v += v; tot_f += f
        obj_faces.append(f)
        bb = _obj_aabb(ob)
        if bb is not None:
            lo, hi = bb
            d = [hi[i] - lo[i] for i in range(3)]
            bulk.append((d[0] * d[1] * d[2], f, ob.name))
            for i in range(3):
                s_lo[i] = lo[i] if s_lo[i] is None else min(s_lo[i], lo[i])
                s_hi[i] = hi[i] if s_hi[i] is None else max(s_hi[i], hi[i])
        # NaN 顶点
        onan = 0
        for vt in me.vertices:
            if any(math.isnan(c) or math.isinf(c) for c in vt.co):
                onan += 1
        nan += onan
        bm = bmesh.new()
        try:
            bm.from_mesh(me)
            ne = len(bm.edges)
            # 区分三类"非流形": 开放边界(1面) / 真非流形(>2面共边) / 线框边(0面)
            obnd = onmt = owire = 0
            for e in bm.edges:
                lf = len(e.link_faces)
                if lf == 1:
                    obnd += 1
                elif lf > 2:
                    onmt += 1
                elif lf == 0:
                    owire += 1
            nm = sum(1 for e in bm.edges if not e.is_manifold)
            deg = sum(1 for fc in bm.faces if fc.calc_area() < 1e-9)
            lv = sum(1 for vt in bm.verts if len(vt.link_edges) == 0)
            # 连通分量（island）
            seen = set(); isl = 0
            verts = bm.verts[:]
            for sv in verts:
                if sv.index in seen:
                    continue
                isl += 1
                stack = [sv]
                while stack:
                    cur = stack.pop()
                    if cur.index in seen:
                        continue
                    seen.add(cur.index)
                    for e in cur.link_edges:
                        ov = e.other_vert(cur)
                        if ov and ov.index not in seen:
                            stack.append(ov)
        except Exception:
            nm = deg = lv = isl = -1
            ne = obnd = onmt = owire = 0
        finally:
            bm.free()
        tot_e += max(ne, 0)
        non_manifold += max(nm, 0); degenerate += max(deg, 0); loose_verts += max(lv, 0)
        boundary += obnd; true_nm += onmt; wire += owire
        islands_total += max(isl, 0)
        per_obj.append(dict(name=ob.name, v=v, f=f, e=ne, nan=onan, non_manifold=nm,
                            boundary=obnd, true_nm=onmt, wire=owire,
                            degenerate=deg, loose=lv, islands=isl))
    # 2026-10-14 新增: 体量分布。抓"一个巨型低模方块把主体吞掉/当占位物充数"——
    # 这种产物面数、材质、命名都可能齐全, 卫生项也查不出破损, 但渲染出来是一坨。
    # 用世界空间 AABB 体积而非面数: 占位块恰恰是"体量最大、面数最少"。
    scene_vol = None
    if all(x is not None for x in s_lo):
        scene_vol = ((s_hi[0] - s_lo[0]) * (s_hi[1] - s_lo[1])
                     * (s_hi[2] - s_lo[2]))
    bulk.sort(key=lambda t: -t[0])
    bulk_top = [dict(name=n, vol_share=(round(v / scene_vol, 4)
                                        if scene_vol else None),
                     faces=f) for v, f, n in bulk[:5]]
    return dict(mesh_objs=mesh_objs, invalid_meshes=invalid_meshes,
                tot_verts=tot_v, tot_faces=tot_f,
                tot_edges=tot_e,
                nan_verts=nan, non_manifold_edges=non_manifold,
                boundary_edges=boundary, true_non_manifold_edges=true_nm,
                wire_edges=wire,
                degenerate_faces=degenerate, loose_verts=loose_verts,
                islands_total=islands_total,
                # 2026-10-14 新增: 逐物体面数的聚合量。per_obj 只留面数前 40 的物体,
                # 想判断"是不是拿一堆空壳/小方块凑命名"必须对全部物体统计, 否则 446 个
                # 物体的产物只能看到最大的 40 个, 碎片率被系统性低估。
                empty_objs=sum(1 for x in obj_faces if x == 0),
                tiny_objs=sum(1 for x in obj_faces if x < 20),
                obj_faces_median=(sorted(obj_faces)[len(obj_faces) // 2]
                                  if obj_faces else 0),
                max_obj_faces=max(obj_faces) if obj_faces else 0,
                scene_bbox_vol=(round(scene_vol, 6)
                                if scene_vol is not None else None),
                bulk_top=bulk_top,
                per_obj=sorted(per_obj, key=lambda d: -d['f'])[:40])

def _mat_look(m):
    """取材质的外观特征(颜色/金属度/粗糙度)。优先 Principled BSDF 的 Base Color,
    回退 viewport diffuse_color。用于判定'两个变体材质是不是只换了名字'。"""
    col, metal, rough = None, None, None
    try:
        if m.use_nodes and m.node_tree:
            for n in m.node_tree.nodes:
                if n.type != 'BSDF_PRINCIPLED':
                    continue
                bc = n.inputs.get('Base Color')
                if bc is not None:
                    if bc.is_linked:
                        col = 'linked'          # 接了贴图/节点, 颜色无法用单值表达
                    else:
                        col = [round(float(x), 4) for x in bc.default_value[:3]]
                for key, var in (('Metallic', 'metal'), ('Roughness', 'rough')):
                    inp = n.inputs.get(key)
                    if inp is not None and not inp.is_linked:
                        v = round(float(inp.default_value), 4)
                        if var == 'metal':
                            metal = v
                        else:
                            rough = v
                break
    except Exception:
        pass
    if col is None:
        try:
            col = [round(float(x), 4) for x in m.diffuse_color[:3]]
        except Exception:
            col = None
    return col, metal, rough


def materials_stats():
    mats = [m.name for m in bpy.data.materials]
    slot_counts = {}
    slot_map = {}
    for ob in bpy.data.objects:
        if ob.type == 'MESH':
            slot_counts[ob.name] = len(ob.material_slots)
            names = [s.material.name for s in ob.material_slots if s.material]
            if names:
                slot_map[ob.name] = names
    detail, unused = [], []
    for m in bpy.data.materials:
        col, metal, rough = _mat_look(m)
        detail.append(dict(name=m.name, users=m.users, color=col,
                           metallic=metal, roughness=rough))
        if m.users == 0:
            unused.append(m.name)
    return dict(count=len(mats), names=mats,
                max_slots=max(slot_counts.values()) if slot_counts else 0,
                objs_multi_slot=sum(1 for c in slot_counts.values() if c > 1),
                # 以下为 2026-10-14 新增: 支撑 VAR 分级判定(真变体 vs 只改了名字)
                detail=detail, unused=unused,
                slot_map=dict(list(slot_map.items())[:400]))

def _rest_default(data_path, idx):
    """pose bone 通道的静止值。用于判定一个 action 是不是"有名字但没动过"：
    location/rotation_euler 静止为 0, scale 为 1, 四元数 w=1 其余为 0。"""
    if data_path.endswith('scale'):
        return 1.0
    if data_path.endswith('rotation_quaternion'):
        return 1.0 if idx == 0 else 0.0
    return 0.0


def rig_stats():
    arms = [o for o in bpy.data.objects if o.type == 'ARMATURE']
    acts = [a.name for a in bpy.data.actions]
    info = []
    zero_weight_children = 0
    for a in arms:
        bones = len(a.data.bones)
        # 该骨架蒙皮的 mesh
        skinned = [o for o in bpy.data.objects
                   if o.type == 'MESH' and any(m.type == 'ARMATURE' and m.object == a
                                               for m in o.modifiers)]
        # 有 armature 修改器但没有对应顶点组的 mesh（可能未蒙皮）
        for o in skinned:
            vg = set(g.name for g in o.vertex_groups)
            bn = set(b.name for b in a.data.bones)
            if not (vg & bn):
                zero_weight_children += 1
        info.append(dict(name=a.name, bones=bones, skinned_meshes=len(skinned)))
    # 2026-10-14 新增: 真正的"姿势动作"= fcurve 作用在 pose.bones 上的 action。
    # bpy.data.actions 里混着相机转台动作和材质/可见性动画, 直接用 action_count 当
    # 姿势数会把"给材质打关键帧"也算成姿势(q02978 一家 31 个 action 里只有 2 个是姿势)。
    pose_acts = []
    pose_sig = {}
    nonrest_acts = []
    for a in bpy.data.actions:
        try:
            sig = {}
            moved = False
            for fc in _action_fcurves(a):
                dp = fc.data_path or ''
                if 'pose.bones' not in dp:
                    continue
                vals = [float(k.co[1]) for k in fc.keyframe_points]
                if vals:
                    # 用通道的取值区间(min,max)而非首关键帧: 有的产物把三个姿势都
                    # 从 frame1 的 rest 姿势渐变过去(frame 1/20/40), 只看首帧会误判成
                    # "三个姿势完全一样"。区间同时覆盖静态单帧姿势和循环动作。
                    sig['%s[%d]' % (dp, fc.array_index)] = (min(vals), max(vals))
                    if any(abs(v - _rest_default(dp, fc.array_index)) > 1e-3
                           for v in vals):
                        moved = True
            if sig:
                pose_acts.append(a.name)
                pose_sig[a.name] = sig
                if moved:
                    nonrest_acts.append(a.name)
        except Exception:
            pass
    # 姿势差异度。抓"把同一个姿势复制 N 份充数"——rubric 的 desc 一直声称查"姿势有差异",
    # 但此前没有任何字段真的度量它。
    #   frac: 两个 action 在共有通道上取值不同的比例, 对所有 pair 取均值(仅作诊断)。
    #   mag : 单个 pair 上的最大通道位移, 对所有 pair 取最小值 —— 用于计分。
    # 不用 frac 计分: 有的产物给全部骨头都打关键帧(171 条通道), 真正承载姿势的只有十来条,
    # 比例会被未变动的通道稀释, 等于惩罚"打帧打得全"。mag 与打帧风格无关, 直接回答
    # "姿势到底动了没有"; 取 pair 最小值则能抓出"3 个真姿势 + 2 个复制品"。
    div = mag = None
    if len(pose_sig) >= 2:
        keys = list(pose_sig)
        fr, mg = [], []
        for i in range(len(keys)):
            for j in range(i + 1, len(keys)):
                A, B = pose_sig[keys[i]], pose_sig[keys[j]]
                common = set(A) & set(B)
                if not common:
                    fr.append(1.0); mg.append(1.0)   # 通道集完全不同, 视作不同姿势
                    continue
                d = [max(abs(A[k][0] - B[k][0]), abs(A[k][1] - B[k][1]))
                     for k in common]
                fr.append(sum(1 for x in d if x > 1e-3) / len(common))
                mg.append(max(d))
        div = round(sum(fr) / len(fr), 4) if fr else None
        mag = round(min(mg), 4) if mg else None
    return dict(armatures=len(arms), actions=acts, action_count=len(acts),
                pose_actions=pose_acts, pose_action_count=len(pose_acts),
                pose_nonrest_actions=nonrest_acts,
                pose_nonrest_count=len(nonrest_acts),
                pose_divergence=div, pose_div_mag=mag,
                armature_detail=info, unskinned_children=zero_weight_children)

def physics_stats():
    sc = bpy.context.scene
    rbw = sc.rigidbody_world
    rb_objs = [o.name for o in bpy.data.objects if o.rigid_body is not None]
    rb_active = [o.name for o in bpy.data.objects
                 if o.rigid_body and o.rigid_body.type == 'ACTIVE']
    rb_passive = [o.name for o in bpy.data.objects
                  if o.rigid_body and o.rigid_body.type == 'PASSIVE']
    cache_frames = None
    if rbw and rbw.point_cache:
        pc = rbw.point_cache
        cache_frames = [pc.frame_start, pc.frame_end]
    # 力场
    ffs = [o.name for o in bpy.data.objects
           if o.field and o.field.type != 'NONE']
    return dict(has_rigidbody_world=rbw is not None,
                rb_objects=len(rb_objs), rb_active=len(rb_active),
                rb_passive=len(rb_passive), cache_frames=cache_frames,
                force_fields=ffs)

def _action_fcurves(action):
    """Blender 5.0 移除了扁平的 action.fcurves，改为分层 slotted action。
    兼容旧版（有 fcurves）与新版（layers->strips->channelbags->fcurves）。"""
    fcs = []
    legacy = getattr(action, 'fcurves', None)
    if legacy is not None:
        try:
            return list(legacy)
        except Exception:
            pass
    try:
        for layer in action.layers:
            for strip in layer.strips:
                for cb in getattr(strip, 'channelbags', []):
                    fcs.extend(cb.fcurves)
    except Exception:
        pass
    return fcs

def anim_stats():
    sc = bpy.context.scene
    animated = []
    cam_animated = False
    for ob in bpy.data.objects:
        ad = ob.animation_data
        if ad and ad.action:
            fcs = _action_fcurves(ad.action)
            n = sum(len(fc.keyframe_points) for fc in fcs)
            animated.append(dict(name=ob.name, type=ob.type,
                                 action=ad.action.name, keys=n))
            if ob.type == 'CAMERA' or ob == sc.camera:
                cam_animated = True
    # 世界/相机约束驱动的转台也算
    return dict(frame_start=sc.frame_start, frame_end=sc.frame_end,
                animated_objs=len(animated), camera_animated=cam_animated,
                detail=animated[:30])

def modifiers_params():
    mod_types = {}
    geonodes = []
    custom_props = {}
    prop_numeric = {}
    driver_detail = []
    shape_keys = {}
    drivers = 0
    for ob in bpy.data.objects:
        for m in ob.modifiers:
            mod_types[m.type] = mod_types.get(m.type, 0) + 1
            if m.type == 'NODES' and m.node_group:
                # geo-nodes 暴露的输入
                inputs = []
                try:
                    for it in m.node_group.interface.items_tree:
                        if getattr(it, 'in_out', '') == 'INPUT':
                            inputs.append(it.name)
                except Exception:
                    pass
                geonodes.append(dict(obj=ob.name, group=m.node_group.name,
                                     inputs=inputs))
        # 自定义属性（暴露的可调参数）
        keys = [k for k in ob.keys() if k not in ('_RNA_UI',)]
        if keys:
            custom_props[ob.name] = keys
            # 2026-10-14 新增: 只有数值/布尔属性才是"可拖动调参"的, 字符串属性多是备注。
            num = []
            for k in keys:
                try:
                    v = ob[k]
                except Exception:
                    continue
                if isinstance(v, bool) or isinstance(v, (int, float)):
                    num.append(k)
            if num:
                prop_numeric[ob.name] = num
        if ob.animation_data:
            drivers += len(ob.animation_data.drivers)
            # 2026-10-14 新增: driver 驱动了什么、变量引用了什么。
            # 判定"留的参数是不是真连到几何/外观上"而不是一个孤立的 custom property。
            for dr in ob.animation_data.drivers:
                tgts = []
                try:
                    for var in dr.driver.variables:
                        for t in var.targets:
                            dp = getattr(t, 'data_path', '') or ''
                            if dp:
                                tgts.append(dp)
                except Exception:
                    pass
                driver_detail.append(dict(obj=ob.name,
                                          path=dr.data_path or '', vars=tgts))
        # 2026-10-14 新增: shape key(排除 Basis)也是一种可调参数载体
        try:
            if ob.type == 'MESH' and ob.data.shape_keys:
                kn = [b.name for b in ob.data.shape_keys.key_blocks
                      if b.name != 'Basis']
                if kn:
                    shape_keys[ob.name] = kn
        except Exception:
            pass
    return dict(modifier_types=mod_types, geonodes=geonodes,
                custom_props=custom_props, driver_count=drivers,
                prop_numeric=prop_numeric, driver_detail=driver_detail[:200],
                shape_keys=shape_keys)

def scene_stats():
    sc = bpy.context.scene
    cams = [o.name for o in bpy.data.objects if o.type == 'CAMERA']
    lights = [o.name for o in bpy.data.objects if o.type == 'LIGHT']
    colls = [c.name for c in bpy.data.collections]
    world = sc.world.name if sc.world else None
    # 世界是否用 HDRI(environment texture)
    hdri = False
    if sc.world and sc.world.use_nodes:
        for n in sc.world.node_tree.nodes:
            if n.type == 'TEX_ENVIRONMENT':
                hdri = True
    # 2026-11-23: 全量物体名单 [名字, 类型, 是否隐藏渲染]。mesh.per_obj 只留面数前 40,
    # 几百个物体的场景里大量真部件和相机/灯/文字/曲线进不了名字匹配, 见 score_engine.names_sets。
    obj_index = [[o.name, o.type, bool(o.hide_render)] for o in sc.objects]
    return dict(cameras=cams, lights=lights, collections=colls, obj_index=obj_index,
                world=world, world_hdri=hdri,
                unit_scale=sc.unit_settings.scale_length)

def _volume_material(m):
    """材质输出节点的 Volume 口接了东西(体积材质)。"""
    if not (m and m.use_nodes and m.node_tree):
        return False
    return any(n.type == 'OUTPUT_MATERIAL' and n.inputs.get('Volume') is not None
               and n.inputs['Volume'].is_linked for n in m.node_tree.nodes)


def _eval_faces(cap):
    dg = bpy.context.evaluated_depsgraph_get()
    faces = 0
    for inst in dg.object_instances:
        ob = inst.object
        if ob.type == 'MESH' and ob.data is not None:
            faces += len(ob.data.polygons)
            if faces >= cap:
                break
    return min(faces, cap)


def gate_geo_stats(cap=1000):
    """V3.1.7 门禁用(只给门禁, 不进其他指标): 求值后的面数(含几何节点生成的面和实例, 数到 cap 为止;
    当前帧不够时再看中间帧和末帧, 生长动画首帧可能是空的)与体积内容(VOLUME 对象 / 用体积材质的网格对象)。
    mesh.tot_faces 只数原始网格, 几何节点场景会被误判为面数过少。最后恢复原帧。"""
    sc = bpy.context.scene
    f0 = sc.frame_current
    faces, at = _eval_faces(cap), f0
    if faces < cap:
        for f in ((sc.frame_start + sc.frame_end) // 2, sc.frame_end):
            if f == f0:
                continue
            sc.frame_set(f)
            n = _eval_faces(cap)
            if n > faces:
                faces, at = n, f
            if faces >= cap:
                break
        sc.frame_set(f0)
    vol = []
    for ob in bpy.data.objects:
        if ob.type == 'VOLUME' or (ob.type == 'MESH' and any(
                _volume_material(s.material) for s in ob.material_slots)):
            vol.append(ob.name)
    return dict(eval_faces=faces, eval_faces_cap=cap, eval_faces_frame=at,
                volume_objs=len(vol), volume_names=vol[:20])


def main():
    argv = sys.argv[sys.argv.index('--') + 1:]
    out = argv[0]
    result = dict(ok=True)
    for name, fn in [('mesh', mesh_stats), ('materials', materials_stats),
                     ('rig', rig_stats), ('physics', physics_stats),
                     ('anim', anim_stats), ('mods', modifiers_params),
                     ('scene', scene_stats), ('gate_geo', gate_geo_stats)]:
        try:
            result[name] = fn()
        except Exception as e:
            result[name] = dict(error=str(e))
    with open(out, 'w') as f:
        json.dump(jsafe(result), f, ensure_ascii=False, indent=1)
    print('AUDIT_DONE', out)

main()
