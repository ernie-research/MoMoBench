# -*- coding: utf-8 -*-
"""人形关节反折 / 头部扭转 / 拇指朝向 probe (V3.1.8-dev, 11-26). argv: -- out.json
骨骼识别: Mixamo (mixamorig:LeftForeArm), Rigify (forearm.L / DEF-forearm.L), 通用 (LowerArm_L, Elbow.R, Shin_L ...).
身体前方 f: 静息下脚骨方向的水平分量均值; 没有脚骨就用 -Y (Blender 角色默认朝 -Y), 再用髋部左右向量和竖直定号.
肘/膝: 在"上段骨自身的姿态坐标系"里看下段骨方向, 和静息时由解剖学给的自然弯折方向比 (肘向前弯, 膝向后弯).
  弯折角 bend > 35° 且弯折方向偏离自然方向 > 120° = 反折; 60..120° = 侧折. 与骨骼 roll 无关.
头: 头骨姿态把静息前方转到哪, 相对胸骨同样处理后的前方, 在胸骨水平面上的偏航角 yaw; |yaw| > 100° = 扭头.
拇指: 静息时拇指根相对手骨在 f 一侧(T/A-pose 掌心朝下时拇指朝前); 左右手对称(镜像后同侧). 逐帧看拇指根-尖方向在
  手骨坐标系里相对静息转了多少 (thumb_rot).
"""
import bpy, sys, json, re, math
from mathutils import Vector

out = sys.argv[sys.argv.index("--") + 1]
sc = bpy.context.scene
SIDE = [("L", re.compile(r"(^|[^a-z])(left|l)([^a-z]|$)|\.l$|_l$|\bl_|left", re.I)),
        ("R", re.compile(r"(^|[^a-z])(right|r)([^a-z]|$)|\.r$|_r$|\br_|right", re.I))]
PAT = {
    "upperarm": r"upper_?arm|uparm|arm_?upper|(?<![a-z])arm(?![a-z])|shoulder_?lower|humerus",
    "forearm": r"fore_?arm|lower_?arm|arm_?lower|lowarm|elbow|ulna|radius",
    "thigh": r"thigh|up_?leg|upper_?leg|leg_?upper|femur|hip_?leg",
    "shin": r"shin|calf|lower_?leg|leg_?lower|lowleg|knee|tibia|(?<![a-z])leg(?![a-z])",
    "foot": r"foot|ankle",
    "hand": r"(?<![a-z])hand(?![a-z])|wrist|palm",
    "thumb": r"thumb",
    "head": r"(?<![a-z])head(?![a-z])",
    "chest": r"chest|spine_?0?[2-9]|spine\.00[3-6]|upper_?body|torso|ribcage|spine",
}
BAD = re.compile(r"ctrl|control|(?<![a-z])ik(?![a-z])|_ik|ik_|target|pole|mch|(?<![a-z])org|twist|roll|helper|fk_?switch|prop|_end$|\.end$|"
                 r"(?<![a-z])tip|nub|null|socket|(?<![a-z])ears?(?![a-z])|hair|jaw|eye|brow|(?<![a-z])lid|cloth|tail|wing", re.I)


def side(n):
    s = re.sub(r"mixamorig\d*:", "", n)
    if re.search(r"(^|[^a-z])left|^left", s, re.I) or re.search(r"[._\- ]l$|^l[._\- ]|[._\-]l[._\-]", s, re.I):
        return "L"
    if re.search(r"(^|[^a-z])right|^right", s, re.I) or re.search(r"[._\- ]r$|^r[._\- ]|[._\-]r[._\-]", s, re.I):
        return "R"
    return None


def clean(n):
    s = re.sub(r"mixamorig\d*:|^(def|org)[-_.]", "", n, flags=re.I)
    s = re.sub(r"(left|right)", "", s, flags=re.I)
    s = re.sub(r"([a-z])([A-Z])", r"\1_\2", s)
    return s.lower()


def pick(arm):
    bones = [b for b in arm.data.bones if not BAD.search(b.name) or b.name.lower().startswith("def")]
    deform = [b for b in bones if b.use_deform]
    pool = deform if len(deform) >= 10 else bones
    got = {}
    for role, p in PAT.items():
        rx = re.compile(p, re.I)
        for b in pool:
            c = clean(b.name)
            if not rx.search(c):
                continue
            if role == "upperarm" and re.search(r"fore|lower|low", c):
                continue
            if role == "thigh" and re.search(r"lower|low", c):
                continue
            if role == "shin" and re.search(r"up|upper|thigh", c):
                continue
            if role in ("hand", "foot") and re.search(r"thumb|index|middle|ring|pinky|finger|toe", c):
                continue
            sd = side(b.name) if role not in ("head", "chest") else "C"
            if sd is None:
                continue
            key = (role, sd)
            prev = got.get(key)
            # 同名多根取最靠根的(数字最小/层级最浅), 胸骨取层级最深的脊柱骨里最高的
            depth = len(b.parent_recursive)
            if prev is None or (role == "chest" and b.head_local.z > prev.head_local.z) or \
                    (role not in ("chest",) and depth < len(prev.parent_recursive)):
                got[key] = b
    return got


def chain_fix(got):
    # 下段骨必须是上段骨的后代; 不是就用上段骨的第一个子骨代替
    for up, lo in (("upperarm", "forearm"), ("thigh", "shin")):
        for sd in "LR":
            u, l = got.get((up, sd)), got.get((lo, sd))
            if u and l and u not in l.parent_recursive and (l.head_local - u.tail_local).length < 0.2 * u.length:
                continue
            if u and (l is None or u not in l.parent_recursive):
                ch = [c for c in u.children if not BAD.search(c.name)]
                if ch:
                    got[(lo, sd)] = max(ch, key=lambda c: c.length)
                elif l is not None:
                    got.pop((lo, sd))
    return got


FACE = re.compile(r"eye|nose|mouth|visor|face|mask|beak|snout|muzzle|brow|lip|mustache|beard", re.I)


def owned(o, arm):
    p = o
    while p:
        if p == arm:
            return True
        p = p.parent
    return any(m.type == "ARMATURE" and m.object == arm for m in o.modifiers)


def bbc(o, dg):
    e = o.evaluated_get(dg)
    return sum((e.matrix_world @ Vector(c) for c in e.bound_box), Vector()) / 8


res = {"fs": sc.frame_start, "fe": sc.frame_end, "arms": []}
for arm in [o for o in sc.objects if o.type == "ARMATURE"]:
    got = chain_fix(pick(arm))
    limbs = [(k, s) for k in ("arm", "leg") for s in "LR"
             if got.get(("upperarm" if k == "arm" else "thigh", s)) and got.get(("forearm" if k == "arm" else "shin", s))]
    if not limbs and not got.get(("head", "C")):
        continue
    R = {"arm": arm.name, "bones": {"%s_%s" % k: b.name for k, b in got.items()}}
    # 静息前方 (2026-12-08): 方向只取髋关节左右向量叉竖直轴 —— (thighL−thighR)×Z 对任何朝向都精确等于角色正前方,
    # 与脚无关, 因此完全不受脚外八/内八影响 (旧版累加脚骨方向, 外八/内八会把"前"带偏, 已弃用).
    # 脚只用来定 180° 正负 (外八/内八偏转远小于 90°, 不改变与髋向的点积符号); 无脚骨时符号留给下面的 fw_vote.
    feet = [got[("foot", s)] for s in "LR" if ("foot", s) in got]
    fw_foot = Vector((0, 0, 0))
    for b in feet:
        d = b.tail_local - b.head_local
        fw_foot += Vector((d.x, d.y, 0))
    fw_foot = fw_foot.normalized() if fw_foot.length > 1e-6 else None
    fw, fw_dir = None, None
    if ("thigh", "L") in got and ("thigh", "R") in got:
        lr = got[("thigh", "L")].head_local - got[("thigh", "R")].head_local   # 指向角色左侧 (L/R 标签正确时)
        f2 = lr.cross(Vector((0, 0, 1)))                                       # (左)×Z = 前
        f2 = Vector((f2.x, f2.y, 0))
        if f2.length > 1e-6:
            fw, fw_dir = f2.normalized(), "hips"
    if fw is None:                       # 没有左右大腿: 退回脚向 (对脚外八/内八敏感, 仅作候选, 不硬判)
        fw = fw_foot if fw_foot is not None else Vector((0, -1, 0))
        fw_dir = "feet" if fw_foot is not None else "default"
    if fw_dir == "hips":
        if fw_foot is not None:          # 用脚向定 180° 正负 (外八/内八 < 90°, 不改变符号)
            fw = -fw if fw_foot.dot(fw) < 0 else fw
            fw_dir = "hips+feet_sign"
        else:
            fw_dir = "hips_nosign"       # 无脚骨, 180° 符号交给下面的 fw_vote
    R["fw_src"] = fw_dir
    R["fw"] = [round(x, 3) for x in fw]
    # 行进方向(travel-forward, 2026-12-08): 走/跑时用骨盆/胸骨的水平净位移当"前", 比静息脚向更可靠。
    # 只在角色确实位移、且与静息前方不冲突(<60°)时采用; 否则保留静息估计(倒走/横走交给 gait.py 另判)。
    _pb = arm.pose.bones
    _ref = got.get(("chest", "C")) or got.get(("thigh", "L")) or got.get(("thigh", "R"))
    travel, tv = 0.0, Vector((0, 0, 0))
    if _ref is not None:
        st = max(1, (sc.frame_end - sc.frame_start) // 60)
        p0 = p1 = None
        for f in range(sc.frame_start, sc.frame_end + 1, st):
            sc.frame_set(f)
            p = arm.matrix_world @ _pb[_ref.name].head
            p0 = p if p0 is None else p0
            p1 = p
        if p0 is not None and p1 is not None:
            tv = Vector((p1.x - p0.x, p1.y - p0.y, 0.0))
            travel = tv.length
    _dim = max(getattr(arm, "dimensions", (0.0, 0.0, 0.0)))
    body = _dim if _dim > 1e-6 else max([(b.tail_local - b.head_local).length for b in got.values()] or [1.0])
    R["travel"] = round(travel, 3)
    R["moving"] = bool(travel > 0.03 * body)
    if tv.length > 1e-6:
        R["travel_dir"] = [round(x, 3) for x in tv.normalized()]
    if R["moving"] and fw.length > 1e-6:
        fwt = tv.normalized()
        if math.degrees(fw.angle(fwt)) <= 60:
            fw, R["fw_src"] = fwt, "travel"
            R["fw"] = [round(x, 3) for x in fw]
        else:
            R["fw_travel_conflict"] = True   # 倒走/横走/朝向标签反了: 保守保留静息估计, gait.py 另判
    nat, fixed = {}, set()
    for k, s in limbs:
        u = got[("upperarm" if k == "arm" else "thigh", s)]
        ud = (u.tail_local - u.head_local).normalized()
        want = fw if k == "arm" else -fw
        n = want - ud * want.dot(ud)
        if n.length < 0.2:           # 上段骨几乎平行于前方, 用竖直代替
            want = Vector((0, 0, 1)) if k == "arm" else Vector((0, 0, -1))
            n = want - ud * want.dot(ud)
            fixed.add((k, s))        # 竖直兜底, 与前方定号无关
        n.normalize()
        nat[(k, s)] = u.matrix_local.to_3x3().inverted() @ n      # 上段骨静息局部系里的自然弯折方向
    hd, ch = got.get(("head", "C")), got.get(("chest", "C"))
    faces = []
    if hd:
        sc.frame_set(sc.frame_start)
        dg = bpy.context.evaluated_depsgraph_get()
        hc0 = arm.matrix_world @ ((arm.pose.bones[hd.name].head + arm.pose.bones[hd.name].tail) / 2)
        for o in sc.objects:
            if o.type == "MESH" and o.visible_get() and FACE.search(o.name) and \
                    (bbc(o, dg) - hc0).length < 2.5 * hd.length * max(arm.matrix_world.to_scale()):
                faces.append(o)
        R["face_objs"] = [o.name for o in faces][:12]
    step = max(1, (sc.frame_end - sc.frame_start) // 240)
    rows = []
    pb = arm.pose.bones
    for f in range(sc.frame_start, sc.frame_end + 1, step):
        sc.frame_set(f)
        r = {"f": f}
        for k, s in limbs:
            u = pb[got[("upperarm" if k == "arm" else "thigh", s)].name]
            l = pb[got[("forearm" if k == "arm" else "shin", s)].name]
            M = u.matrix.to_3x3().normalized()
            ul = Vector((0, 1, 0))
            vd = (l.tail - l.head)
            if vd.length < 1e-9:
                continue
            vl = M.inverted() @ vd.normalized()
            bend = math.degrees(ul.angle(vl))
            b = vl - ul * vl.dot(ul)
            dev = math.degrees(b.angle(nat[(k, s)])) if b.length > 1e-6 else 0.0
            r["%s_%s" % (k, s)] = (round(bend, 1), round(dev, 1))
        if hd and ch:
            Hm = pb[hd.name].matrix.to_3x3().normalized() @ hd.matrix_local.to_3x3().inverted()
            Cm = pb[ch.name].matrix.to_3x3().normalized() @ ch.matrix_local.to_3x3().inverted()
            up = (Cm @ Vector((0, 0, 1))).normalized()
            cf, hf = Cm @ fw, Hm @ fw
            cf, hf = cf - up * cf.dot(up), hf - up * hf.dot(up)
            # 前方几乎与胸骨竖直轴平行时(爬行/俯身把胸骨转平, 或头大幅低仰)水平投影退化, 偏航角不可信, 这帧不量
            if cf.length > 0.4 and hf.length > 0.4:
                y = math.degrees(cf.angle(hf))
                if up.dot(cf.cross(hf)) < 0:
                    y = -y
                r["yaw"] = round(y, 1)
            r["rel"] = round(math.degrees((Cm.inverted() @ Hm).to_quaternion().angle), 1)
            r["pitch"] = round(math.degrees((Hm @ Vector((0, 0, 1))).angle(up)), 1)
            if faces:   # 网格层面: 脸部件(眼/鼻/面罩...)相对头骨中心的朝向, 与胸骨前方的偏航
                dg = bpy.context.evaluated_depsgraph_get()
                W = arm.matrix_world
                hc = W @ ((pb[hd.name].head + pb[hd.name].tail) / 2)
                fv = sum((bbc(o, dg) for o in faces), Vector()) / len(faces) - hc
                cw, uw = (W.to_3x3() @ cf).normalized(), (W.to_3x3() @ up).normalized()
                fv = fv - uw * fv.dot(uw)
                # 脸部件离头骨中轴太近(面罩挂在胸前/整张脸皮包住头)时方向是噪声, 不量
                if fv.length > 0.2 * hd.length * max(W.to_scale()):
                    y = math.degrees(cw.angle(fv))
                    r["fyaw"] = round(-y if uw.dot(cw.cross(fv)) < 0 else y, 1)
        rows.append(r)
    # 前方定号投票: 脚骨 2 票, 脸部件 1 票, 首帧弯着(>15°)的每条肢 1 票(弯向和自然方向一致 +1, 相反 -1).
    # 票数为负 = 前方取反了(没脚骨时髋部左右标签反了等), 把非竖直兜底肢的 dev 取 180-dev, 拇指/脸同步翻号
    vote = 2 if feet else 0
    r0 = rows[0] if rows else {}
    if "fyaw" in r0:
        vote += 1 if abs(r0["fyaw"]) < 60 else -1 if abs(r0["fyaw"]) > 120 else 0
    for k, s in limbs:
        v = r0.get("%s_%s" % (k, s))
        if v and v[0] > 15 and (k, s) not in fixed:
            vote += 1 if v[1] < 60 else -1 if v[1] > 120 else 0
    R["fw_vote"] = vote
    if vote < 0 and R.get("fw_src") != "travel":
        R["fw_flip"] = True
        fw = -fw
        R["fw"] = [round(x, 3) for x in fw]
        for r in rows:
            for k, s in limbs:
                key = "%s_%s" % (k, s)
                if key in r and (k, s) not in fixed:
                    r[key] = (r[key][0], round(180 - r[key][1], 1))
            if "fyaw" in r:
                r["fyaw"] = round(r["fyaw"] - 180 if r["fyaw"] > 0 else r["fyaw"] + 180, 1)
    elif vote < 0:
        # 前方来自"真实位移"(travel): 角色确实朝那边走了, 脚/脸投票不能把它翻过来
        # (否则 walking 的 dev 全被 180-dev 反算). 只记下诊断, 不翻. 倒走/横走交给 gait.py.
        R["fw_flip_skipped_travel"] = True
    R["rows"] = rows
    lim = {}
    for k, s in limbs:
        key = "%s_%s" % (k, s)
        xs = [r[key] for r in rows if key in r]
        rev = [r["f"] for r in rows if key in r and r[key][0] > 35 and r[key][1] > 120]
        lat = [r["f"] for r in rows if key in r and r[key][0] > 35 and 60 < r[key][1] <= 120]
        lim[key] = {"n": len(xs), "bend_max": max((x[0] for x in xs), default=None), "rev": len(rev), "lat": len(lat),
                    "rev_frames": rev[:40], "lat_frames": lat[:40]}
    R["limbs"] = lim
    ys = [r["yaw"] for r in rows if "yaw" in r]
    if ys:
        tw = [r["f"] for r in rows if abs(r.get("yaw", 0)) > 100]
        R["head"] = {"yaw_max": max(ys, key=abs), "twist": len(tw), "twist_frames": tw[:40], "n": len(ys)}
        R["head"]["rel_max"] = max(r.get("rel", 0) for r in rows)
        R["head"]["rel_gt100"] = sum(1 for r in rows if r.get("rel", 0) > 100)
    fy = [r["fyaw"] for r in rows if "fyaw" in r]
    if fy:
        R.setdefault("head", {})
        ft = [r["f"] for r in rows if abs(r.get("fyaw", 0)) > 100]
        R["head"].update({"fyaw_max": max(fy, key=abs), "fyaw0": fy[0], "ftwist": len(ft), "ftwist_frames": ft[:40], "fn": len(fy)})
    # 拇指(静息): 拇指根相对手骨的位置 · 前方; 左右手各一
    sc.frame_set(sc.frame_start)
    th = {}
    for s in "LR":
        h = got.get(("hand", s))
        tb = [b for b in (h.children_recursive if h else []) if re.search("thumb", b.name, re.I)]
        if not h or not tb:
            continue
        t0 = min(tb, key=lambda b: len(b.parent_recursive))
        tips = [b for b in tb if not b.children]
        t1 = max(tips or tb, key=lambda b: len(b.parent_recursive))
        hc = (h.head_local + h.tail_local) / 2
        off = t1.tail_local - hc
        hdv = (h.tail_local - h.head_local).normalized()
        off = off - hdv * off.dot(hdv)
        th[s] = {"thumb": t1.name, "fw_side": round(off.normalized().dot(fw), 2) if off.length > 1e-6 else None}
        # 逐帧拇指在手骨坐标系里相对静息的转角
        Hr = h.matrix_local.to_3x3().inverted()
        dr = (Hr @ (t1.tail_local - t0.head_local)).normalized()
        rot = []
        for f in range(sc.frame_start, sc.frame_end + 1, step * 2):
            sc.frame_set(f)
            Hp = pb[h.name].matrix.to_3x3().normalized().inverted()
            dp = Hp @ (pb[t1.name].tail - pb[t0.name].head)
            if dp.length > 1e-9:
                rot.append(math.degrees(dr.angle(dp.normalized())))
        th[s]["rot_max"] = round(max(rot), 1) if rot else None
        th[s]["rot_med"] = round(sorted(rot)[len(rot) // 2], 1) if rot else None
    # 掌心: 静息掌心法线 = 有拇指骨时 拇指侧 x 手骨轴 (右手; 左手反号), 否则 = (朝身体中线 + 朝下) 去掉手骨轴分量
    # (垂手时=朝内, T-pose 时=朝下). 举手(手骨头高于上臂根)的帧里看掌心朝前的分量 palm_fw: >0 朝前, ~0 侧对, <0 朝后
    mid = sum(((b.head_local) for b in got.values()), Vector()) / max(1, len(got))
    palm = {}
    for s in "LR":
        h, ua = got.get(("hand", s)), got.get(("upperarm", s))
        if not h or not ua:
            continue
        ax = (h.tail_local - h.head_local).normalized()
        tb = [b for b in h.children_recursive if re.search("thumb", b.name, re.I)]
        if tb:
            t = max(tb, key=lambda b: len(b.parent_recursive)).tail_local - h.head_local
            t = t - ax * t.dot(ax)
            n = t.cross(ax) if s == "R" else ax.cross(t)
            src = "thumb"
        else:
            med = mid - h.head_local
            n = Vector((med.x, med.y, 0)).normalized() + Vector((0, 0, -1))
            n = n - ax * n.dot(ax)
            src = "heur"
        if n.length < 1e-6:
            continue
        nl = h.matrix_local.to_3x3().inverted() @ n.normalized()
        vals = []
        for f in range(sc.frame_start, sc.frame_end + 1, step * 2):
            sc.frame_set(f)
            ph, pu = pb[h.name], pb[ua.name]
            if ph.head.z <= pu.head.z:
                continue
            nw = (ph.matrix.to_3x3().normalized() @ nl).normalized()
            vals.append((f, round(nw.dot(fw), 2)))
        if vals:
            v = sorted(x for _, x in vals)
            palm[s] = {"src": src, "n_up": len(vals), "palm_fw_med": v[len(v) // 2], "palm_fw_min": v[0],
                       "back_frames": [f for f, x in vals if x < -0.5][:20]}
    R["palm"] = palm
    R["thumb"] = th
    R["rows"] = rows[::max(1, len(rows) // 120)]
    res["arms"].append(R)
json.dump(res, open(out, "w"), indent=1)
print("POSE_OK", json.dumps([{k: a.get(k) for k in ("arm", "limbs", "head", "thumb")} for a in res["arms"]])[:3000])
