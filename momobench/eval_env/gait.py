# -*- coding: utf-8 -*-
"""V3.1.7 角色朝向/步态的确定性检查(在 Blender 里由 render_anim_frames.py 调用), 不依赖判官看图。

动机: q00908(倒着跑、头反)、q01270(步态怪)的主体跟拍图上已画了移动方向箭头, 判官仍判正常。
骨架各自的"前方"轴约定不一(-Y/+Y/+X 都有), 所以朝向不读骨骼轴, 而是用几何:
  身体朝向 = 脚(foot/toe 骨或脚部 mesh)从脚跟指向脚尖的水平方向, 每帧在世界坐标里取;
  面部朝向 = 面部部件(眼/鼻/嘴/面罩...)中心相对头骨的水平偏移; 没有面部部件时退回
             "头相对胸的偏航角相对静息姿态的变化"。
  移动方向 = 髋/根骨(没有就用演员包围盒中心)在 ±k 帧窗口内的水平位移。
输出:
  backward_frac  移动帧里身体朝向与移动方向夹角 >120° 的比例(倒着走)
  sideways_frac  夹角 60°~120° 的比例(横着平移)
  head_rev_frac  面部朝向与身体朝向夹角 >100° 的帧比例(头反)
  steps / glide  移动距离与迈步次数: 移动 >1.5 身高却几乎没抬脚 = 滑行
  slide_ratio    着地脚的水平速度 / 身体速度(中位), 大 = 脚底打滑
"""
import math, re, time
import numpy as np
from mathutils import Vector

FOOT_RE = re.compile(r"(foot|toe|ball|heel|ankle|boot|shoe|cleat|sole)", re.I)
HEAD_RE = re.compile(r"head", re.I)
CHEST_RE = re.compile(r"(chest|spine|torso|upper.?body|neck)", re.I)
HIP_RE = re.compile(r"(hip|pelvis|root|cog|torso|body|spine)", re.I)
# 面部部件按词匹配(拆驼峰/分隔符后逐词比), 不做子串匹配: 子串会把 Brown(发色)、facet、
# buckle face、Sidearm muzzle 也当成脸(2026-11-23, deepseek q01389 / gpt-6.1 q02978)。
FACE_TOK = {"eye", "eyes", "eyeball", "eyeballs", "eyelid", "eyelids", "eyebrow", "eyebrows", "eyelash",
            "eyelashes", "nose", "nostril", "nostrils", "mouth", "pupil", "pupils", "iris", "irises", "brow",
            "brows", "lash", "lashes", "face", "mask", "visor", "lip", "lips", "teeth", "tooth", "cheek",
            "cheeks", "beak", "snout", "muzzle"}
SKIP_RE = re.compile(r"((^|[._\- ])(ik|mch|ctrl|pole|fk)([._\- ]|$)|control|target|_end$|\.end$)", re.I)
BUDGET = 150.0


def _side(name):
    n = name.lower()
    if re.search(r"(\.|_|-|\b)(l|left)(\b|\.|_|$)|left", n):
        return "L"
    if re.search(r"(\.|_|-|\b)(r|right)(\b|\.|_|$)|right", n):
        return "R"
    return None


def _hdir(v):
    v = np.array([v[0], v[1], 0.0])
    n = np.linalg.norm(v)
    return v / n if n > 1e-9 else None


def _ang(a, b):
    return math.degrees(math.acos(max(-1.0, min(1.0, float(a @ b)))))


def _pick_bones(arm):
    pbs = list(arm.pose.bones)
    deform = [p for p in pbs if p.bone.use_deform] or pbs
    clean = [p for p in deform if not SKIP_RE.search(p.name)] or deform
    feet = {}
    for p in clean:
        if FOOT_RE.search(p.name):
            s = _side(p.name)
            if s:
                feet.setdefault(s, []).append(p)
    # 每侧取最靠末端(层级最深)的脚骨: toe 比 foot 更能代表脚尖方向, 但 toe 太短时用 foot
    for s in feet:
        feet[s].sort(key=lambda p: -len(p.parent_recursive))
    head = next((p for p in clean if HEAD_RE.search(p.name) and "end" not in p.name.lower()), None)
    chest = None
    for p in clean:
        if CHEST_RE.search(p.name) and (head is None or p in head.parent_recursive):
            if chest is None or len(p.parent_recursive) > len(chest.parent_recursive):
                chest = p
    hips = None
    for p in clean:
        if HIP_RE.search(p.name):
            if hips is None or len(p.parent_recursive) < len(hips.parent_recursive):
                hips = p
    if hips is None:
        hips = min(clean, key=lambda p: len(p.parent_recursive)) if clean else None
    return feet, head, chest, hips


def _foot_dir(arm, plist, H):
    """world 水平脚尖方向: 取该侧链上水平分量足够的骨(head->tail)。返回 (dir, 脚底点)。"""
    mw = arm.matrix_world
    for p in [plist[-1]] + plist[:-1]:   # 先试父(foot), 再试 toe
        h, t = mw @ p.head, mw @ p.tail
        d = np.array(t - h)
        L = np.linalg.norm(d)
        if L < 1e-6:
            continue
        hz = math.hypot(d[0], d[1])
        if hz >= 0.35 * L and L >= 0.02 * H:
            return _hdir(d), np.array(h)
    p = plist[0]
    return None, np.array(mw @ p.head)


def _face_rest_dir(sc, arm, head, faces):
    """静息姿态下面部部件中心相对头骨根的水平方向(骨架空间)。静息姿态的脸一定朝身体前方,
    所以它是判脚骨正负最可靠的参照。没有面部部件或头骨时返回 None。"""
    import bpy
    if not faces or head is None:
        return None
    old = arm.data.pose_position
    try:
        arm.data.pose_position = "REST"
        bpy.context.view_layer.update()
        dg = bpy.context.evaluated_depsgraph_get()
        fc = np.mean([_center(o, dg) for o in faces], 0)
    finally:
        arm.data.pose_position = old
        bpy.context.view_layer.update()
    hw = np.array(arm.matrix_world @ head.bone.head_local)
    off = np.array(arm.matrix_world.inverted().to_3x3() @ Vector((fc - hw).tolist()))
    # 面部中心几乎正对头骨上方(整张脸的壳、头盔)时水平分量是噪声, 不用来定向(sample-model q01373)
    if math.hypot(off[0], off[1]) < 0.3 * np.linalg.norm(off):
        return None
    return _hdir(off)


def _foot_axis(plist):
    for p in [plist[-1]] + plist[:-1]:
        d = np.array(p.bone.tail_local - p.bone.head_local)
        L = np.linalg.norm(d)
        if L > 1e-6 and math.hypot(d[0], d[1]) >= 0.35 * L:
            return d
    return None


def _foot_sign(sc, arm, plist, members, face_dir=None):
    """静息姿态下校正脚骨方向: 有的骨架脚骨是脚尖->脚跟。返回 (+1/-1, 点数, 依据)。
    依据按可靠性排序:
      face: 静息姿态的面部朝向与脚骨水平方向夹角明确(|cos|>=0.5)时, 同向 +1, 反向 -1。
      mesh: 脚部顶点(顶点组权重>0.3, 加上 BONE 父子挂在脚骨上的网格, 都取静息姿态)重心相对踝点
            (小腿骨末端)的水平方向; 重心明显偏离踝点且方向明确时才翻转。
      default: 以上都不成立, +1。
    2026-11-23: 以前只用顶点组重心。顶点组里常只有踝部套环/鞋面之类正对踝点或偏向脚跟的小件,
    重心方向是噪声, 正着走被判成倒着走、头被判拧反(opus q05072、gemini q01347、glm q06787 等)。"""
    d = _foot_axis(plist)
    bd = _hdir(d) if d is not None else None
    if bd is None:
        return 1, 0, "default"
    if face_dir is not None and abs(float(face_dir @ bd)) >= 0.5:
        return (1 if float(face_dir @ bd) > 0 else -1), 0, "face"
    names = {p.name for p in plist}
    inv = arm.matrix_world.inverted()
    pts = []
    import bpy
    old = arm.data.pose_position
    try:
        arm.data.pose_position = "REST"
        bpy.context.view_layer.update()
        for o in sc.objects:
            if o.type != "MESH":
                continue
            q = o
            while q is not None and not (q.parent == arm and q.parent_type == "BONE"):
                q = q.parent
            bone_child = q is not None and q.parent_bone in names
            idx = {g.index for g in o.vertex_groups if g.name in names} if o.name in members else set()
            if not idx and not bone_child:
                continue
            M = inv @ o.matrix_world
            for v in o.data.vertices[:200000]:
                if bone_child or any(g.group in idx and g.weight > 0.3 for g in v.groups):
                    pts.append(np.array(M @ v.co))
    finally:
        arm.data.pose_position = old
        bpy.context.view_layer.update()
    if len(pts) < 4:
        return 1, len(pts), "default"
    foot = plist[-1]
    shin = _shin_of(arm, plist)
    ank = shin.bone.tail_local if shin is not None else foot.bone.head_local
    off = np.mean(pts, 0) - np.array(ank)
    c = _hdir(off)
    if c is None or math.hypot(off[0], off[1]) < 0.25 * math.hypot(d[0], d[1]) or abs(float(c @ bd)) < 0.5:
        return 1, len(pts), "default"
    return (1 if float(c @ bd) >= 0 else -1), len(pts), "mesh"


def _name_tokens(n):
    n = re.sub(r"([a-z])([A-Z])", r"\1 \2", n)
    return {t for t in re.split(r"[^a-z]+", n.lower()) if t}


def _face_objs(sc, arm, members):
    out = []
    for n in members:
        o = sc.objects.get(n)
        if o is not None and _name_tokens(n) & FACE_TOK:
            out.append(o)
    return out


def _near_head(sc, arm, head, faces, size):
    """只留静息姿态下靠近头骨的面部部件: 名字像脸但挂在腰上/胸口的(枪口、腰扣)不算。
    距离 = 部件包围盒中心到头骨线段, 阈值 max(1.5 倍头骨长, 0.12 角色尺寸)。"""
    import bpy
    if not faces or head is None:
        return faces
    old = arm.data.pose_position
    try:
        arm.data.pose_position = "REST"
        bpy.context.view_layer.update()
        dg = bpy.context.evaluated_depsgraph_get()
        cs = [_center(o, dg) for o in faces]
    finally:
        arm.data.pose_position = old
        bpy.context.view_layer.update()
    a = np.array(arm.matrix_world @ head.bone.head_local)
    b = np.array(arm.matrix_world @ head.bone.tail_local)
    ab = b - a
    L = float(np.linalg.norm(ab))
    R = max(1.5 * L, 0.12 * float(size))
    keep = []
    for o, c in zip(faces, cs):
        t = 0.0 if L < 1e-9 else min(1.0, max(0.0, float((c - a) @ ab) / (L * L)))
        if np.linalg.norm(c - (a + t * ab)) <= R:
            keep.append(o)
    return keep


def _shin_of(arm, plist):
    """脚骨上面那根小腿骨(静息姿态)。脚骨的父常是 foot_ik / foot_ctrl 之类控制骨, 直接拿父骨当小腿,
    \"膝盖\"会算成 root->控制骨 的连线(2026-11-23, sample-model q04458 / gpt-6.1 q02978)。
    父骨是形变骨且末端贴着脚骨根时用父骨, 否则在形变骨里找末端离脚骨根最近的那根。"""
    foot = plist[-1]
    names = {p.name for p in plist}
    fh = foot.bone.head_local
    tol = max(0.5 * foot.bone.length, 1e-4)
    p = foot.parent
    if p is not None and p.bone.use_deform and not SKIP_RE.search(p.name) and (p.bone.tail_local - fh).length <= tol:
        return p
    best, bd = None, tol
    for q in arm.pose.bones:
        if q.name in names or not q.bone.use_deform or SKIP_RE.search(q.name):
            continue
        d = (q.bone.tail_local - fh).length
        if d <= bd and (q.bone.tail_local - q.bone.head_local).length > 1e-6:
            best, bd = q, d
    return best


def _thigh_of(arm, sh):
    if sh is None:
        return None
    tol = max(0.25 * sh.bone.length, 1e-4)
    p = sh.parent
    if p is not None and p.bone.use_deform and not SKIP_RE.search(p.name) and (p.bone.tail_local - sh.bone.head_local).length <= tol:
        return p
    best, bd = None, tol
    for q in arm.pose.bones:
        if q == sh or not q.bone.use_deform or SKIP_RE.search(q.name):
            continue
        d = (q.bone.tail_local - sh.bone.head_local).length
        if d <= bd and q.bone.length > 1e-6:
            best, bd = q, d
    return best


def _center(o, dg):
    ev = o.evaluated_get(dg)
    pts = np.array([list(ev.matrix_world @ Vector(c)) for c in ev.bound_box])
    return pts.mean(0)


def _rel_rot_angle(arm, a, b):
    """b 相对 a 的旋转, 与静息姿态比的总转角(度)。轴向无关, 用于没有面部部件时判头是否拧反。"""
    if a is None or b is None:
        return None
    r_pose = (a.matrix.to_3x3().inverted() @ b.matrix.to_3x3())
    r_rest = (a.bone.matrix_local.to_3x3().inverted() @ b.bone.matrix_local.to_3x3())
    d = r_rest.inverted() @ r_pose
    return math.degrees(d.to_quaternion().angle)


def _runs(flags, frames):
    out, st = [], None
    for f, x in zip(frames, flags):
        if x and st is None:
            st = f
        if not x and st is not None:
            out.append([st, prev])
            st = None
        prev = f
    if st is not None:
        out.append([st, prev])
    return out[:6]


def analyze(sc, info, chars, actors, frames, fps):
    import bpy
    members = set(actors.get(info["actor"], []))
    arms = sorted((an for an, ms in chars.items() if members & set(ms)),
                  key=lambda an: -len(set(chars[an]) & members))
    if not arms:
        return {"skipped": "no_armature"}
    arm = sc.objects.get(arms[0])
    feet, head, chest, hips = _pick_bones(arm)
    faces = _near_head(sc, arm, head, _face_objs(sc, arm, members), info["size"])
    face_dir = _face_rest_dir(sc, arm, head, faces)
    if face_dir is None:
        faces = []                            # 静息姿态都定不出脸朝向, 逐帧的脸方向也不可信
    signs = {s: _foot_sign(sc, arm, pl, members, face_dir) for s, pl in feet.items()}
    # 静息姿态的身体前方(骨架空间) = 各脚骨水平方向(已校正正负)之和; 每帧用髋骨的旋转把它带到世界。
    # 这样某只脚翻转时身体朝向不受影响, 可以单独判"脚翻向身后"。
    F_rest = None
    if hips is not None:
        acc = np.zeros(3)
        for s_, pl in feet.items():
            d = _foot_axis(pl)
            if d is not None:
                acc += _hdir(d) * signs[s_][0]
        if np.linalg.norm(acc) > 1e-6:
            F_rest = Vector((acc / np.linalg.norm(acc)).tolist())
    legs = {}
    for s_, pl in feet.items():
        sh = _shin_of(arm, pl)                # 小腿, 小腿上面是大腿(跳过 IK/控制骨)
        th = _thigh_of(arm, sh)
        if sh is not None and th is not None:
            legs[s_] = (th, sh)
    mw = arm.matrix_world
    t0 = time.time()
    rec = []
    for f in frames:
        if time.time() - t0 > BUDGET:
            break
        sc.frame_set(f)
        dg = bpy.context.evaluated_depsgraph_get()
        r = {"f": f, "hip": np.array(mw @ hips.head) if hips else _center(arm, dg)}
        r["head"] = np.array(mw @ head.head) if head else None
        for s, pl in feet.items():
            d, p = _foot_dir(arm, pl, info["size"])
            r["fd" + s], r["fp" + s] = (None if d is None else d * signs[s][0]), p
        if faces and head is not None:
            fc = np.mean([_center(o, dg) for o in faces], 0)
            r["face"] = _hdir(fc - r["head"])
        r["hrot"] = _rel_rot_angle(arm, chest, head)
        if F_rest is not None:
            Rp = hips.matrix.to_3x3() @ hips.bone.matrix_local.to_3x3().inverted()
            r["pel"] = _hdir(np.array(mw.to_3x3() @ (Rp @ F_rest)))
        if r["head"] is not None:
            tv = r["head"] - r["hip"]
            r["tilt"] = math.degrees(math.atan2(math.hypot(tv[0], tv[1]), max(tv[2], 1e-9))) if tv[2] > 0 else 180.0
        for s, (th, sh) in legs.items():
            hj, kn, an = np.array(mw @ th.head), np.array(mw @ sh.head), np.array(mw @ sh.tail)
            u, w = kn - hj, an - kn
            bend = _ang(u / (np.linalg.norm(u) + 1e-9), w / (np.linalg.norm(w) + 1e-9))
            r["knee" + s] = (bend, _hdir(kn - (hj + an) / 2))
        rec.append(r)
    n = len(rec)
    if n < 8:
        return {"skipped": "too_few_frames", "n": n}
    fr = [r["f"] for r in rec]
    zs = [r[k][2] for r in rec for k in ("fpL", "fpR") if k in r]
    H = (max(r["head"][2] for r in rec if r["head"] is not None) - min(zs)) if (zs and head) else 0.0
    H = float(H)
    if H <= 0.05 * info["size"]:
        H = float(info["size"]) / 1.4
    P = np.array([r["hip"] for r in rec])
    k = max(1, int(round(0.15 * fps / max(1, np.median(np.diff(fr))))))
    vel = np.zeros((n, 3))
    for i in range(n):
        a, b = max(0, i - k), min(n - 1, i + k)
        dt = (fr[b] - fr[a]) / float(fps)
        if dt > 0:
            vel[i] = (P[b] - P[a]) / dt
    vel[:, 2] = 0
    spd = np.linalg.norm(vel, axis=1)
    moving = spd > 0.25 * H
    body = []
    for r in rec:
        if r.get("pel") is not None:
            body.append(r["pel"]); continue
        ds = [r[k] for k in ("fdL", "fdR") if r.get(k) is not None]
        b = _hdir(np.sum(ds, 0)) if ds else None
        body.append(b if b is not None else r.get("face"))
    # 脚翻向身后: 直立帧里某只脚尖方向与身体前方夹角 >100°
    fflip, n_up = [], 0
    for i, r in enumerate(rec):
        bad = False
        if r.get("tilt", 0.0) <= 50 and body[i] is not None:
            n_up += 1
            for s_ in ("L", "R"):
                d = r.get("fd" + s_)
                if d is not None and _ang(d, body[i]) > 100:
                    bad = True
        fflip.append(bad)
    ff = sum(fflip) / max(n_up, 1)
    src = "feet" if any(r.get("fdL") is not None or r.get("fdR") is not None for r in rec) else \
          "face" if faces else "none"
    back, side, nmov = [], [], 0
    for i in range(n):
        prone = rec[i].get("tilt", 0.0) > 50
        if not moving[i] or body[i] is None or prone:
            back.append(False); side.append(False); continue
        nmov += 1
        a = _ang(body[i], vel[i] / spd[i])
        back.append(a > 120); side.append(60 <= a <= 120)
    hrev = []
    for i, r in enumerate(rec):
        if r.get("tilt", 0.0) > 50:
            hrev.append(False)
        elif r.get("face") is not None and src == "feet" and body[i] is not None:
            hrev.append(_ang(r["face"], body[i]) > 100)
        elif r.get("hrot") is not None:
            hrev.append(r["hrot"] > 100)
        else:
            hrev.append(False)
    # 迈步: 每只脚相对自身最低点抬起 >6% 身高算一次抬脚
    steps, slide = 0, []
    for s in ("L", "R"):
        z = np.array([r["fp" + s][2] if ("fp" + s) in r else np.nan for r in rec])
        if np.all(np.isnan(z)):
            continue
        base = np.nanmin(z)
        up = z > base + 0.06 * H
        planted = z < base + 0.03 * H
        steps += int(np.sum(up[1:] & ~up[:-1] & moving[1:]))
        for i in range(1, n):
            if planted[i] and planted[i - 1] and moving[i]:
                dt = (fr[i] - fr[i - 1]) / float(fps)
                fv = (rec[i]["fp" + s] - rec[i - 1]["fp" + s])[:2] / dt
                slide.append(float(np.linalg.norm(fv) / max(spd[i], 1e-6)))
    kbad, kn_n = [], 0
    for i, r in enumerate(rec):
        bad = False
        if r.get("tilt", 0.0) <= 50 and body[i] is not None:
            for s_ in ("L", "R"):
                kv = r.get("knee" + s_)
                if kv and kv[0] > 20 and kv[1] is not None:
                    kn_n += 1
                    bad = bad or _ang(kv[1], body[i]) > 60
        kbad.append(bad)
    kf = sum(kbad) / max(1, sum(1 for i, r in enumerate(rec) if any(
        (r.get("knee" + s_) or (0,))[0] > 20 for s_ in ("L", "R")) and r.get("tilt", 0.0) <= 50))
    # 膝盖朝后: 逐个弯膝样本看膝盖水平方向与"脸(没有脸部件时用身体)前方"夹角 >100°。膝盖由关节位置算出,
    # 与骨轴约定无关。两膝都朝后 = 腿像倒着长, 观感是"身体朝后、头扭了 180°、脸和后背同向"(q00908);
    # 此时行进方向沿脸 = 身体倒着走。
    krev, kr_n, kback, kb_n = [], 0, [], 0
    leg = {s_: [0, 0, 0] for s_ in ("L", "R")}          # 每条腿: 弯膝样本数, 朝后(>100°)数, 朝前(<60°)数
    for i, r in enumerate(rec):
        ref = r.get("face") if r.get("face") is not None else body[i]
        if r.get("tilt", 0.0) > 50 or ref is None:
            krev.append(False); continue
        fl = False
        for s_ in ("L", "R"):
            kv = r.get("knee" + s_)
            if kv and kv[0] > 20 and kv[1] is not None:
                kr_n += 1
                a_ = _ang(kv[1], ref)
                b = a_ > 100
                leg[s_][0] += 1; leg[s_][1] += b; leg[s_][2] += a_ < 60
                fl = fl or b
                kback.append(b)
                if moving[i]:
                    kb_n += 1
        krev.append(fl)
    krf = sum(kback) / max(kr_n, 1)
    leg_back = {s_: round(v[1] / v[0], 3) for s_, v in leg.items() if v[0] >= 10}
    leg_fwd = {s_: round(v[2] / v[0], 3) for s_, v in leg.items() if v[0] >= 10}
    dist = float(sum(np.linalg.norm((P[i] - P[i - 1])[:2]) for i in range(1, n) if moving[i]))
    bf = sum(back) / max(nmov, 1)
    sf = sum(side) / max(nmov, 1)
    hf = sum(hrev) / n
    sr = float(np.median(slide)) if len(slide) >= 4 else None
    glide = dist > 1.5 * H and steps <= 1 and bool(feet)
    mov_s = nmov * float(np.median(np.diff(fr))) / fps
    facing = "strong" if (bf >= 0.4 and mov_s >= 0.5) else "mild" if (bf >= 0.2 and mov_s >= 0.5) or sf >= 0.6 else "none"
    # 任一条腿 ≥60% 弯膝样本膝盖朝后 = 反关节; 且两条腿都不朝前(<60° 的不到一半)时, 腿部整体朝后,
    # 沿脸的方向移动就成了"身体倒着走、头扭 180°"
    knee_rev = bool(leg_back) and max(leg_back.values()) >= 0.6
    legs_back = knee_rev and len(leg_fwd) == 2 and max(leg_fwd.values()) < 0.5
    if legs_back and kb_n >= 10 and mov_s >= 0.5:
        facing = "strong"
    if src == "none":
        facing = "unknown"
    headl = "strong" if hf >= 0.3 or knee_rev else "mild" if hf >= 0.1 or (leg_back and max(leg_back.values()) >= 0.3) else "none"
    gaitl = "strong" if glide or (kf >= 0.5 and kn_n >= 10) or ff >= 0.10 else \
        "mild" if (sr is not None and sr >= 0.6) or (kf >= 0.25 and kn_n >= 10) or ff >= 0.03 else "none"
    dbg = None
    import os
    if os.environ.get("GAIT_DEBUG"):
        dbg = [[fr[i], round(float(spd[i]), 2), np.round(vel[i] / max(spd[i], 1e-9), 2).tolist(),
                None if body[i] is None else np.round(body[i], 2).tolist(),
                [None if rec[i].get("fd" + x) is None else np.round(rec[i]["fd" + x], 1).tolist() for x in "LR"],
                None if rec[i].get("face") is None else np.round(rec[i]["face"], 1).tolist(), round(rec[i].get("tilt", -1))]
               for i in range(n) if moving[i]][::4][:20]
    return {"debug": dbg, "armature": arm.name, "facing_source": src, "n_frames": n, "height": round(H, 3),
            "moving_frames": nmov, "moving_seconds": round(mov_s, 2), "travel": round(dist, 3),
            "backward_frac": round(bf, 3), "sideways_frac": round(sf, 3), "head_rev_frac": round(hf, 3),
            "backward_frames": _runs(back, fr), "sideways_frames": _runs(side, fr), "head_rev_frames": _runs(hrev, fr),
            "steps": int(steps), "knee_bad_frac": round(float(kf), 3), "knee_bent_samples": kn_n,
            "knee_bad_frames": _runs(kbad, fr),
            "knee_face_rev_frac": round(float(krf), 3), "knee_face_samples": kr_n,
            "knee_face_rev_frames": _runs(krev, fr), "knee_moving_samples": kb_n,
            "leg_back": leg_back, "leg_fwd": leg_fwd, "legs_back": bool(legs_back),
            "foot_flip_frac": round(float(ff), 3), "foot_flip_frames": _runs(fflip, fr),
            "body_source": "pelvis" if F_rest is not None else src, "prone_frames": _runs([r.get("tilt", 0.0) > 50 for r in rec], fr), "slide_ratio": None if sr is None else round(sr, 3), "glide": glide,
            "bones": {"feet": {s: [p.name for p in v][:3] for s, v in feet.items()}, "head": head and head.name,
                      "chest": chest and chest.name, "hips": hips and hips.name, "face_objs": [o.name for o in faces][:6],
                      "foot_sign": {s: v for s, v in signs.items()}},
            "facing": facing, "head": headl, "gait": gaitl,
            "seconds": round(time.time() - t0, 1)}
