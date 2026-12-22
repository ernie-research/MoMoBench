#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""动画采样渲染(无头 Blender): 在场景帧范围内均匀取 N 帧(默认 24), 渲染低分辨率时间序列,
并输出确定性的时间域指标, 给 anim_judge.py 用。

为什么不逐帧打分: 动画判断的是"运动是否存在/连贯/可信", 不需要每帧单独评分。24 帧均匀采样足以暴露
静止、瞬移、塌缩、循环不闭合; 逐帧渲染 + 逐帧调用判官成本高 10 倍而信息增量很小。
有物理模拟(刚体/布料/软体/流体/粒子)时必须从起始帧顺序步进, 否则缓存不成立 —— 这种情况先顺序走一遍。
灯光: 与全景/特写同口径的评测方统一三点光; 相机: 优先用模型自己的场景相机(含转台动画), 没有才补一个。

用法: run_blender --background <blend> --python render_anim_frames.py -- <case_dir> [N=24] [res=512] [samples=16]
产物: <case>/anim/f<idx>_<frame>.png, anim/sheet_0.png, sheet_1.png (各 12 格, 4x3), <case>/anim.json
B3_DENSIFY: JSON like "[[a,b],...]" -> additionally render N frames inside each flagged [a,b] window
into anim/sheet_d<k>.png (denser sampling for a sparsely-sampled action interval), recorded in anim.json.
V3.1.7 追加(见 anim_extra.py): anim/subject_<k>.png 主体跟拍图; anim.json 里 dense(瞬移/抽搐)、
motion_clip(逐帧穿模)、subject、dense_luma(连续帧闪烁/突变)。
"""
import bpy, sys, os, json, math, time
import numpy as np
from mathutils import Vector
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import engine_pick
import anim_extra as AX
import gait

CLIP_BUDGET = 240.0                     # V3.1.7 逐帧穿模检查的总时间预算(秒)
DENSE_BUDGET = 300.0                    # V3.1.7 稠密几何扫描(第一遍)的时间预算(秒)

ARGV = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
CASE = ARGV[0]
NF = int(ARGV[1]) if len(ARGV) > 1 else 24
RES = int(ARGV[2]) if len(ARGV) > 2 else 512
SAMPLES = int(ARGV[3]) if len(ARGV) > 3 else 16
GEO = {"MESH", "CURVE", "SURFACE", "FONT", "META"}
SIM_MODS = {"CLOTH", "SOFT_BODY", "FLUID", "PARTICLE_SYSTEM", "DYNAMIC_PAINT"}


CAM_PLAN = []      # 11-25: 模型自己的切镜标记 [(帧号, 相机物体名)], 清掉标记前先记下


def prep_scene(sc):
    CAM_PLAN[:] = sorted((mk.frame, mk.camera.name) for mk in sc.timeline_markers
                         if mk.camera is not None and mk.camera.type == "CAMERA")
    for mk in list(sc.timeline_markers):
        mk.camera = None
    sc.timeline_markers.clear()
    for vl in sc.view_layers:
        def _en(lc):
            lc.exclude = False
            if lc.collection:
                lc.collection.hide_viewport = False
            for ch in lc.children:
                _en(ch)
        _en(vl.layer_collection)
    for ob in sc.objects:
        ob.hide_viewport = False
        ob.hide_set(False)
        if ob.type == "GREASEPENCIL":
            ob.hide_render = True
    r = sc.render
    engine_pick.apply(sc, SAMPLES, 60)
    r.compositor_device = "CPU"
    r.resolution_x = r.resolution_y = RES
    r.resolution_percentage = 100
    r.film_transparent = False
    # Blender 5: 场景输出若是视频(FFMPEG), file_format 只接受视频格式, 先切回 IMAGE
    if hasattr(r.image_settings, "media_type"):
        r.image_settings.media_type = "IMAGE"
    r.image_settings.file_format = "PNG"
    r.image_settings.color_mode = "RGB"


def shot_camera(sc, f, default):
    """第 f 帧该用的相机, 与 Blender 切镜同口径: 取帧号 <= f 的最后一个标记; f 在所有标记之前则取最早的标记。
    以前 prep_scene 清掉标记后整段只用一台相机, 模型自己的切镜(第二机位拍特写/换景别)在接触表里全丢,
    窗内动作恰好只在第二机位里看得见的检查被判 0, 镜头叙事反而吃亏(astra q01311/q06129)。"""
    if not CAM_PLAN:
        return default
    name = CAM_PLAN[0][1]
    for fr, n in CAM_PLAN:
        if fr > f:
            break
        name = n
    ob = sc.objects.get(name)
    return ob if ob is not None else default


def point_at(obj, target):
    obj.rotation_euler = (obj.location - target).to_track_quat("Z", "Y").to_euler()


def neutral_lights(sc, center, radius):
    world = bpy.data.worlds.new("EVAL_WORLD")
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs[0].default_value = (0.05, 0.05, 0.05, 1)
        bg.inputs[1].default_value = 1.0
    sc.world = world
    for name, energy, dv in (("Key", 3.0, Vector((1, -1, 1))), ("Fill", 1.2, Vector((-1, -0.5, 0.5))),
                             ("Rim", 2.0, Vector((0, 1, 1)))):
        ld = bpy.data.lights.new(name, "SUN")
        ld.energy = energy
        lo = bpy.data.objects.new(name, ld)
        sc.collection.objects.link(lo)
        lo.location = center + dv.normalized() * radius * 4
        point_at(lo, center)
    for ob in sc.objects:
        if ob.type == "LIGHT" and ob.name not in ("Key", "Fill", "Rim"):
            ob.hide_render = True


def snapshot(dg):
    """每个几何物体评估后包围盒中心(世界系) + 全体包围盒。"""
    cs, mn, mx = {}, None, None
    for ob in bpy.context.scene.objects:
        if ob.type not in GEO or ob.hide_render:
            continue
        ev = ob.evaluated_get(dg)
        pts = np.array([list(ev.matrix_world @ Vector(c)) for c in ev.bound_box])
        if not np.all(np.isfinite(pts)):
            continue
        cs[ob.name] = pts.mean(0)
        mn = pts.min(0) if mn is None else np.minimum(mn, pts.min(0))
        mx = pts.max(0) if mx is None else np.maximum(mx, pts.max(0))
    for n, (lo, hi) in AX.instancer_boxes(bpy.context.scene, dg).items():     # 11-25: 集合实例也算几何物体
        cs[n] = (lo + hi) / 2
        mn = lo if mn is None else np.minimum(mn, lo)
        mx = hi if mx is None else np.maximum(mx, hi)
    return cs, mn, mx


def read_rgb(path):
    """PNG -> float32 (H,W,3), 自上而下; Non-Color 读取以拿到原始像素值。"""
    img = bpy.data.images.load(path)
    img.colorspace_settings.name = "Non-Color"
    w, h = img.size
    a = np.empty(w * h * 4, dtype=np.float32)
    img.pixels.foreach_get(a)
    bpy.data.images.remove(img)
    return a.reshape(h, w, 4)[::-1, :, :3].copy()


def write_sheet(tiles, path, cols=4):
    rows = (len(tiles) + cols - 1) // cols
    h, w, _ = tiles[0].shape
    sheet = np.zeros((rows * h, cols * w, 3), dtype=np.float32)
    for i, t in enumerate(tiles):
        r, c = divmod(i, cols)
        sheet[r * h:(r + 1) * h, c * w:(c + 1) * w] = t
        sheet[r * h:(r + 1) * h, c * w:c * w + 2] = 1.0         # 格间白线, 便于数格子
        sheet[r * h:r * h + 2, c * w:(c + 1) * w] = 1.0
    out = np.ones((rows * h, cols * w, 4), dtype=np.float32)
    out[..., :3] = sheet[::-1]
    im = bpy.data.images.new("sheet", cols * w, rows * h, alpha=False)
    im.colorspace_settings.name = "Non-Color"
    im.pixels.foreach_set(out.ravel())
    im.filepath_raw = path
    im.file_format = "PNG"
    im.save()
    bpy.data.images.remove(im)


def temporal_metrics(frames, cuts=()):
    """frames: [(H,W,3)] 时间序。降到 96x96 后算相邻帧平均绝对差等确定性指标。
    cuts: 切镜后第一格的格号; 跨切镜的那一步不是画面突变, 不进 max_step/jump_ratio/median。"""
    k = frames[0].shape[0] // 96 or 1
    small = [f[:96 * k, :96 * k].reshape(96, k, 96, k, 3).mean((1, 3)) for f in frames]
    d = np.array([float(np.abs(small[i + 1] - small[i]).mean()) for i in range(len(small) - 1)])
    if len(d) == 0:
        return {}
    keep = np.array([i + 1 not in cuts for i in range(len(d))])
    dd = d[keep] if keep.any() else d
    med = float(np.median(dd))
    luma = [float(s.mean()) for s in small]
    # 画面里"偏离本帧中位色"的像素占比: 主体移出镜头/被遮挡时只剩均匀底色, 占比接近 0 (仅看 std 会漏掉带渐变的深色底)
    cover = [float((np.abs(s - np.median(s.reshape(-1, 3), 0)).max(2) > 0.08).mean()) for s in small]
    blank = [i for i, s in enumerate(small) if cover[i] < 0.01 or luma[i] > 0.98 or luma[i] < 0.02]
    return {"motion_energy": round(float(dd.mean()), 5), "static_pair_ratio": round(float((dd < 0.002).mean()), 3),
            "max_step": round(float(dd.max()), 5), "median_step": round(med, 5),
            "jump_ratio": round(float(dd.max() / (med + 1e-4)), 2),
            "loop_gap_ratio": round(float(np.abs(small[-1] - small[0]).mean() / (dd.mean() + 1e-4)), 3),
            "first_last_diff": round(float(np.abs(small[-1] - small[0]).mean()), 5),
            "blank_frames": blank, "cover_series": [round(c, 3) for c in cover], "step_series": [round(float(x), 4) for x in d]}


FL_N, FL_RES, FL_T = 6, 256, 0.12      # 闪烁探测: 动画中段连续 6 帧, 256 px, 亮度阈值


def flicker_pass(sc, out_dir, fs, fe):
    """连续帧闪烁探测(V3.1.4): 在动画中段渲染连续 FL_N 帧, 找"亮度来回跳"的像素。
    z-fighting/重面的特征是同一像素相邻帧 A->B->A 交替, 而真实运动是单调变化(物体经过)。
    alt: |d1|>T 且 |d2|>T 且 d1*d2<0 且 |g[i+2]-g[i]| 小于较大一步的一半。
    flip_ratio = 出现过交替的像素占全图比例; 同时输出红色标注图 anim/flicker.png 供人工复核。"""
    r = sc.render
    r.resolution_x = r.resolution_y = FL_RES
    m0 = max(fs, (fs + fe) // 2 - FL_N // 2)
    frames = [f for f in range(m0, m0 + FL_N) if f <= fe]
    if len(frames) < 4:
        return {"skipped": "too_few_frames"}
    imgs = []
    for f in frames:
        sc.frame_set(f)
        p = os.path.join(out_dir, "fl_%04d.png" % f)
        sc.render.filepath = p
        bpy.ops.render.render(write_still=True)
        imgs.append(read_rgb(p))
        os.remove(p)
    g = [x.mean(2) for x in imgs]
    alt = np.zeros(g[0].shape, dtype=bool)
    for i in range(len(g) - 2):
        d1, d2 = g[i + 1] - g[i], g[i + 2] - g[i + 1]
        big = np.maximum(np.abs(d1), np.abs(d2))
        alt |= (np.abs(d1) > FL_T) & (np.abs(d2) > FL_T) & (d1 * d2 < 0) & (np.abs(g[i + 2] - g[i]) < 0.5 * big)
    ratio = float(alt.mean())
    vis = imgs[len(imgs) // 2].copy()
    vis[alt] = (1.0, 0.0, 0.0)
    write_sheet([vis], os.path.join(out_dir, "flicker.png"), cols=1)
    level = "strong" if ratio >= 0.01 else "mild" if ratio >= 0.002 else "none"
    return {"frames": frames, "res": FL_RES, "flip_ratio": round(ratio, 5), "level": level}


def _render(path):
    bpy.context.scene.render.filepath = path
    try:
        bpy.ops.render.render(write_still=True)
        return True
    except Exception as e:
        print("ANIM_FRAME_FAIL", os.path.basename(path), str(e)[:80])
        return False


def main():
    sc = bpy.context.scene
    prep_scene(sc)
    fs, fe = sc.frame_start, sc.frame_end
    out_dir = os.path.join(CASE, "anim")
    os.makedirs(out_dir, exist_ok=True)
    for f in os.listdir(out_dir):
        os.remove(os.path.join(out_dir, f))
    meta = {"frame_start": fs, "frame_end": fe, "fps": sc.render.fps, "frames": [], "res": RES, "samples": SAMPLES}
    if fe - fs < 1:
        meta["static_scene"] = True                     # 单帧场景: 不渲染, 判官侧按"无时间内容"处理
        json.dump(meta, open(os.path.join(CASE, "anim.json"), "w"), indent=1)
        print("ANIM_OK n=0 static_scene")
        return
    picks = sorted(set(int(round(x)) for x in np.linspace(fs, fe, NF)))
    meta["sample_frames"] = picks
    seq = sc.rigidbody_world is not None or any(m.type in SIM_MODS for o in sc.objects for m in o.modifiers)
    meta["sequential_sim"] = seq
    walk = list(range(fs, fe + 1)) if seq else picks
    # V3.1.7: 演员分组 + 稠密几何帧(逐帧, 最多 480 帧), 在第一遍顺带记录
    actors, chars = AX.actor_map(sc), AX.char_armatures(sc)
    nfr = fe - fs + 1
    dense = set(range(fs, fe + 1)) if nfr <= AX.DENSE_MAX else \
        set(int(round(x)) for x in np.linspace(fs, fe, AX.DENSE_MAX))
    walk1 = list(range(fs, fe + 1)) if seq else sorted(set(picks) | dense)
    aser, series, bxs = {}, {}, {}
    # 第一遍: 顺序走帧(物理缓存), 采样帧上记录各物体位置与全体包围盒
    snaps, umn, umx = {}, None, None
    t_pass1, dense_on = time.time(), True
    for f in walk1:
        if not seq and f not in picks and not dense_on:
            continue                                    # 稠密扫描超时: 只剩采样帧
        sc.frame_set(f)
        if f not in picks and (f not in dense or not dense_on):
            continue
        dg = bpy.context.evaluated_depsgraph_get()
        bx = AX.boxes(sc, dg)
        ab = AX.actor_boxes(bx, actors)
        if f in dense and dense_on:
            for a, (lo, hi) in ab.items():
                series.setdefault("actor:" + a, []).append((f, (lo + hi) / 2))
            for k, p in AX.bone_heads(sc, chars).items():
                series.setdefault("bone:" + k, []).append((f, p))
            if time.time() - t_pass1 > DENSE_BUDGET:
                dense_on = False
                meta["dense_budget_hit_at"] = f
        if f in picks:
            cs, mn, mx = snapshot(dg)
            snaps[f] = cs
            bxs[f] = bx
            for a, b in ab.items():
                aser.setdefault(a, {})[f] = b
            if mn is not None:
                umn = mn if umn is None else np.minimum(umn, mn)
                umx = mx if umx is None else np.maximum(umx, mx)
    if umn is None:
        meta["error"] = "no_geometry"
        json.dump(meta, open(os.path.join(CASE, "anim.json"), "w"), indent=1)
        print("ANIM_OK n=0 no_geometry")
        return
    D = float(np.linalg.norm(umx - umn)) or 1.0
    center = Vector(((umn + umx) / 2).tolist())
    # 2026-11-23: 天空球/远景地面(ernie-flash q01167 Sky_Dome 10km)把 D 撑到几公里, 0.001×D 的尺寸下限连 4m 的车库门都滤掉,
    # 运动演员/主体/特写全空。运动相关门槛改用 Dm: 去掉对角线 > 10×P90 的单个物体后的总包围盒对角线(渲染取景仍用 D)。
    Dm = D
    b0 = bxs[picks[0]]
    dg_ = {n: float(np.linalg.norm(hi - lo)) for n, (lo, hi) in b0.items()}
    if len(dg_) >= 5:
        lim = 10.0 * max(float(np.percentile(list(dg_.values()), 90)), 1e-6)
        keep = [n for n, v in dg_.items() if v <= lim]
        if keep and len(keep) < len(dg_):
            lo_ = np.min([bxs[f][n][0] for f in picks for n in keep if n in bxs[f]], 0)
            hi_ = np.max([bxs[f][n][1] for f in picks for n in keep if n in bxs[f]], 0)
            Dm = min(D, float(np.linalg.norm(hi_ - lo_)) or D)
    meta["D"], meta["D_motion"] = round(D, 3), round(Dm, 3)
    names = set(snaps[picks[0]])
    disp = {n: max(float(np.linalg.norm(snaps[f][n] - snaps[picks[0]][n])) for f in picks if n in snaps[f])
            for n in names}
    meta["objects_moving"] = sum(1 for v in disp.values() if v > 0.01 * Dm)
    meta["max_object_disp_frac"] = round(max(disp.values() or [0]) / Dm, 4)
    # V3.1.7: 运动演员(位移或形变 ≥ 自身尺寸 2%; 尺寸下限只取 D 的 0.1%, 因为超大地面会把 D 撑到几百米) / 主体 / 稠密几何的瞬移与抽搐
    asize, mscore = {}, {}
    for a, fr in aser.items():
        ks = sorted(fr)
        C = np.array([(fr[k][0] + fr[k][1]) / 2 for k in ks])
        E = np.array([fr[k][1] - fr[k][0] for k in ks])
        asize[a] = float(np.linalg.norm(E, axis=1).max())
        mv = float(np.linalg.norm(C - C[0], axis=1).max()) + 0.5 * float(np.abs(E - E[0]).max())
        if asize[a] >= 0.001 * Dm and mv >= 0.02 * asize[a]:
            mscore[a] = mv / Dm
    moving = sorted(mscore, key=lambda a: -mscore[a])[:6]
    meta["moving_actors"] = moving
    subj, sinfo = AX.pick_subject(aser, Dm, chars, actors)
    sizes = {"actor:" + a: s for a, s in asize.items() if s >= 0.001 * Dm}
    for an in chars:
        a_ = sc.objects.get(an)
        if a_ is not None and AX.actor_root(a_) in asize:
            for k in series:
                if k.startswith("bone:%s:" % an):
                    sizes[k] = asize[AX.actor_root(a_)]
    try:
        meta["dense"] = AX.jump_scan({k: v for k, v in series.items() if k in sizes}, sizes)
        meta["dense"]["n_frames"] = len(dense)
    except Exception as e:
        meta["dense"] = {"error": repr(e)[:120]}
    cam = sc.camera if (sc.camera and not sc.camera.hide_render) else None
    meta["camera_fallback"] = cam is None
    neutral_lights(sc, center, D / 2)
    if cam is None:
        cd = bpy.data.cameras.new("ANIM_CAM")
        cd.lens = 50
        cam = bpy.data.objects.new("ANIM_CAM", cd)
        sc.collection.objects.link(cam)
        tanh = math.tan(2 * math.atan(cd.sensor_width / (2 * cd.lens)) / 2)
        a, el = math.radians(45), math.radians(25)
        dist = 0.5 * D / tanh * 1.25
        cam.location = center + Vector((math.cos(el) * math.cos(a), math.cos(el) * math.sin(a), math.sin(el))) * dist
        point_at(cam, center)
        cd.clip_start, cd.clip_end = dist * 0.02, dist * 10 + D * 2
        sc.camera = cam
    # 第二遍: 渲染采样帧(物理已有缓存; 仍按顺序走保证状态一致); V3.1.7 同时逐帧查运动演员之间的穿模
    tiles, hits, t_clip, n_clip = [], [], 0.0, 0
    if CAM_PLAN:
        meta["camera_markers"] = [{"frame": fr, "camera": n} for fr, n in CAM_PLAN]
    for f in (walk if seq else picks):
        sc.frame_set(f)
        if f not in picks:
            continue
        sc.camera = shot_camera(sc, f, cam)
        if moving and f in bxs and t_clip < CLIP_BUDGET:
            t0 = time.time()
            try:
                hits += AX.motion_clip_frame(sc, bpy.context.evaluated_depsgraph_get(), f, actors, moving, bxs[f])
                n_clip += 1
            except Exception as e:
                meta.setdefault("motion_clip_errors", []).append(repr(e)[:100])
            t_clip += time.time() - t0
        p = os.path.join(out_dir, "f%02d_%04d.png" % (len(tiles), f))
        sc.render.filepath = p
        try:
            bpy.ops.render.render(write_still=True)
        except Exception as e:
            print("ANIM_FRAME_FAIL", f, str(e)[:80])
            continue
        tiles.append(read_rgb(p))
        meta["frames"].append({"idx": len(tiles) - 1, "frame": f, "file": os.path.basename(p), "camera": sc.camera.name})
    sc.camera = cam                                     # 后续跟拍/特写/亮度扫描仍以主相机为准
    cuts = [m["idx"] for i, m in enumerate(meta["frames"]) if i and m["camera"] != meta["frames"][i - 1]["camera"]]
    if cuts:
        meta["shot_cuts"] = [{"idx": i, "frame": meta["frames"][i]["frame"], "camera": meta["frames"][i]["camera"]}
                             for i in cuts]
    if tiles:
        try:
            meta["flicker"] = flicker_pass(sc, out_dir, fs, fe)
        except Exception as e:
            meta["flicker"] = {"error": repr(e)[:120]}
        meta["metrics"] = temporal_metrics(tiles, set(cuts))
        for s in range(0, len(tiles), 12):
            write_sheet(tiles[s:s + 12], os.path.join(out_dir, "sheet_%d.png" % (s // 12)))
        meta["sheets"] = [{"file": "sheet_%d.png" % (s // 12), "frames": [m["frame"] for m in meta["frames"][s:s + 12]]}
                          for s in range(0, len(tiles), 12)]
        # B3_DENSIFY: targeted local densification. Each [a,b] window is resampled with NF frames
        # into its own contact sheet, so a check whose action window was too sparse can be re-judged
        # on denser evidence. Off unless the env var is set (used by an anim recheck driver).
        dens = os.environ.get("B3_DENSIFY")
        if dens:
            try:
                windows = json.loads(dens)
            except Exception as e:
                windows = []
                meta["densify_error"] = repr(e)[:120]
            meta["densified"] = []
            r0 = sc.render
            r0.resolution_x = r0.resolution_y = RES
            for wi, win in enumerate(windows[:4]):
                a, b = int(win[0]), int(win[1])
                a, b = max(fs, min(a, b)), min(fe, max(a, b))
                if b <= a:
                    continue
                fr = sorted(set(int(round(x)) for x in np.linspace(a, b, NF)))
                dtiles, got = [], []
                for f in fr:
                    if seq:
                        sc.frame_set(max(fs, f - 1))
                    sc.frame_set(f)
                    sc.camera = shot_camera(sc, f, cam)
                    p = os.path.join(out_dir, "d%d_%02d_%04d.png" % (wi, len(dtiles), f))
                    if not _render(p):
                        continue
                    dtiles.append(read_rgb(p))
                    got.append(f)
                if len(dtiles) < 2:
                    continue
                fn = "sheet_d%d.png" % wi
                write_sheet(dtiles, os.path.join(out_dir, fn))
                meta["densified"].append({"file": fn, "window": [a, b], "frames": got})
            sc.camera = cam
        scale = float(sc.unit_settings.scale_length) or 1.0
        meta["motion_clip"] = AX.summarize_clip(hits, n_clip, scale) if moving else {"level": "none", "frames_checked": 0,
                                                                                   "pairs": [], "note": "no_moving_actor"}
        if sinfo is not None:
            try:
                meta["subject"] = AX.subject_pass(sc, sinfo, walk if seq else picks, out_dir, RES, _render,
                                                  read_rgb, write_sheet, point_at)
            except Exception as e:
                meta["subject"] = {"error": repr(e)[:160]}
        if not os.environ.get("B3_NO_DETAIL"):
            try:
                t0 = time.time()
                grp = AX.detail_groups(bxs, picks, actors, Dm)
                meta["detail"] = AX.detail_pass(sc, grp, picks, walk if seq else picks, out_dir, RES, _render,
                                                read_rgb, write_sheet, point_at, Dm) if grp else {"sheets": []}
                meta["detail"]["sec"] = round(time.time() - t0, 1)
            except Exception as e:
                meta["detail"] = {"error": repr(e)[:160]}
        if sinfo is not None and sinfo.get("is_character"):
            try:
                meta["gait"] = gait.analyze(sc, sinfo, chars, actors, sorted(dense), sc.render.fps)
            except Exception as e:
                meta["gait"] = {"error": repr(e)[:160]}
        try:
            meta["dense_luma"] = AX.dense_luma(sc, cam, fs, fe, seq, out_dir, _render, read_rgb)
        except Exception as e:
            meta["dense_luma"] = {"error": repr(e)[:120]}
    json.dump(meta, open(os.path.join(CASE, "anim.json"), "w"), indent=1)
    print("ANIM_OK n=%d seq=%s" % (len(tiles), seq))


main()
