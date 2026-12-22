# -*- coding: utf-8 -*-
"""V3.1.7 灯光实测 + 用模型自己的灯光渲帧 (在 Blender 里跑)。判定在 light_check.py。
用法: blender -b model_orig.blend --python light_probe.py -- <case_dir> [N=24] [res=384] [samples=16]
写 <case>/light.json 与 <case>/light/{f*.png, sheet_*.png}。
  - 采样帧与 render_anim_frames 相同(帧范围内均匀 24 帧), 格号与 anim.json 对得上; 有物理/布料/粒子时顺序走每一帧
  - 实测(逐采样帧读 .blend 求值后的值): 每盏灯的功率(energy x 颜色亮度, 隐藏或缩放到 0 记 0)与颜色;
    世界节点、带动画的材质节点上未连线的数值/颜色输入; 带动画物体的渲染可见性。只报在采样帧间有变化的量
  - 渲帧: 不换评测三点光, 保留模型自己的灯、世界、色彩管理和相机(没有相机才补一个, 与动画帧同口径); Cycles 低采样 + 降噪
  - 画面亮度: 每帧整体平均亮度 + 4x4 分区亮度, 报变化最大的 3 个分区
"""
import json, math, os, sys, time
import bpy
import numpy as np
from mathutils import Vector

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import engine_pick  # noqa: E402
import anim_extra as AX  # noqa: E402

ARGV = sys.argv[sys.argv.index("--") + 1:]
CASE = ARGV[0]
NF = int(ARGV[1]) if len(ARGV) > 1 else 24
RES = int(ARGV[2]) if len(ARGV) > 2 else 384
SAMPLES = int(ARGV[3]) if len(ARGV) > 3 else 16
SIM_MODS = {"CLOTH", "SOFT_BODY", "FLUID", "PARTICLE_SYSTEM", "DYNAMIC_PAINT"}
CAP = 30


def prep(sc):
    """与 render_anim_frames.prep_scene 同(放出视口隐藏的集合, 去掉相机标记), 但不动灯光。"""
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
    eng = engine_pick.apply(sc, SAMPLES, 15)
    if eng == "CYCLES":
        sc.cycles.use_denoising = True
    r.compositor_device = "CPU"
    r.resolution_x = r.resolution_y = RES
    r.resolution_percentage = 100
    r.film_transparent = False
    if hasattr(r.image_settings, "media_type"):
        r.image_settings.media_type = "IMAGE"
    r.image_settings.file_format = "PNG"
    r.image_settings.color_mode = "RGB"
    return eng


def read_rgb(path):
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
        sheet[r * h:(r + 1) * h, c * w:c * w + 2] = 1.0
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


def lum(c):
    return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]


def shown(ob, chid):
    if ob.hide_render or ob.name in chid:
        return False
    return abs(ob.matrix_world.to_3x3().determinant()) > 1e-12


def animated(idb):
    ad = getattr(idb, "animation_data", None)
    return ad is not None and (ad.action is not None or len(ad.drivers) > 0)


SKY = ("sun_elevation", "sun_rotation", "sun_intensity", "sun_size", "altitude", "air_density", "aerosol_density",
       "ozone_density")


def tree_chans(nt, pre):
    """节点树里未连线的数值/颜色输入 (+ 天空贴图的太阳参数) -> [(key, getter)]。"""
    out = []
    for n in nt.nodes:
        for s in n.inputs:
            if s.is_linked or s.type not in ("VALUE", "RGBA"):
                continue
            k = "%s/%s.%s" % (pre, n.name, s.identifier)
            if s.type == "VALUE":
                out.append((k, lambda s=s: (float(s.default_value),)))
            else:
                out.append((k, lambda s=s: tuple(float(x) for x in s.default_value[:3])))
        if n.type == "TEX_SKY":
            for a in SKY:
                if hasattr(n, a):
                    out.append(("%s/%s.%s" % (pre, n.name, a), lambda n=n, a=a: (float(getattr(n, a)),)))
    return out


def emissive(m):
    nt = m.node_tree if m.use_nodes else None
    if nt is None:
        return False
    for n in nt.nodes:
        if n.type == "EMISSION":
            s = n.inputs["Strength"]
            if s.is_linked or s.default_value > 0:
                return True
        if n.type == "BSDF_PRINCIPLED" and "Emission Strength" in n.inputs:
            s, c = n.inputs["Emission Strength"], n.inputs["Emission Color"]
            if (s.is_linked or s.default_value > 0) and (c.is_linked or lum(c.default_value) > 0):
                return True
    return False


def fallback_cam(sc, walk, picks):
    """没有场景相机: 与 render_anim_frames 同口径补一个 45°/25° 的相机, 框住各采样帧几何的总包围盒。"""
    mn = mx = None
    for f in walk:
        sc.frame_set(f)
        if f not in picks:
            continue
        for lo, hi in AX.boxes(sc, bpy.context.evaluated_depsgraph_get()).values():
            mn = lo if mn is None else np.minimum(mn, lo)
            mx = hi if mx is None else np.maximum(mx, hi)
    if mn is None:
        return None
    D = float(np.linalg.norm(mx - mn)) or 1.0
    center = Vector(((mn + mx) / 2).tolist())
    cd = bpy.data.cameras.new("LIGHT_CAM")
    cd.lens = 50
    cam = bpy.data.objects.new("LIGHT_CAM", cd)
    sc.collection.objects.link(cam)
    tanh = math.tan(2 * math.atan(cd.sensor_width / (2 * cd.lens)) / 2)
    a, el = math.radians(45), math.radians(25)
    dist = 0.5 * D / tanh * 1.25
    cam.location = center + Vector((math.cos(el) * math.cos(a), math.cos(el) * math.sin(a), math.sin(el))) * dist
    cam.rotation_euler = (cam.location - center).to_track_quat("Z", "Y").to_euler()
    cd.clip_start, cd.clip_end = dist * 0.02, dist * 10 + D * 2
    sc.camera = cam
    return cam


def rnd(x):
    return float("%.3g" % x)


def varying(vals):
    """采样帧间有变化的通道, 按相对变化幅度降序。"""
    out = []
    for k, ser in vals.items():
        if len(ser) < 2:
            continue
        A = np.array(ser, dtype=float)
        rng = A.max(0) - A.min(0)
        rel = float((rng / np.maximum(np.abs(A).max(0), 1e-3)).max())
        if rel < 0.02 or float(rng.max()) < 1e-4:
            continue
        main_ = A[:, 0] if A.shape[1] in (1, 4) else A @ np.array([0.2126, 0.7152, 0.0722])
        d = {"key": k, "rel": round(rel, 3), "series": [rnd(x) for x in main_]}
        if A.shape[1] == 4 and float(rng[1:].max()) > 1e-3:
            d["color_first"], d["color_last"] = [rnd(x) for x in A[0, 1:]], [rnd(x) for x in A[-1, 1:]]
        if A.shape[1] == 3:
            d["rgb_first"], d["rgb_last"] = [rnd(x) for x in A[0]], [rnd(x) for x in A[-1]]
        out.append(d)
    out.sort(key=lambda d: -d["rel"])
    return out


def coll_hidden(sc):
    hid = {}
    def walk(c, h):
        h = h or c.hide_render
        for o in c.objects:
            hid[o.name] = hid.get(o.name, True) and h
        for ch in c.children:
            walk(ch, h)
    walk(sc.collection, False)
    return {n for n, h in hid.items() if h}


def main():
    t0 = time.time()
    sc = bpy.context.scene
    eng = prep(sc)
    fs, fe = sc.frame_start, sc.frame_end
    odir = os.path.join(CASE, "light")
    os.makedirs(odir, exist_ok=True)
    for f in os.listdir(odir):
        os.remove(os.path.join(odir, f))
    res = {"frame_start": fs, "frame_end": fe, "fps": sc.render.fps, "engine": eng, "res": RES, "samples": SAMPLES,
           "view_transform": sc.view_settings.view_transform, "exposure": sc.view_settings.exposure, "frames": []}

    def done(**kw):
        res.update(kw)
        res["seconds"] = round(time.time() - t0, 1)
        json.dump(res, open(os.path.join(CASE, "light.json"), "w"), ensure_ascii=False, indent=1)
        print("LIGHT_OK frames=%d chans=%d %.1fs" % (len(res["frames"]), len(res.get("channels") or []), res["seconds"]))

    if fe - fs < 1:
        return done(static_scene=True)
    picks = sorted(set(int(round(x)) for x in np.linspace(fs, fe, NF)))
    seq = sc.rigidbody_world is not None or any(m.type in SIM_MODS for o in sc.objects for m in o.modifiers)
    walk = list(range(fs, fe + 1)) if seq else picks
    chid = coll_hidden(sc)
    geo = [o for o in sc.objects if o.type in AX.GEO and o.name not in chid]
    lights = [o for o in sc.objects if o.type == "LIGHT"]
    chans = [("light:" + o.name, lambda o=o: (float(o.data.energy) * shown(o, chid),) + tuple(o.data.color))
             for o in lights]
    if sc.world is not None and sc.world.node_tree is not None:
        chans += tree_chans(sc.world.node_tree, "world:" + sc.world.name)
    mats = {s.material for o in geo for s in o.material_slots if s.material}
    emis = sorted(m.name for m in mats if emissive(m))
    for m in mats:
        if m.use_nodes and m.node_tree is not None and (animated(m.node_tree) or animated(m)):
            chans += tree_chans(m.node_tree, "mat:" + m.name)
    mat_of = {o.name: [s.material.name for s in o.material_slots if s.material] for o in geo}
    cam = sc.camera if (sc.camera is not None and not sc.camera.hide_render) else None
    res.update(picks=picks, seq=seq, camera_fallback=cam is None, n_lights=len(lights), n_geo=len(geo),
               emissive_materials=emis[:CAP], n_emissive=len(emis))
    if cam is None and fallback_cam(sc, walk, picks) is None:
        return done(error="no_geometry")
    vals = {k: [] for k, _ in chans}
    vis = {o.name: [] for o in geo}
    tiles, t_r = [], 0.0
    for f in walk:
        sc.frame_set(f)
        if f not in picks:
            continue
        for k, g in chans:
            vals[k].append(g())
        for o in geo:
            vis[o.name].append(shown(o, chid))
        if t_r > 900:
            res["render_budget_hit"] = True
            continue
        p = os.path.join(odir, "f%02d_%04d.png" % (len(tiles), f))
        sc.render.filepath = p
        t1 = time.time()
        try:
            bpy.ops.render.render(write_still=True)
            tiles.append(read_rgb(p))
            res["frames"].append({"idx": len(tiles) - 1, "frame": f, "file": os.path.basename(p)})
        except Exception as e:  # noqa: BLE001
            print("LIGHT_FRAME_FAIL", f, str(e)[:80])
        t_r += time.time() - t1
    res["lights"] = [{"name": o.name, "type": o.data.type, "power0": rnd(vals["light:" + o.name][0][0])}
                     for o in sorted(lights, key=lambda o: -vals["light:" + o.name][0][0])[:12]]
    ch = varying(vals)
    res["channels"], res["n_channels"] = ch[:200], len(ch)
    tog = [(n, v) for n, v in vis.items() if len(set(v)) > 1]
    tog.sort(key=lambda t: not any(m in emis for m in mat_of[t[0]]))
    res["vis_toggles"] = [{"name": n, "emissive": any(m in emis for m in mat_of[n]),
                           "on_cells": [i for i, x in enumerate(v) if x]} for n, v in tog[:200]]
    res["n_vis_toggles"] = len(tog)
    if tiles:
        L = [t @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32) for t in tiles]
        res["luma"] = [round(float(x.mean()), 4) for x in L]
        h, w = L[0].shape
        G = np.array([[[float(x[r * h // 4:(r + 1) * h // 4, c * w // 4:(c + 1) * w // 4].mean()) for c in range(4)]
                       for r in range(4)] for x in L])
        rg = G.max(0) - G.min(0)
        top = sorted(((rg[r, c], r, c) for r in range(4) for c in range(4)), reverse=True)[:3]
        res["luma_regions"] = [{"region": "row %d col %d (4x4 grid, counted from top-left)" % (r + 1, c + 1), "range": round(float(v), 4),
                                "series": [round(float(x), 3) for x in G[:, r, c]]} for v, r, c in top]
        for s in range(0, len(tiles), 12):
            write_sheet(tiles[s:s + 12], os.path.join(odir, "sheet_%d.png" % (s // 12)))
        res["sheets"] = [{"file": "sheet_%d.png" % (s // 12), "frames": [m["frame"] for m in res["frames"][s:s + 12]]}
                         for s in range(0, len(tiles), 12)]
    done()


if __name__ == "__main__":
    main()
