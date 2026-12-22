"""遮挡感知特写(V3.1.4): 对"脚本检查按名字命中的部件"单独渲染, 供图像端复核用。

背景: 4 视角总览图里, 长裙挡住鞋、外壳盖住内件时, VLM 会判"没有该部件", 但规则检查在 .blend 里
明明找到了名字对得上且体量足够的对象。本脚本把命中的对象单独拎出来(其余几何全部隐藏), 从 3 个角度
(45°/225° 平视 + 135° 俯视)渲染, 不受遮挡。判官只据此核对"部件在不在、形不形", 不核对位置关系。

用法: blender --background <blend> --python occlusion_views.py -- <out_dir> <groups.json> [res=384] [samples=16]
  groups.json: [{"gid": "shoe_obj", "pattern": "shoe|heel|pump|footwear"}, ...]
产物: <out_dir>/<gid>_<k>.png 与 <out_dir>/index.json
  [{gid, pattern, n_objs, names[<=8], faces, diag_frac, files[]}], 只含"体量足够"的组。
体量门槛: 命中的可见网格合计 >= 12 个三角面, 且包围盒对角线 >= 场景(可见网格)对角线的 1.5%。
命中对象占全部可见网格 >= 90% 的组不渲(隔离后与总览图无差别)。
"""
import bpy, sys, os, re, json, math
from mathutils import Vector
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import engine_pick

ARGV = sys.argv[sys.argv.index("--") + 1:]
OUT, GJ = ARGV[0], ARGV[1]
RES = int(ARGV[2]) if len(ARGV) > 2 else 384
SAMPLES = int(ARGV[3]) if len(ARGV) > 3 else 16
MAX_GROUPS, MIN_FACES, MIN_DIAG = 8, 12, 0.015
VIEWS = ((45, 20), (225, 20), (135, 55))


BG_RX = re.compile(r"floor|ground|backdrop|cyclo|studio_?bg|background|wall|plane_?bg|base_?plane|stage|platform", re.I)


def is_bg(ob, dg):
    """地面/背景板不进场景对角线, 否则大地台会把部件占比压得很小。"""
    if BG_RX.search(ob.name):
        return True
    lo, hi = bbox([ob], dg)
    d = sorted([hi.x - lo.x, hi.y - lo.y, hi.z - lo.z])
    return d[2] > 1.0 and d[0] / max(d[2], 1e-6) < 0.03


def visible(ob):
    try:
        if ob.hide_render or ob.hide_viewport or not ob.visible_get():
            return False
        return not any(c.hide_render or c.hide_viewport for c in ob.users_collection)
    except Exception:
        return False


def bbox(obs, dg):
    pts = []
    for ob in obs:
        ev = ob.evaluated_get(dg)
        pts += [ev.matrix_world @ Vector(c) for c in ev.bound_box]
    pts = [p for p in pts if all(math.isfinite(v) for v in p)] or [Vector((0, 0, 0))]   # 11-22: NaN 网格(q06219)不进包围盒
    lo = Vector((min(p.x for p in pts), min(p.y for p in pts), min(p.z for p in pts)))
    hi = Vector((max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts)))
    return lo, hi


def faces_of(ob, dg):
    try:
        return len(ob.evaluated_get(dg).data.polygons)
    except Exception:
        return 0


def setup_render(sc):
    r = sc.render
    engine_pick.apply(sc, SAMPLES, 40)
    r.resolution_x = r.resolution_y = RES
    r.resolution_percentage = 100
    r.film_transparent = False
    if hasattr(r.image_settings, "media_type"):
        r.image_settings.media_type = "IMAGE"
    r.image_settings.file_format = "PNG"
    r.image_settings.color_mode = "RGB"


def lights(sc):
    w = bpy.data.worlds.new("OCC_WORLD")
    w.use_nodes = True
    bg = w.node_tree.nodes.get("Background")
    if bg:
        bg.inputs[0].default_value = (0.35, 0.35, 0.35, 1)
        bg.inputs[1].default_value = 1.0
    sc.world = w
    for ob in sc.objects:
        if ob.type == "LIGHT":
            ob.hide_render = True
    out = []
    for name, e, d in (("OKey", 3.0, (1, -1, 1)), ("OFill", 1.5, (-1, -0.5, 0.6)), ("ORim", 2.0, (0, 1, 1))):
        ld = bpy.data.lights.new(name, "SUN")
        ld.energy = e
        lo = bpy.data.objects.new(name, ld)
        sc.collection.objects.link(lo)
        lo.rotation_euler = (-Vector(d)).to_track_quat("-Z", "Y").to_euler()
        out.append(lo)


def main():
    os.makedirs(OUT, exist_ok=True)
    groups = json.load(open(GJ))
    sc = bpy.context.scene
    dg = bpy.context.evaluated_depsgraph_get()
    meshes = [o for o in sc.objects if o.type == "MESH" and visible(o)]
    if not meshes:
        json.dump([], open(os.path.join(OUT, "index.json"), "w"))
        return
    core = [o for o in meshes if not is_bg(o, dg)] or meshes
    slo, shi = bbox(core, dg)
    sdiag = (shi - slo).length or 1.0
    picked = []
    for g in groups:
        try:
            rx = re.compile(g["pattern"], re.I)
        except re.error:
            continue
        hit = [o for o in meshes if rx.search(o.name)]
        if not hit or len(hit) >= 0.9 * len(meshes):
            continue
        fc = sum(faces_of(o, dg) for o in hit)
        lo, hi = bbox(hit, dg)
        frac = (hi - lo).length / sdiag
        if fc < MIN_FACES or frac < MIN_DIAG:
            continue
        picked.append((g, hit, fc, frac, lo, hi))
        if len(picked) >= MAX_GROUPS:
            break
    index = []
    if picked:
        setup_render(sc)
        lights(sc)
        cd = bpy.data.cameras.new("OCC_CAM")
        cd.lens = 50
        cam = bpy.data.objects.new("OCC_CAM", cd)
        sc.collection.objects.link(cam)
        sc.camera = cam
        tanh = math.tan(2 * math.atan(cd.sensor_width / (2 * cd.lens)) / 2)
    for g, hit, fc, frac, lo, hi in picked:
        keep = set(o.name for o in hit)
        for o in sc.objects:
            if o.type in {"MESH", "CURVE", "SURFACE", "FONT", "META"}:
                o.hide_render = o.name not in keep
        center, D = (lo + hi) / 2, max((hi - lo).length, 1e-3)
        dist = 0.5 * D / tanh * 1.3
        cd.clip_start, cd.clip_end = dist * 0.02, dist * 10 + D
        files = []
        for k, (az, el) in enumerate(VIEWS):
            a, e = math.radians(az), math.radians(el)
            cam.location = center + Vector((math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e))) * dist
            cam.rotation_euler = (cam.location - center).to_track_quat("Z", "Y").to_euler()
            p = os.path.join(OUT, "%s_%d.png" % (re.sub(r"\W+", "_", g["gid"]), k))
            sc.render.filepath = p
            try:
                bpy.ops.render.render(write_still=True)
                files.append(os.path.basename(p))
            except Exception as ex:
                print("OCC_FAIL", g["gid"], k, str(ex)[:80])
        if files:
            index.append({"gid": g["gid"], "pattern": g["pattern"], "n_objs": len(hit),
                          "names": sorted(keep)[:8], "faces": fc, "diag_frac": round(frac, 3), "files": files})
    json.dump(index, open(os.path.join(OUT, "index.json"), "w"), ensure_ascii=False, indent=1)
    print("OCC_DONE groups=%d/%d" % (len(index), len(groups)))


main()
