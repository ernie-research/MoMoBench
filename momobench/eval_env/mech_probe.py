"""Mechanism probe (V3.1.7, used by mech_check.py for wheel checks): measures how rigid parts move relative to the object
they sit on, from depsgraph-evaluated vertices, and classifies wheel / hinge / slider / spinner / gear motion.
Run: blender -b scene.blend --python mech_probe.py -- out.json [max_samples]
Per mesh object: PCA shape at the first frame (disc / plate / other), host = largest object whose bbox touches it,
relative rigid transform (Kabsch) of the part in the host's first-frame coordinates at every sampled frame.
"""
import bpy, json, math, re, sys, time
import numpy as np

ROLE = [("wheel", r"wheel|tire|tyre|(?<![a-z])rim(?![a-z])|(?<![a-z])hub|spoke"),
        ("door", r"door|gate|hatch|(?<![a-z])lid|flap|shutter|(?<![a-z])hood|bonnet|trunk|tailgate|chest_top|barrier"), ("drawer", r"drawer|slider|slide"),
        ("spinner", r"fan|propeller|prop\b|prop_|rotor|blade|pulley|turbine|crank|pedal|ferris|windmill|sprocket"),
        ("gear", r"gear|cog|pinion")]
NSUB = 400


def role_of(name):
    n = name.lower()
    for r, p in ROLE:
        if re.search(p, n) and not re.search(r"steering|gearbox|gear_?(shift|selector|lever|stick|knob)|wheel_?(well|arch|house)", n):
            return r
    return None


def kabsch(A, B):
    """rigid R,t with B ~ R A + t; returns R, t, rms."""
    ca, cb = A.mean(0), B.mean(0)
    H = (A - ca).T @ (B - cb)
    U, S, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    D = np.diag([1, 1, d])
    R = Vt.T @ D @ U.T
    t = cb - R @ ca
    rms = float(np.sqrt(((A @ R.T + t - B) ** 2).sum(1).mean()))
    return R, t, rms


def rot_axis_angle(R):
    ang = math.acos(max(-1.0, min(1.0, (np.trace(R) - 1) / 2)))
    ax = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    n = np.linalg.norm(ax)
    if n < 1e-9:
        if ang < 1e-3:
            return np.zeros(3), 0.0
        w, v = np.linalg.eigh((R + R.T) / 2)        # 180 deg: axis = eigvec of eigenvalue 1
        return v[:, int(np.argmax(w))], ang
    return ax / n, ang


def sample_frames(sc, cap):
    f0, f1 = sc.frame_start, sc.frame_end
    n = f1 - f0 + 1
    step = max(1, int(math.ceil(n / cap)))
    return list(range(f0, f1 + 1, step))


def grab(objs, frames):
    """-> {name: array (T, k, 3)} world-space subsampled vertices; objects whose vertex count changes are dropped."""
    sc = bpy.context.scene
    idx, data, bad = {}, {o.name: [] for o in objs}, set()
    for f in frames:
        sc.frame_set(f)
        dg = bpy.context.evaluated_depsgraph_get()
        for o in objs:
            if o.name in bad:
                continue
            e = o.evaluated_get(dg)
            try:
                me = e.to_mesh()
            except Exception:  # noqa: BLE001
                bad.add(o.name)
                continue
            n = len(me.vertices)
            if n < 4:
                e.to_mesh_clear(); bad.add(o.name); continue
            co = np.empty(n * 3, np.float32)
            me.vertices.foreach_get("co", co)
            e.to_mesh_clear()
            co = co.reshape(n, 3).astype(np.float64)
            if o.name not in idx:
                idx[o.name] = (n, np.unique(np.linspace(0, n - 1, min(n, NSUB)).astype(int)))
            if idx[o.name][0] != n:
                bad.add(o.name); continue
            M = np.array(e.matrix_world)
            p = co[idx[o.name][1]] @ M[:3, :3].T + M[:3, 3]
            data[o.name].append(p)
    return {k: np.array(v) for k, v in data.items() if k not in bad and len(v) == len(frames)}


def shape(P):
    c = P.mean(0)
    w, v = np.linalg.eigh(np.cov((P - c).T))
    v = v[:, ::-1]
    proj = (P - c) @ v
    ext = proj.max(0) - proj.min(0)                # e1 >= e2 >= e3 (approximately)
    o = np.argsort(-ext)
    ext, v = ext[o], v[:, o]
    kind = "other"
    if ext[0] > 0 and ext[1] / ext[0] > 0.8 and ext[2] < 0.75 * ext[0]:
        kind = "disc"
    elif ext[1] > 0 and ext[2] < 0.25 * ext[1]:
        kind = "plate"
    return dict(kind=kind, ext=ext, axes=v, center=c)


def bbox(P):
    return P.min(0), P.max(0)


def touches(a, b, pad):
    return bool(np.all(a[0] - pad <= b[1]) and np.all(b[0] - pad <= a[1]))


_RQ = {}


def host_rots(q, Q):
    if q not in _RQ:
        _RQ[q] = [kabsch(Q[0], Q[t])[0] for t in range(len(Q))]
    return _RQ[q]


def drift(P, Q, sp, q=None):
    """part centroid offset measured in the host's own (rotating) frame; mean change / part size."""
    Rq = host_rots(q, Q) if q else [kabsch(Q[0], Q[t])[0] for t in range(len(Q))]
    rel = np.array([Rq[t].T @ (P[t].mean(0) - Q[t].mean(0)) for t in range(len(Q))])
    return float(np.linalg.norm(rel - rel[0], axis=1).mean()) / max(sp, 1e-6)


def pick_host(name, D, sizes):
    """touching larger object that moves with the part (drift <= .15, largest wins), else the one drifting least."""
    P = D[name]
    bp, sp = bbox(P[0]), sizes[name]
    best = None
    for q, Q in D.items():
        if q == name or sizes[q] < 1.2 * sp or not touches(bp, bbox(Q[0]), 0.1 * sp):
            continue
        d = drift(P, Q, sp, q)
        key = (0, -sizes[q]) if d <= 0.15 else (1, d)
        if best is None or key < best[0]:
            best = (key, q)
    return best and best[1]


def resolve_host(name, h1, D, sizes):
    """walk the host chain (rim -> tire -> body -> ground); keep the largest link that still moves with the part,
    so a co-rotating sibling (tire for a rim) is never the reference."""
    chain, h = [], h1.get(name)
    while h and h not in chain and h != name and len(chain) < 6:
        chain.append(h)
        h = h1.get(h)
    if not chain:
        return None, chain
    ok = [q for q in chain if drift(D[name], D[q], sizes[name], q) <= 0.15]
    return (max(ok, key=lambda q: sizes[q]) if ok else chain[0]), chain


def analyze(name, P, H, frames):
    sh = shape(P[0])
    size = float(np.linalg.norm(sh["ext"])) or 1e-6
    T = len(P)
    if H is not None:
        rel = np.empty_like(P)
        for t in range(T):
            Rh, th, _ = kabsch(H[0], H[t])
            rel[t] = (P[t] - th) @ Rh
        hc = H.mean(1)
        travel = float(np.linalg.norm(np.diff(hc, axis=0), axis=1).sum())
    else:
        rel, hc, travel = P, None, 0.0
    Rs, ts, rms = [], [], []
    for t in range(T):
        R, tt, r = kabsch(rel[0], rel[t])
        Rs.append(R); ts.append(tt); rms.append(r)
    ang = [rot_axis_angle(R)[1] for R in Rs]
    W = []
    for t in range(T - 1):
        ax, a = rot_axis_angle(Rs[t + 1] @ Rs[t].T)
        W.append(ax * a)
    W = np.array(W) if W else np.zeros((1, 3))
    a_dom = np.linalg.svd(W, full_matrices=False)[2][0] if np.abs(W).sum() > 1e-9 else sh["axes"][:, 2]
    proj = W @ a_dom
    big = np.linalg.norm(W, axis=1) > math.radians(0.5)
    dev = [math.degrees(math.acos(min(1.0, abs(float(w @ a_dom)) / np.linalg.norm(w)))) for w in W[big]]
    axis_dev = float(np.median(dev)) if dev else None
    # steering: spread of the spin axis itself over time (front wheels swing about a vertical axis while spinning)
    st = [math.degrees(math.acos(min(1.0, abs(float(w @ W[big][0])) / np.linalg.norm(w) / np.linalg.norm(W[big][0]))))
          for w in W[big]] if big.sum() >= 4 else []
    steer = float(np.percentile(st, 95)) if st else None
    disp = np.linalg.norm(rel.mean(1) - rel[0].mean(0), axis=1)
    out = dict(name=name, role=role_of(name), shape=sh["kind"], ext=[round(float(x), 4) for x in sh["ext"]],
               rigid_rms=round(max(rms) / size, 4), max_angle=round(math.degrees(max(ang)), 1),
               spin_signed=round(math.degrees(float(proj.sum())), 1), spin_abs=round(math.degrees(float(np.abs(proj).sum())), 1),
               axis_dev=None if axis_dev is None else round(axis_dev, 1), steer=None if steer is None else round(steer, 1),
               centroid_drift=round(float(disp.max()) / size, 3), host_travel=round(travel / size, 2),
               center=[round(float(x), 4) for x in sh["center"]])     # first-frame world centroid (rim/spoke -> tire match)
    if sh["kind"] == "disc":
        out["axis_vs_normal"] = round(math.degrees(math.acos(min(1.0, abs(float(a_dom @ sh["axes"][:, 2]))))), 1)
    # hinge geometry: fixed line (I - R) c = t over frames that rotated > 5 deg
    sel = [t for t in range(T) if ang[t] > math.radians(5)]
    if sel:
        A = np.concatenate([np.eye(3) - Rs[t] for t in sel])
        b = np.concatenate([ts[t] for t in sel])
        c = np.linalg.lstsq(A, b, rcond=None)[0]
        r = rel[0] - c
        r = r - np.outer(r @ a_dom, a_dom)
        dist = np.linalg.norm(r, axis=1)
        u = r.mean(0)
        u = u / (np.linalg.norm(u) or 1)
        s = r @ u
        width = float(s.max() - s.min()) or 1e-6
        out["pivot_off_part"] = round(float(dist.min()) / width, 3)     # 0 = axis touches the part
        out["pivot_other_side"] = round(max(0.0, -float(s.min())) / width, 3)   # 0 = axis on an edge
    D = np.array(ts) - ts[0]
    if np.abs(D).sum() > 0:
        sv = np.linalg.svd(D - D.mean(0), compute_uv=False)
        out["slide_line"] = round(float(sv[0] ** 2 / max((sv ** 2).sum(), 1e-12)), 3)
    out["slide_disp"] = round(float(np.linalg.norm(D, axis=1).max()) / size, 3)
    # rolling: expected spin = travel / radius; direction w ~ z x v
    if sh["kind"] == "disc" and H is not None and travel > 0:
        r_w = float(sh["ext"][0]) / 2
        out["roll_ratio"] = round(abs(float(proj.sum())) / (travel / max(r_w, 1e-6)), 2)
        agree, tot = 0.0, 0.0
        for t in range(T - 1):
            v = hc[t + 1] - hc[t]
            if np.linalg.norm(v) < 1e-9:
                continue
            Rh = kabsch(H[0], H[t])[0]
            want = np.cross([0, 0, 1], v) @ (Rh @ a_dom)
            agree += np.linalg.norm(v) * (1 if want * proj[t] > 0 else 0)
            tot += np.linalg.norm(v)
        out["roll_dir_agree"] = round(agree / tot, 2) if tot else None
    out["cls"] = classify(out)
    return out


def classify(o):
    if o["rigid_rms"] > 0.05:
        return "deform"
    if o["max_angle"] < 3 and o["slide_disp"] < 0.02:
        return "static"
    ad = o["axis_dev"] if o["axis_dev"] is not None else 99
    # a door that opens and closes twice also sums >90 deg of |spin|, so spin also needs a full turn
    if (o["spin_abs"] > 90 and ad < 15 and o["centroid_drift"] < 0.15
            and (abs(o["spin_signed"]) >= 180 or o["max_angle"] >= 170)):
        return "spin"
    if o["max_angle"] >= 10 and ad < 10 and o.get("pivot_off_part", 9) < 0.3:
        return "hinge"
    if o["max_angle"] < 5 and o["slide_disp"] >= 0.05 and o.get("slide_line", 0) > 0.95:
        return "slide"
    if o["max_angle"] < 3 and o["slide_disp"] < 0.05:
        return "static"
    return "free"


def render_visible(sc):
    """渲染可见的物体名: 自身没 hide_render, 且至少一条所在集合链上没有 hide_render (评测渲染会解除 exclude/hide_viewport,
    但保留 hide_render; 车型配置题常把备选轮组放在 hide_render 的 [OFF] 集合里)."""
    hid = {}

    def walk(c, up):
        hid[c.name] = h = up or c.hide_render
        for ch in c.children:
            walk(ch, h)
    walk(sc.collection, False)
    return {o.name for o in sc.objects if not o.hide_render and any(not hid.get(c.name, False) for c in o.users_collection)}


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    out_path = argv[0]
    cap = int(argv[1]) if len(argv) > 1 else 300
    t0 = time.time()
    sc = bpy.context.scene
    vis = render_visible(sc)
    objs = [o for o in sc.objects if o.type == "MESH" and o.name in vis]
    coarse = sample_frames(sc, 12)
    C = grab(objs, coarse)
    sizes = {k: float(np.linalg.norm(v[0].max(0) - v[0].min(0))) or 1e-6 for k, v in C.items()}
    moving = [k for k, v in C.items() if float(np.abs(v - v[0]).max()) > 0.01 * sizes[k]]
    named = [k for k in C if role_of(k)]
    h1 = {k: pick_host(k, C, sizes) for k in C}
    hosts, chains = {}, {}
    for k in set(moving) | set(named):
        hosts[k], chains[k] = resolve_host(k, h1, C, sizes)
    keep = sorted(set(moving) | {h for h in hosts.values() if h})
    dense = sample_frames(sc, cap)
    D = grab([bpy.data.objects[k] for k in keep], dense) if keep else {}
    parts = []
    for k in sorted(set(moving) | set(named)):
        h = hosts.get(k)
        if k in D:
            o = analyze(k, D[k], D.get(h) if h in D else None, dense)
        else:                                  # static in the coarse pass
            o = analyze(k, C[k][:2], None, coarse[:2])
            o["cls"] = "static" if k not in moving else "unmeasured"
        o["host"] = h
        o["chain"] = chains.get(k, [])[:4]
        if o["role"] or o["cls"] not in ("static",):
            parts.append(o)
    res = {"frames": [sc.frame_start, sc.frame_end], "n_dense": len(dense), "n_mesh": len(objs),
           "n_measured": len(C), "n_moving": len(moving), "parts": parts, "seconds": round(time.time() - t0, 1)}
    json.dump(res, open(out_path, "w"), indent=1)
    print("mech_probe: %d mesh, %d moving, %d parts reported, %.0fs" % (len(objs), len(moving), len(parts), res["seconds"]))


main()
