#!/usr/bin/env python3
"""Local transient darkening ("一块东西黑了一下") in a delivered mp4. Deterministic, no judge.
Decode all frames gray at short side 270. Cells of CELL px. Per cell: rolling median ref over +-WIN s.
Dip = run of frames with luma < (1-DEPTH)*ref, length MIN_RUN..MAX_RUN s, and the cell recovers
(mean of PAD frames before and after the run within 12% of each other, so lights turning off don't count).
Illumination test (same content, darker): per-pixel pattern inside the cell correlates with the ref
pattern (corr >= CORR_MIN) -> rules out something passing in front.
Events = dip cells grouped by overlapping time; periodic cells (>= PER_N dips) are treated as intended blinking.
usage: local_dip.py video.mp4 [--json]
(eval_env 副本 dip_probe.py 由 dip_check.py 调用)"""
import sys, json, subprocess
import numpy as np

SHORT, CELL = 270, 6
WIN, MIN_RUN, MAX_RUN, PAD = 1.5, 0.08, 3.0, 4
DEPTH, REF_MIN, CORR_MIN, PER_N = 0.18, 25.0, 0.6, 3
RES_MAX = 0.08
DARK, ERODE, CORE_MIN, BRIGHT_MAX = 0.3, 2, 12, 0.25
CAM_MAX = 1.5


def decode(path):
    j = json.loads(subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                                   "stream=width,height,r_frame_rate", "-of", "json", path],
                                  capture_output=True, text=True).stdout)["streams"][0]
    w, h = int(j["width"]), int(j["height"])
    a, b = j["r_frame_rate"].split("/")
    fps = float(a) / float(b or 1)
    sc = SHORT / min(w, h)
    W, H = int(round(w * sc / 2)) * 2, int(round(h * sc / 2)) * 2
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-vf", "scale=%d:%d:flags=area" % (W, H),
                          "-f", "rawvideo", "-pix_fmt", "gray", "-"], capture_output=True).stdout
    n = len(raw) // (W * H)
    return np.frombuffer(raw[:n * W * H], np.uint8).reshape(n, H, W).astype(np.float32), fps


def runs(mask):
    out, t = [], 0
    while t < len(mask):
        if mask[t]:
            s = t
            while t < len(mask) and mask[t]:
                t += 1
            out.append((s, t))
        t += 1
    return out


def scan(path):
    A, fps = decode(path)
    T, H, W = A.shape
    gh, gw = H // CELL, W // CELL
    P = A[:, :gh * CELL, :gw * CELL].reshape(T, gh, CELL, gw, CELL)
    C = P.mean((2, 4))
    w = max(2, int(WIN * fps))
    ref = np.empty_like(C)
    for t in range(T):
        ref[t] = np.median(C[max(0, t - w):t + w + 1], 0)
    lo = (C < (1 - DEPTH) * ref) & (ref > REF_MIN)
    rmin, rmax = max(2, int(round(MIN_RUN * fps))), int(MAX_RUN * fps)
    dips = []
    for i in range(gh):
        for j in range(gw):
            col = lo[:, i, j]
            if not col.any():
                continue
            cell = []
            for s, e in runs(col):
                if not (rmin <= e - s <= rmax) or s < PAD or e + PAD > T:
                    continue
                pre, post = C[s - PAD:s, i, j].mean(), C[e:e + PAD, i, j].mean()
                if abs(pre - post) > 0.12 * max(pre, post):
                    continue
                k = s + int(np.argmin(C[s:e, i, j] / ref[s:e, i, j]))
                a = P[k, i, :, j, :].ravel()
                b = P[max(0, s - PAD):s, i, :, j, :].mean(0).ravel()
                if a.std() < 1 or b.std() < 1:
                    corr = 1.0
                else:
                    corr = float(np.corrcoef(a, b)[0, 1])
                if corr < CORR_MIN:
                    continue
                # 照度型: dip 帧 ~= kf * (前后均值), 逐像素残差小; 运动/遮挡在边缘留大残差
                bb = (P[max(0, s - PAD):s, i, :, j, :].mean(0) + P[e:e + PAD, i, :, j, :].mean(0)).ravel() / 2
                kf = float((a * bb).sum() / max((bb * bb).sum(), 1e-6))
                res = float(np.linalg.norm(a - kf * bb) / max(np.linalg.norm(kf * bb), 1e-6))
                cell.append(dict(cell=(i, j), s=s, e=e, depth=float(1 - C[k, i, j] / ref[k, i, j]), corr=corr,
                                 res=res, kf=kf))
            if len(cell) >= PER_N:
                continue
            dips += cell
    # group into events: overlapping time
    dips.sort(key=lambda d: d["s"])
    ev = []
    for d in dips:
        if ev and d["s"] <= ev[-1]["e"]:
            g = ev[-1]
            g["e"] = max(g["e"], d["e"]); g["cells"].append(d["cell"]); g["depth"] = max(g["depth"], d["depth"])
            g["res_l"].append(d["res"])
        else:
            ev.append(dict(s=d["s"], e=d["e"], cells=[d["cell"]], depth=d["depth"], res_l=[d["res"]]))
    # 整场变暗(灯光渐变/闪烁开灯/曝光)不算局部: 同时段全画面均值的跌幅远超事件格子本身能解释的量 -> global
    G = A.reshape(T, -1).mean(1)
    Gr = np.array([np.median(G[max(0, t - w):t + w + 1]) for t in range(T)])
    for g in ev:
        ii = [c[0] for c in g["cells"]]; jj = [c[1] for c in g["cells"]]
        exp_, obs = 0.0, 0.0
        for t in range(g["s"], g["e"]):
            loss = np.clip(ref[t, ii, jj] - C[t, ii, jj], 0, None).sum() * CELL * CELL / (H * W)
            exp_ = max(exp_, loss / max(Gr[t], 1e-3)); obs = max(obs, (Gr[t] - G[t]) / max(Gr[t], 1e-3))
        g["glob_obs"], g["glob_exp"] = round(float(obs), 4), round(float(exp_), 4)
        g["global"] = bool(obs > 2 * exp_ + 0.01)
    # 事件级形状检查 (v2): 框内 dip 帧 ~= k * (前后平均) 且前后一致, 框外镜头静止
    for g in ev:
        ii = [c[0] for c in g["cells"]]; jj = [c[1] for c in g["cells"]]
        y0, y1, x0, x1 = min(ii) * CELL, (max(ii) + 1) * CELL, min(jj) * CELL, (max(jj) + 1) * CELL
        s, e = g["s"], g["e"]
        pre = A[max(0, s - PAD):s].mean(0); post = A[e:e + PAD].mean(0)
        k = s + int(np.argmin([A[t, y0:y1, x0:x1].mean() for t in range(s, e)]))
        bp, bq, bd = pre[y0:y1, x0:x1].ravel(), post[y0:y1, x0:x1].ravel(), A[k, y0:y1, x0:x1].ravel()
        base = (bp + bq) / 2
        g["pp_corr"] = round(float(np.corrcoef(bp, bq)[0, 1]) if bp.std() > 1 and bq.std() > 1 else 1.0, 3)
        kk = float((bd * base).sum() / max((base * base).sum(), 1e-6))
        g["k"] = round(kk, 3)
        g["resid"] = round(float(np.linalg.norm(bd - kk * base) / max(np.linalg.norm(bd), 1e-6)), 3)
        m = np.ones((H, W), bool); m[y0:y1, x0:x1] = False
        g["cam"] = round(float(np.abs(pre - post)[m].mean()), 2)
        g["cam_dip"] = round(float(np.abs(A[k] - (pre + post) / 2)[m].mean()), 2)
    # 像素级 (v3): dip 帧对比前后均值, 只看事件框(外扩 2 格)内且前后已恢复的像素.
    # 故障型 = 实心的变暗块且几乎没有同时变亮的像素; 摆动/移动/开门 = 一边暗一边亮的细边带.
    for g in ev:
        ii = [c[0] for c in g["cells"]]; jj = [c[1] for c in g["cells"]]
        y0, y1 = max(0, (min(ii) - 2) * CELL), min(H, (max(ii) + 3) * CELL)
        x0, x1 = max(0, (min(jj) - 2) * CELL), min(W, (max(jj) + 3) * CELL)
        s, e = g["s"], g["e"]
        pre = A[max(0, s - PAD):s, y0:y1, x0:x1].mean(0); post = A[e:e + PAD, y0:y1, x0:x1].mean(0)
        bb = (pre + post) / 2
        keep = (np.abs(pre - post) < 0.12 * np.maximum(bb, 1) + 3) & (bb > 15)
        best = None
        for t in range(s, e):
            a = A[t, y0:y1, x0:x1]
            D = keep & (a < (1 - DARK) * bb)
            B = keep & (a > (1 + DARK) * bb + 4)
            core, c1 = D.copy(), 0
            for it in range(ERODE):
                cc = core.copy()
                cc[1:] &= core[:-1]; cc[:-1] &= core[1:]; cc[:, 1:] &= core[:, :-1]; cc[:, :-1] &= core[:, 1:]
                core = cc
                if it == 0:
                    c1 = int(core.sum())
            r_ = (int(core.sum()), int(D.sum()), int(B.sum()), c1)
            if best is None or (r_[0], r_[3]) > (best[0], best[3]):
                best, g["kmin"] = r_, t
        g["core"], g["dark"], g["bright"], g["core1"] = best
        g["solid"] = bool(best[0] >= CORE_MIN and best[2] <= BRIGHT_MAX * best[1])
    for g in ev:
        g["n"] = len(g["cells"]); g["t0"] = round(g["s"] / fps, 2); g["t1"] = round(g["e"] / fps, 2)
        g["area"] = round(g["n"] / (gh * gw), 5); g["depth"] = round(g["depth"], 3)
        ii = [c[0] for c in g["cells"]]; jj = [c[1] for c in g["cells"]]
        g["box"] = [min(jj) * CELL, min(ii) * CELL, (max(jj) + 1) * CELL, (max(ii) + 1) * CELL]
        g["res_med"] = round(float(np.median(g["res_l"])), 3); g["n_illum"] = int(sum(x < RES_MAX for x in g["res_l"]))
        del g["cells"], g["res_l"]
    for g in ev:
        g["hit"] = bool(g["solid"] and not g["global"] and g["n"] >= 2 and g["cam"] <= CAM_MAX)
    return dict(frames=T, fps=fps, grid=[gh, gw], events=ev, flag=any(g["hit"] for g in ev))


if __name__ == "__main__":
    r = scan(sys.argv[1])
    big = [e for e in r["events"] if e["n"] >= 2]
    if "--json" in sys.argv:
        print(json.dumps(r))
    else:
        print("frames %d fps %.0f grid %s events %d (n>=2: %d)" % (r["frames"], r["fps"], r["grid"], len(r["events"]), len(big)))
        for e in sorted(r["events"], key=lambda e: -e["n"])[:8]:
            print("  t %.2f-%.2fs frames %d-%d cells %d depth %.2f box %s glob %.3f/%.3f%s pp %.2f k %.2f res %.2f cam %.1f/%.1f | cellres %.3f illum %d | core %d/%d dark %d bright %d%s" % (
                e["t0"], e["t1"], e["s"] + 1, e["e"], e["n"], e["depth"], e["box"], e["glob_obs"], e["glob_exp"], " GLOBAL" if e["global"] else "",
                e["pp_corr"], e["k"], e["resid"], e["cam"], e["cam_dip"], e["res_med"], e["n_illum"], e["core1"], e["core"], e["dark"], e["bright"], " SOLID" if e["solid"] else ""))
