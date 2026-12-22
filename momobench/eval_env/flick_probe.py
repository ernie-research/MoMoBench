#!/usr/bin/env python3
"""Persistent flicker in a delivered mp4 (z-fighting / coplanar double faces / shadow acne). Deterministic. (V3.1.8-dev 11-26)
A cell (CELL px at short side SHORT, area-scaled gray) "alternates" at t if it jumps by > T, jumps back by > T in the next
frame and lands near where it started: |C[t+1]-C[t-1]| < 0.5*max(|d|). Real motion through a cell is monotone and fails
the last test. Frames where the whole picture changes (mean |d| > GLOB_MAX: cuts, fast camera moves) are skipped.
A z-fighting patch keeps alternating for many frames, so a cell is "strong" if it alternates >= ALT_MIN times in the clip.
Strong cells are grouped into 8-connected blobs; each blob reports its box and the frame where it alternates most.
Legit flicker (spinning spokes / wagon-wheel aliasing, flames, water, blinking lights) also passes; flick_check.py asks
a VLM to tell those apart on a zoomed crop strip.
usage: flick_probe.py video.mp4 [--strip out_prefix]   (prints JSON; strips = <prefix>_<k>.png per top blob)"""
import sys, json, subprocess
import numpy as np

SHORT, CELL, T, GLOB_MAX, ALT_MIN, NBLOB = 270, 6, 10.0, 6.0, 12, 3


def probe_meta(path):
    j = json.loads(subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                                   "stream=width,height,r_frame_rate", "-of", "json", path],
                                  capture_output=True, text=True).stdout)["streams"][0]
    a, b = (j.get("r_frame_rate") or "24/1").split("/")
    return int(j["width"]), int(j["height"]), float(a) / max(1.0, float(b or 1))


def decode(path, W, H, fmt="gray"):
    ch = 1 if fmt == "gray" else 3
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-vf", "scale=%d:%d:flags=area" % (W, H),
                          "-f", "rawvideo", "-pix_fmt", fmt, "-"], capture_output=True).stdout
    n = len(raw) // (W * H * ch)
    a = np.frombuffer(raw[:n * W * H * ch], np.uint8)
    return a.reshape(n, H, W) if ch == 1 else a.reshape(n, H, W, 3)


def blobs(mask):
    lab = np.zeros(mask.shape, int)
    out = []
    for i, j in zip(*np.nonzero(mask)):
        if lab[i, j]:
            continue
        k = len(out) + 1
        st, cells = [(i, j)], []
        lab[i, j] = k
        while st:
            a, b = st.pop()
            cells.append((a, b))
            for da in (-1, 0, 1):
                for db in (-1, 0, 1):
                    x, y = a + da, b + db
                    if 0 <= x < mask.shape[0] and 0 <= y < mask.shape[1] and mask[x, y] and not lab[x, y]:
                        lab[x, y] = k
                        st.append((x, y))
        out.append(cells)
    return out


def scan(path):
    w, h, fps = probe_meta(path)
    sc = SHORT / min(w, h)
    W, H = int(round(w * sc / 2)) * 2, int(round(h * sc / 2)) * 2
    A = decode(path, W, H).astype(np.float32)
    n = A.shape[0]
    res = {"video": path, "frames": int(n), "fps": round(fps, 2), "size": [W, H], "src_size": [w, h]}
    if n < 6:
        return res, None, None
    gh, gw = H // CELL, W // CELL
    C = A[:, :gh * CELL, :gw * CELL].reshape(n, gh, CELL, gw, CELL).mean((2, 4))
    d = np.diff(C, axis=0)
    glob = np.abs(d).mean((1, 2))
    ev = np.zeros((n, gh, gw), bool)
    skipped = 0
    for t in range(len(d) - 1):
        if glob[t] > GLOB_MAX or glob[t + 1] > GLOB_MAX:
            skipped += 1
            continue
        d1, d2 = d[t], d[t + 1]
        big = np.maximum(np.abs(d1), np.abs(d2))
        ev[t + 1] = (np.abs(d1) > T) & (np.abs(d2) > T) & (d1 * d2 < 0) & (np.abs(C[t + 2] - C[t]) < 0.5 * big)
    alt = ev.sum(0)
    strong = alt >= ALT_MIN
    bl = sorted(blobs(strong), key=lambda c: -sum(alt[a, b] for a, b in c))
    info = []
    for cells in bl:
        ys, xs = [c[0] for c in cells], [c[1] for c in cells]
        m = np.zeros((gh, gw), bool)
        m[ys, xs] = True
        per_t = ev[:, m].sum(1)
        tw = int(per_t.argmax())
        # active span: first..last frame with an alternation in this blob
        on = np.nonzero(per_t)[0]
        info.append({"cells": len(cells), "box": [int(min(xs) * CELL), int(min(ys) * CELL), int((max(xs) + 1) * CELL),
                                                   int((max(ys) + 1) * CELL)],
                     "alt_max": int(alt[m].max()), "alt_sum": int(alt[m].sum()), "t_worst": tw,
                     "span_s": round(float(on[-1] - on[0] + 1) / fps, 2) if len(on) else 0.0})
    res.update(cells=int(gh * gw), skipped_frames=skipped, max_alt=int(alt.max()), strong_cells=int(strong.sum()),
               strong_frac=round(float(strong.mean()), 5), n_blobs=len(bl), blobs=info[:8])
    return res, A, (W, H)


def strip(path, res, k, out):
    """5 consecutive frames around the blob's worst frame: full frame with box on top, 4x zoomed crop below"""
    from PIL import Image, ImageDraw
    b = res["blobs"][k]
    W, H = res["size"]
    rgb = decode(path, W, H, "rgb24")
    x0, y0, x1, y1 = b["box"]
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    R = max(24, int(max(x1 - x0, y1 - y0) * 0.75))
    cx0, cy0 = int(max(0, min(W - 2 * R, cx - R))), int(max(0, min(H - 2 * R, cy - R)))
    Z = 240
    tiles = []
    for u in range(b["t_worst"] - 2, b["t_worst"] + 3):
        u = max(0, min(len(rgb) - 1, u))
        fr = Image.fromarray(rgb[u])
        crop = fr.crop((cx0, cy0, cx0 + 2 * R, cy0 + 2 * R)).resize((Z, Z), Image.NEAREST)
        full = fr.copy()
        dr = ImageDraw.Draw(full)
        dr.rectangle([cx0, cy0, cx0 + 2 * R, cy0 + 2 * R], outline=(255, 0, 0), width=2)
        dr.text((3, 3), "f%d t=%.2fs" % (u, u / res["fps"]), fill=(255, 255, 0))
        full = full.resize((Z, int(Z * H / W)))
        tiles.append((full, crop))
    fh = tiles[0][0].size[1]
    S = Image.new("RGB", (Z * 5 + 16, fh + Z + 4), (40, 40, 40))
    for i, (f, c) in enumerate(tiles):
        S.paste(f, (i * (Z + 4), 0))
        S.paste(c, (i * (Z + 4), fh + 4))
    S.save(out)
    return out


def main():
    p = sys.argv[1]
    res, _, _ = scan(p)
    if "--strip" in sys.argv and res.get("blobs"):
        pre = sys.argv[sys.argv.index("--strip") + 1]
        res["strips"] = [strip(p, res, k, "%s_%d.png" % (pre, k)) for k in range(min(NBLOB, len(res["blobs"])))]
    print(json.dumps(res))


if __name__ == "__main__":
    main()
