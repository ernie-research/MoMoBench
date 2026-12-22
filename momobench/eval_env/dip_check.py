#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""成片局部变暗 (2026-11-24, V3.1.8-dev): 交付 mp4 里某块东西突然黑一下又恢复 (sample-model q01167: 灌木 0.4 秒变黑).
dip_probe.py (确定性) 在交付 mp4 上找候选: 小格亮度相对 ±1.5 秒滚动中位数跌 >= 18%, 持续 0.08-3 秒后恢复,
  像素级是实心变暗块 (腐蚀 2 次后 >= 12 px) 且几乎没有同时变亮的像素, 不是整场变暗, 镜头基本静止 (框外前后差 <= 1.5).
  候选里仍有大量正常现象 (抽屉/门开合、物体经过投下影子、灯被设计成开关), 所以有候选时交 VLM 看
  前 / 变暗中 / 后 的近景序列判 glitch / ok, 3 票多数. glitch -> score_engine (SCORE_DIP) 把可用性降到至少 flawed.
  没有 mp4 / 没候选: ok, 不调 VLM; probe 崩溃: n/a (不罚); VLM 全票失败: error (缺判, 不出分).
用法: dip_check.py --slug S --qid Q --submission DIR --model M [--votes 3] [--video MP4] [--out F]
"""
import argparse, base64, io, json, os, re, subprocess, sys, time

EENV = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, EENV)
import vlm_judge          # noqa: E402
import dip_probe          # noqa: E402
from cam_judge import pick_video   # noqa: E402

TOP = 3
SYSTEM = """You are the image-defect reviewer of a finished 3D animation. The model under test built a scene in Blender from the instruction and exported an mp4.
A deterministic detector found "local sudden darkening then recovery" candidates in the finished video: some region's brightness drops clearly within a short time and then returns to normal.
For each candidate you are given: one full frame (red box = the darkened region, taken from the darkest frame), a close-up sequence around the red box (before darkening / start / darkest / end / after recovery, each cell labeled with its frame number),
and a zoomed comparison (before / darkest / darkened-pixel map: red = pixels clearly darkened in this frame, cyan = pixels clearly brightened), with measured brightness statistics in the text.
Judge whether this is a **render/build defect**:
Judge glitch (defect):
- an object or part of it turns black/dark for no reason and then recovers, with nothing in the image to cause it (nothing passing in front to block light, no light switching on/off per the story);
- shadow/material flicker, an object briefly disappearing to reveal black background, a texture/normal suddenly going black — render errors of that kind;
- typical look: the red darkened pixels trace the outline of the object itself (a bush, a wall, a part), it turns almost black,
  while the ground/wall right next to it barely changes brightness (the "immediately surrounding ring" in the stats is near 100%), and a few frames later it recovers exactly.
Judge ok (normal):
- something is moving: a door/drawer/lid/fence opening or rotating, an object moving in and out, plants swaying, a character walking past (the darkened-pixel map usually has red on one side and cyan on the other, a thin elongated edge band);
- a moving object's cast shadow sweeps across: the shadow darkens the ground/wall it falls on together, the red region forms the shadow's shape rather than an object's outline,
  and you can find in the image the moving caster whose position matches the shadow;
- lights switch/flicker/ramp per the instruction or story; brightness changes from camera motion;
- the change is too small for a normal viewer to notice.
Do not judge it a shadow just because "there is a tree/light nearby": check whether the darkening falls on the ground and whether its shape matches the caster. When unsure, judge ok.
Output only one JSON object, no extra text, no markdown fences:
{"verdict":"glitch|ok","event":"which candidate (e0/e1/...) when glitch, else empty","note":"one sentence: what you saw, why you judged so"}"""


def parse(txt):
    m = re.search(r"\{.*\}", txt or "", re.S)
    if not m:
        return None
    try:
        d = json.loads(m.group(0))
    except Exception:  # noqa: BLE001
        return None
    v = str(d.get("verdict", "")).lower().strip()
    return {"verdict": v, "event": str(d.get("event", ""))[:8], "note": str(d.get("note", ""))[:300]} \
        if v in ("glitch", "ok") else None


def frames(path, idx, w, h):
    sel = "+".join("eq(n\\,%d)" % i for i in sorted(set(idx)))
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-vf", "select=%s,scale=%d:%d" % (sel, w, h),
                          "-vsync", "0", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True).stdout
    import numpy as np
    a = np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3)
    return {i: a[k] for k, i in enumerate(sorted(set(idx)))}


def png(im):
    b = io.BytesIO(); im.save(b, "PNG")
    return base64.b64encode(b.getvalue()).decode()


def sheets(path, r, ev):
    """每个候选两张图: 整帧带红框, 近景序列 5 格。坐标: probe 在短边 270 上算, 这里解到短边 540。"""
    from PIL import Image, ImageDraw
    import numpy as np
    j = json.loads(subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                                   "stream=width,height", "-of", "json", path], capture_output=True, text=True).stdout)["streams"][0]
    w0, h0 = int(j["width"]), int(j["height"])
    sc = dip_probe.SHORT / min(w0, h0)
    W, H = int(round(w0 * sc / 2)) * 4, int(round(h0 * sc / 2)) * 4
    T, P = r["frames"], dip_probe.PAD
    seqs = []
    for e in ev:
        s, t1 = e["s"], e["e"]
        seqs.append([max(0, s - P), s, e.get("kmin", (s + t1) // 2), max(s, t1 - 1), min(T - 1, t1 + P - 1)])
    F = frames(path, [i for q in seqs for i in q], W, H)
    imgs = []
    for n, (e, q) in enumerate(zip(ev, seqs)):
        x0, y0, x1, y1 = [2 * v for v in e["box"]]
        cw, ch = max(240, (x1 - x0) * 3), max(160, (y1 - y0) * 3)
        cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
        X0, Y0 = max(0, min(W - cw, cx - cw // 2)), max(0, min(H - ch, cy - ch // 2))
        X1, Y1 = min(W, X0 + cw), min(H, Y0 + ch)
        full = Image.fromarray(F[q[2]]).copy()
        ImageDraw.Draw(full).rectangle([x0, y0, x1, y1], outline=(255, 0, 0), width=3)
        imgs.append(("e%d full frame, frame %d (red box = darkened region)" % (n, q[2] + 1), png(full)))
        hh = 300
        crops = [Image.fromarray(F[i][Y0:Y1, X0:X1]) for i in q]
        crops = [c.resize((max(1, int(c.width * hh / c.height)), hh)) for c in crops]
        row = Image.new("RGB", (sum(c.width for c in crops) + 8 * len(crops), hh + 26), (25, 25, 25))
        d, x = ImageDraw.Draw(row), 0
        for lab, c, i in zip(("before", "start", "darkest", "end", "after"), crops, q):
            row.paste(c, (x, 26)); d.text((x + 4, 6), "%s f%d" % (lab, i + 1), fill=(255, 255, 0)); x += c.width + 8
        imgs.append(("e%d close-up sequence before/start/darkest/end/after" % n, png(row)))
        # 变暗像素图 + 统计: 影子会把落点处的地面/墙一起压暗, 故障只黑物体本身
        g = lambda i: F[i][Y0:Y1, X0:X1].astype(np.float32).mean(2)
        pre, post, dk = g(q[0]), g(q[4]), g(q[2])
        bb = (pre + post) / 2
        keep = (np.abs(pre - post) < 0.12 * np.maximum(bb, 1) + 3) & (bb > 15)
        D = keep & (dk < 0.7 * bb)
        B = keep & (dk > 1.3 * bb + 4)
        near = D.copy()
        for _ in range(6):
            near[1:] |= near[:-1]; near[:-1] |= near[1:]; near[:, 1:] |= near[:, :-1]; near[:, :-1] |= near[:, 1:]
        ring = keep & near & ~D
        ratio = lambda m: float((dk[m] / np.maximum(bb[m], 1)).mean()) if m.any() else 1.0
        e["_stat"] = dict(dark_px=int(D.sum()), bright_px=int(B.sum()), dark_ratio=round(ratio(D), 2),
                          ring_ratio=round(ratio(ring), 2), crop_ratio=round(ratio(keep & ~near), 2))
        gray = np.repeat((0.6 * dk)[..., None], 3, 2).astype(np.uint8)
        gray[D] = (255, 0, 0); gray[B] = (0, 255, 255)
        side = [Image.fromarray(F[q[0]][Y0:Y1, X0:X1]), Image.fromarray(F[q[2]][Y0:Y1, X0:X1]), Image.fromarray(gray)]
        sw = 480
        side = [c.resize((sw, max(1, int(c.height * sw / c.width)))) for c in side]
        big = Image.new("RGB", (sw * 3 + 16, side[0].height + 26), (25, 25, 25))
        d, x = ImageDraw.Draw(big), 0
        for lab, c in zip(("before f%d" % (q[0] + 1), "darkest f%d" % (q[2] + 1), "red=darkened cyan=brightened"), side):
            big.paste(c, (x, 26)); d.text((x + 4, 6), lab, fill=(255, 255, 0)); x += sw + 8
        imgs.append(("e%d zoomed comparison: before / darkest / darkened-pixel map (red=darkened, cyan=brightened)" % n, png(big)))
    return imgs


def judge(qid, path, name, model, votes, instruction=""):
    t0 = time.time()
    try:
        r = dip_probe.scan(path)
    except Exception as ex:  # noqa: BLE001
        return {"verdict": "n/a", "file": name, "probe_error": repr(ex)[:300]}
    hits = sorted([e for e in r["events"] if e.get("hit")], key=lambda e: -e["n"] * e["depth"])[:TOP]
    base = {"file": name, "frames": r["frames"], "fps": r["fps"], "probe_seconds": round(time.time() - t0, 1),
            "n_hits": sum(bool(e.get("hit")) for e in r["events"]),
            "hits": [{k: e.get(k) for k in ("t0", "t1", "n", "depth", "box", "core", "dark", "bright", "cam")} for e in hits]}
    if not hits:
        return dict(base, verdict="ok", note="no candidate of local sudden darkening then recovery measured")
    imgs = sheets(path, r, hits)
    for h, e in zip(base["hits"], hits):
        h["stat"] = e.get("_stat")
    lines = ["# instruction (%s)" % qid, instruction.strip() or "(none)", "",
             "# candidates (video %s, %d frames @ %.0f fps):" % (name, r["frames"], r["fps"])]
    for n, e in enumerate(hits):
        st = e.get("_stat") or {}
        lines.append("  - e%d: %.2f-%.2f s (frames %d-%d), deepest darkening in the red box %.0f%%" % (n, e["t0"], e["t1"], e["s"] + 1, e["e"], 100 * e["depth"]))
        if st:
            lines.append("    readings (within the close-up, darkest frame / mean of before+after): darkened pixels %d, brightness drops to %.0f%%; simultaneously brightened pixels %d; "
                         "the ring immediately around the darkened block (within 6px) at %.0f%%; the rest of the close-up at %.0f%%"
                         % (st["dark_px"], 100 * st["dark_ratio"], st["bright_px"], 100 * st["ring_ratio"], 100 * st["crop_ratio"]))
    lines.append("\nJudge according to the system rubric and output the required JSON.")
    parsed, errs = vlm_judge.vote_call(model, qid, imgs, "\n".join(lines), parse, system=SYSTEM, votes=votes)
    if not parsed:
        return dict(base, error="all_votes_failed: %s" % " | ".join(errs)[:400])
    vs = [p["verdict"] for p in parsed]
    v = "glitch" if vs.count("glitch") * 2 > len(vs) else "ok"
    note = next((p["note"] for p in parsed if p["verdict"] == v and p["note"]), "")
    return dict(base, verdict=v, votes=vs, n_votes=len(vs), note=note, vlm_seconds=round(time.time() - t0, 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--slug", required=True)
    ap.add_argument("--qid", required=True)
    ap.add_argument("--submission", default="")
    ap.add_argument("--model", required=True)
    ap.add_argument("--votes", type=int, default=3)
    ap.add_argument("--video", help="直接指定 mp4 (离线测试用)")
    ap.add_argument("--instruction-file", help="题面文本文件 (离线测试用; 默认读 <EENV>/instructions.json)")
    ap.add_argument("--out")
    a = ap.parse_args()
    try:
        ins = open(a.instruction_file, encoding="utf-8").read() if a.instruction_file else \
            json.load(open(os.path.join(EENV, "instructions.json"), encoding="utf-8")).get(a.qid, "")
    except Exception:  # noqa: BLE001
        ins = ""
    try:
        name, path = (os.path.basename(a.video), a.video) if a.video else pick_video(a.slug, a.qid, a.submission)
        res = {"verdict": "ok", "note": "no mp4 in the delivery directory (penalized by the video-consistency factor)"} if not path else \
            judge(a.qid, path, name, a.model, a.votes, ins)
    except Exception as e:  # noqa: BLE001
        res = {"error": repr(e)[:300]}
    out = a.out or os.path.join(EENV, "dip_verdicts_%s.json" % a.slug)
    json.dump({"_doc": __doc__.strip().splitlines()[0], "cases": {a.qid: res}},
              open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("dip %s: %s" % (a.qid, res.get("error") or res.get("probe_error") or res.get("verdict")))
    sys.exit(3 if res.get("error") else 0)


if __name__ == "__main__":
    main()
