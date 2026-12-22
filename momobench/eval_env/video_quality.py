#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""画质乘数(V3.1.7): 对模型交付的 mp4 做确定性的分辨率 / 渲染颗粒检查, 不调判官, 结果作总分乘数。
视频选择与 cam_judge 相同(video_check 判定的那段, 没有就取最大的)。均匀抽 12 帧灰度, 短边缩到 <=720 px(不放大)。
颗粒(grain): 32 px 块上比较高通 Immerkaer sigma(HP)与 4x4 平均后再测的 sigma(LP, 乘 4 还原尺度)。
  白噪声颗粒 LP/HP 约 1-2, 真实纹理(草地/织物/面板) >= 7。只在 lp_hp < 3.5 且 >= 50% 有效块有起伏时认定为颗粒,
  颗粒强度 bnoise = 起伏块 HP 的中位数(0-255 灰度): >= 8 severe, >= 3 mild。
分辨率: 原片短边 < 360 severe, < 480 mild。两项取较重。
档位 -> 乘数(score_engine VQ_LEVELS): none 1.0 / mild 0.98 / severe 0.95。
没有 mp4 / 视频不可用 / 解不出帧 -> n/a(不罚; 缺视频已由视频一致性因子处罚)。
离线标定: dev/vq_exp/(3939 段 mp4, 人工看图核对颗粒与纹理)。
用法: video_quality.py --slug S --root ROOT --qid Q --submission DIR [--out FILE]"""
import os, sys, json, subprocess, argparse, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cam_judge import pick_video            # noqa: E402
from video_check import probe as vc_probe   # noqa: E402
from vlm_judge import EENV                  # noqa: E402

K = 12
MAX_SHORT = 720
BLOCK = 32
LP_HP_MAX = 3.5          # 低于它才像白噪声颗粒
GRAIN_FRAC_MIN = 0.5     # 有起伏的有效块占比
GRAIN_MILD, GRAIN_SEVERE = 3.0, 8.0
RES_SEVERE, RES_MILD = 360, 480
ORDER = ["none", "mild", "severe"]


def probe(path):
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                        "stream=width,height:format=duration", "-of", "json", path],
                       capture_output=True, text=True, timeout=60)
    j = json.loads(r.stdout or "{}")
    s = (j.get("streams") or [{}])[0]
    return dict(w=int(s.get("width") or 0), h=int(s.get("height") or 0),
                dur=float((j.get("format") or {}).get("duration") or 0))


def frames(path, p):
    import numpy as np
    sc = min(1.0, MAX_SHORT / max(1, min(p["w"], p["h"])))
    W, H = max(2, int(round(p["w"] * sc / 2)) * 2), max(2, int(round(p["h"] * sc / 2)) * 2)
    rate = K / max(p["dur"], 0.1)
    cmd = ["ffmpeg", "-v", "error", "-i", path, "-vf", "fps=%.6f,scale=%d:%d:flags=area" % (rate, W, H),
           "-frames:v", str(K), "-f", "rawvideo", "-pix_fmt", "gray", "-"]
    raw = subprocess.run(cmd, capture_output=True, timeout=600).stdout
    n = len(raw) // (W * H)
    return np.frombuffer(raw[:n * W * H], np.uint8).reshape(n, H, W).astype(np.float32)


M = [[1, -2, 1], [-2, 4, -2], [1, -2, 1]]


def conv3(a, k):
    import numpy as np
    out = np.zeros((a.shape[0] - 2, a.shape[1] - 2), np.float32)
    for i in range(3):
        for j in range(3):
            if k[i][j]:
                out += k[i][j] * a[i:i + a.shape[0] - 2, j:j + a.shape[1] - 2]
    return out


def bnoise(g, b=BLOCK):
    """-> (bnoise, grain_frac, lp_hp); 有效块太少时 (None, None, None)。"""
    import numpy as np
    k_imm = np.sqrt(np.pi / 2) / 6

    def blocks(x, s):
        h, w = (x.shape[0] // s) * s, (x.shape[1] // s) * s
        return x[:h, :w].reshape(h // s, s, w // s, s).mean((1, 3))
    H, W = (g.shape[0] // b) * b, (g.shape[1] // b) * b
    if H < b or W < b:
        return (None, None, None)
    g = g[:H, :W]
    hp = np.pad(np.abs(conv3(g, M)) * k_imm, 1, mode="edge")
    lo = g.reshape(H // 4, 4, W // 4, 4).mean((1, 3))
    lp = np.pad(np.abs(conv3(lo, M)) * k_imm, 1, mode="edge") * 4
    HP, LP, C = blocks(hp, b), blocks(lp, b // 4), blocks(g, b)
    keep = (C > 12) & (C < 243)
    if keep.sum() < 20:
        return (None, None, None)
    act = keep & (HP > 2.0)
    if act.sum() < 10:
        return (0.0, 0.0, None)
    return (float(np.median(HP[act])), float(act.sum() / keep.sum()), float(np.median(LP[act] / HP[act])))


def tiers(m):
    g = "none"
    if m.get("lp_hp") is not None and m["lp_hp"] < LP_HP_MAX and (m.get("grain_frac") or 0) >= GRAIN_FRAC_MIN:
        g = "severe" if m["bnoise"] >= GRAIN_SEVERE else "mild" if m["bnoise"] >= GRAIN_MILD else "none"
    s = m.get("short_side") or 0
    r = "none" if not s else "severe" if s < RES_SEVERE else "mild" if s < RES_MILD else "none"
    return max(g, r, key=ORDER.index), g, r


def measure(path):
    import numpy as np
    p = probe(path)
    m = {"w": p["w"], "h": p["h"], "short_side": min(p["w"], p["h"]), "duration": round(p["dur"], 2)}
    G = frames(path, p)
    m["n_frames"] = int(len(G))
    vals = [v for v in (bnoise(g) for g in G) if v[0] is not None]
    if vals:
        m["bnoise"] = round(float(np.median([v[0] for v in vals])), 3)
        m["grain_frac"] = round(float(np.median([v[1] for v in vals])), 3)
        rs = [v[2] for v in vals if v[2] is not None]
        m["lp_hp"] = round(float(np.median(rs)), 3) if rs else None
    return m


def check(slug, qid, sub):
    name, path = pick_video(slug, qid, sub)
    if not path:
        return {"sev": "n/a", "reason": "no mp4 in the delivery directory"}
    info = vc_probe(path)
    if not info["ok"]:
        return {"sev": "n/a", "file": name, "reason": "video unusable: " + info["why"]}
    m = measure(path)
    if not m["n_frames"]:
        return {"sev": "n/a", "file": name, "metrics": m, "reason": "video does not decode to frames"}
    sev, g, r = tiers(m)
    why = []
    if g != "none":
        why.append("render grain %s (bnoise %.1f, lp_hp %.2f, coverage %.0f%%)" % (g, m["bnoise"], m["lp_hp"], 100 * m["grain_frac"]))
    if r != "none":
        why.append("resolution %s (short side %d px)" % (r, m["short_side"]))
    return {"sev": sev, "grain_sev": g, "res_sev": r, "file": name, "metrics": m, "reason": "; ".join(why) or "normal"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--slug", required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--qid", required=True)
    ap.add_argument("--submission", required=True)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    t0 = time.time()
    try:
        res = check(a.slug, a.qid, a.submission)
    except Exception as e:  # noqa: BLE001
        res = {"sev": None, "error": repr(e)[:300]}
    res["seconds"] = round(time.time() - t0, 1)
    out = a.out or os.path.join(EENV, "video_quality_%s.json" % a.slug)
    doc = {"_doc": "quality multiplier: resolution and render grain of the delivered mp4 (deterministic, no judge); rubric in video_quality.py",
           "levels": {"none": 1.0, "mild": 0.98, "severe": 0.95, "n/a": 1.0}, "cases": {a.qid: res}}
    json.dump(doc, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("vquality %s -> %s %s (%.0fs)" % (a.qid, res.get("sev"), res.get("reason") or res.get("error"), res["seconds"]),
          flush=True)
    sys.exit(3 if res.get("error") else 0)


if __name__ == "__main__":
    main()
