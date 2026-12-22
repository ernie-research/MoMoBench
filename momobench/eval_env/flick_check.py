#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""成片高频闪烁 (V3.1.8-dev, 11-26): 交付 mp4 里同一块画面反复 亮->暗->亮 (共面/重复面 z-fighting、阴影痤疮)。
动机: zfight_scan 按几何覆盖率定级, 小块共面(glm-flash q01311 塔身顶面 cov .005)判 none, 但成片里一直在闪; 渲染接触表
帧间隔太大也看不出来。用户 11.23 标注 glm-flash q01311 / deepseek q04618 "闪烁面"。
做法: flick_probe.py 逐帧扫交付视频(最多 3 个), 找持续来回跳(>= ALT_MIN 次)的格子连通块; 没有候选 = none, 不调 VLM。
有候选时每个视频取前 3 块, 各出一条 5 连帧条带(上: 整帧+红框, 下: 放大局部), 交 VLM 判是渲染缺陷(defect)还是正常
现象(legit: 辐条/风扇高速旋转的时间混叠、火焰、水面、粒子、题面要求的闪光、运动物体本身)。3 票, 每块按多数票。
定级(只算 defect 块): 面积 = defect 块格数 / 全画面格数, 时长 = 最长 defect 块的活跃时长
  severe: 面积 >= .03;  moderate: 面积 >= .002 且时长 >= 2 s;  其余 minor
  none 1 / minor .98 / moderate .94 / severe .88 (与 zfight 同档; score_engine 里与 zfight 取较重的一个, 不重复扣)
没有视频 / probe 失败: n/a 不罚; VLM 全票失败: error (缺判)。
用法: flick_check.py --slug S --root ROOT --qid Q --submission SUB --model M [--votes 3]  写 <EENV>/flick_verdicts_<slug>.json
"""
import argparse, base64, json, os, subprocess, sys, time

EENV = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, EENV)
import vlm_judge  # noqa: E402
from video_check import find_videos  # noqa: E402

LEVELS = {"none": 1.0, "minor": 0.98, "moderate": 0.94, "severe": 0.88}
NSTRIP = 3

RUBRIC = """You are a strict 3D render quality inspector. Each image below is 5 consecutive frames at the same location in the delivered video: the top row is the full frame (red box = the region detected to flicker repeatedly),
the bottom row zooms into the red box. The program found this region jumping back and forth in brightness across many frames (bright->dark->bright). Judge the cause:
- defect (render defect): z-fighting from two overlapping/coplanar faces (the same surface switching between two colors/materials, stripes or patches appearing and disappearing),
  duplicate faces, shadow acne / shadow striping flicker, a surface suddenly going white/black then recovering, geometry appearing and disappearing;
- legit (normal phenomenon): temporal aliasing from fast-spinning spokes/fans/propellers, flame/candlelight, water surface/reflective ripples, particles/smoke/rain/snow,
  a flash/neon/flickering light the instruction requires, a moving object passing by, moving shadows, slight shimmer of fine texture under camera motion, uniform render noise grain.
When it is unclear or you are unsure, judge legit.
Output only one JSON object, no extra text, no markdown fences:
{"strips":[{"k":strip index,"kind":"defect|legit","what":"what you saw (one sentence)"}]}"""


def parse_for(ks):
    def parse(txt):
        import re
        m = re.search(r"\{.*\}", txt or "", re.S)
        if not m:
            return None
        try:
            d = json.loads(m.group(0))
        except Exception:  # noqa: BLE001
            return None
        out = {}
        for s in d.get("strips") or []:
            if not isinstance(s, dict):
                continue
            try:
                k = int(s.get("k"))
            except Exception:  # noqa: BLE001
                continue
            kind = str(s.get("kind", "")).lower().strip()
            if k in ks and kind in ("defect", "legit"):
                out[k] = {"kind": kind, "what": str(s.get("what", ""))[:160]}
        return out if set(out) == set(ks) else None
    return parse


def probe(video, pre, timeout=1200):
    try:
        r = subprocess.run([sys.executable, os.path.join(EENV, "flick_probe.py"), video, "--strip", pre],
                           capture_output=True, text=True, timeout=timeout)
        return json.loads(r.stdout.strip().splitlines()[-1]), None
    except Exception as e:  # noqa: BLE001
        return None, repr(e)[:200]


def check(qid, cdir, sub, model, votes, instruction=""):
    vids = find_videos(sub)
    if not vids:
        return {"sev": "n/a", "factor": 1.0, "note": "no delivered video"}
    od = os.path.join(cdir, "flick")
    os.makedirs(od, exist_ok=True)
    probes, cands, errs = [], [], []
    for i, (rel, path) in enumerate(vids):
        pr, err = probe(path, os.path.join(od, "v%d" % i))
        if pr is None or "cells" not in pr:
            errs.append("%s: %s" % (rel, err or "too few frames"))
            continue
        pr["rel"] = rel
        probes.append(pr)
        for k, s in enumerate(pr.get("strips") or []):
            cands.append((len(cands), rel, pr, pr["blobs"][k], s))
    base = {"videos": [{"rel": p["rel"], "frames": p["frames"], "max_alt": p["max_alt"], "strong_cells": p["strong_cells"],
                        "cells": p["cells"], "n_blobs": p["n_blobs"]} for p in probes]}
    if not probes:
        return dict(base, sev="n/a", factor=1.0, probe_error=" | ".join(errs)[:300])
    if not cands:
        return dict(base, sev="none", factor=1.0, note="no region that flickers persistently")
    cands = cands[:2 * NSTRIP]
    imgs = []
    lines = ["# TASK — the original instruction for this case (to judge whether the flicker is an effect the instruction requires):", instruction.strip()[:1500] or "(none)", ""]
    for k, rel, pr, b, s in cands:
        imgs.append(("strip %d" % k, base64.b64encode(open(s, "rb").read()).decode()))
        lines.append("strip %d: video %s, around frame %d, the region jumps back and forth over %d frames (whole clip %d frames, active %.1f s)"
                     % (k, rel, b["t_worst"], b["alt_max"], pr["frames"], b["span_s"]))
    lines += ["", "Judge each strip defect / legit and output the required JSON."]
    ks = [c[0] for c in cands]
    t0 = time.time()
    parsed, verrs = vlm_judge.vote_call(model, qid, imgs, "\n".join(lines), parse_for(ks), system=RUBRIC, votes=votes)
    if not parsed:
        return dict(base, error="all_votes_failed: %s" % " | ".join(verrs)[:400])
    per, area, span = [], {}, 0.0
    for k, rel, pr, b, s in cands:
        nd = sum(1 for p in parsed if p[k]["kind"] == "defect")
        dfc = nd * 2 > len(parsed)
        what = next((p[k]["what"] for p in parsed if (p[k]["kind"] == "defect") == dfc), "")
        per.append({"k": k, "video": rel, "box": b["box"], "t": b["t_worst"], "cells": b["cells"], "alt_max": b["alt_max"],
                    "span_s": b["span_s"], "defect_votes": nd, "defect": dfc, "what": what})
        if dfc:
            area[rel] = area.get(rel, 0) + b["cells"] / float(pr["cells"])
            span = max(span, b["span_s"])
    a = max(area.values()) if area else 0.0
    sev = "none"
    if area:
        sev = "severe" if a >= 0.03 else ("moderate" if a >= 0.002 and span >= 2.0 else "minor")
    return dict(base, sev=sev, factor=LEVELS[sev], area=round(a, 5), span_s=span, n_votes=len(parsed), strips=per,
                note="; ".join("%s f%d: %s" % (p["video"], p["t"], p["what"]) for p in per if p["defect"])[:300],
                vlm_seconds=round(time.time() - t0, 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--slug", required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--qid", required=True)
    ap.add_argument("--submission", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--votes", type=int, default=3)
    ap.add_argument("--out")
    a = ap.parse_args()
    try:
        ins = json.load(open(os.path.join(EENV, "instructions.json"), encoding="utf-8")).get(a.qid, "")
    except Exception:  # noqa: BLE001
        ins = ""
    try:
        res = check(a.qid, os.path.join(a.root, a.qid), a.submission, a.model, a.votes, ins)
    except Exception as e:  # noqa: BLE001
        res = {"error": repr(e)[:300]}
    out = a.out or os.path.join(EENV, "flick_verdicts_%s.json" % a.slug)
    json.dump({"_doc": __doc__.strip().splitlines()[0], "levels": LEVELS, "cases": {a.qid: res}},
              open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("flick %s: %s" % (a.qid, res.get("error") or res.get("probe_error") or res.get("sev")))
    sys.exit(3 if res.get("error") else 0)


if __name__ == "__main__":
    main()
