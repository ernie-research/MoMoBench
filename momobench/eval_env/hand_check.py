#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""手部穿模规则判定 (V3.1.7, 2026-11-23): 手/手指在动画里整块钻进别的件又钻出来.
VLM 看特写分不出手指是贴在前臂外面还是埋进前臂壳里(ernie-flash q05072: 走路时 18 个指节反复埋进 Forearm_Cover);
静态穿模和动画穿模 probe 都只看"终帧没有、后来新增"的穿插, 首末帧就埋着的漏掉. 这里用 hand_probe.py 的逐帧比例:
  一对 (手部件, 其它件) 算 "钻进钻出": 某帧 >= 80% 顶点在对方里面, 且 >= 3 帧过半在里面、>= 3 帧不到 20% 在里面
  (一直埋着 = 藏起来的建模件, 看不见, 不算; 握把这类包着手的接触, 手部顶点大多在外面, 到不了 80%).
  none: 没有; minor: 1-3 个手部件; moderate: >= 4 个手部件.
  rubric anim_checks 里标了 "rule": "hand_clip" 的条目: 有钻进钻出 -> 0, 没有 -> 仍用 VLM.
  穿模乘数: 只有 moderate 并入, 与静态/动画穿模取更重的一级; minor 只让条目记 0 (score_engine SCORE_HAND).
用法: hand_check.py --slug S --root ROOT --qid Q   写 <EENV>/hand_verdicts_<slug>.json
"""
import argparse, json, os, subprocess, sys

EENV = os.path.dirname(os.path.abspath(__file__))
BLENDER = os.environ.get("BLENDER_BIN", "/opt/blender/blender")
LEVELS = {"none": 1.0, "minor": 0.9, "moderate": 0.75}     # 与穿模乘数同档


def pops(probe, hi=0.8, lo=0.2):
    out = []
    for r in probe.get("pairs", []):
        s = r["series"]
        nin, nout = sum(v >= 0.5 for v in s), sum(v <= lo for v in s)
        if r["max"] >= hi and nin >= 3 and nout >= 3:
            fr = [f for f, v in zip(probe["frames"], s) if v >= 0.5]
            out.append({"pair": r["pair"], "max": r["max"], "n_in": nin, "n_out": nout, "frames_in": fr})
    return out


def verdict(probe):
    P = pops(probe)
    parts = sorted({p["pair"].split("|")[0] for p in P})
    sev = "none" if not parts else "minor" if len(parts) <= 3 else "moderate"
    into = sorted({p["pair"].split("|")[1] for p in P})
    reason = "measured: no hand part pokes into another part and out again" if not parts else \
        "measured: %d hand part(s) poke fully into %s and out again during the animation (frames %s etc.)" % (len(parts), "/".join(into[:4]), P[0]["frames_in"][:6])
    return sev, parts, P, reason


def check(qid, cdir, rubric):
    chk = [c["id"] for c in (rubric.get("cases", {}).get(qid, {}).get("anim_checks") or []) if c.get("rule") == "hand_clip"]
    blend = os.path.join(cdir, "model_orig.blend")
    if not os.path.isfile(blend):
        blend = os.path.join(cdir, "model.blend")
    out = os.path.join(cdir, "hand.json")
    r = subprocess.run([BLENDER, "--background", blend, "--python", os.path.join(EENV, "hand_probe.py"), "--", out],
                       capture_output=True, text=True, timeout=1800)
    if r.returncode != 0 or not os.path.isfile(out):
        # probe 崩溃/超时: 不罚, 规则条目沿用 VLM
        return {"sev": "n/a", "factor": None, "probe_error": "rc=%s: %s" % (r.returncode, (r.stdout + r.stderr)[-300:]),
                "checks": {}}
    probe = json.load(open(out))
    sev, parts, P, reason = verdict(probe)
    return {"sev": sev, "factor": LEVELS[sev], "n_hand_meshes": probe.get("n_hands"), "parts": parts[:12],
            "pairs": P[:8], "reason": reason, "checks": {i: 0 for i in chk} if parts else {}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--slug", required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--qid", required=True)
    ap.add_argument("--rubric", default=os.path.join(EENV, "rubric.json"))
    ap.add_argument("--out")
    a = ap.parse_args()
    try:
        res = check(a.qid, os.path.join(a.root, a.qid), json.load(open(a.rubric, encoding="utf-8")))
    except Exception as e:  # noqa: BLE001
        res = {"sev": "n/a", "factor": None, "probe_error": repr(e)[:300], "checks": {}}
    out = a.out or os.path.join(EENV, "hand_verdicts_%s.json" % a.slug)
    json.dump({"_doc": __doc__.strip().splitlines()[0], "levels": LEVELS, "cases": {a.qid: res}},
              open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("hand_check %s: %s %s" % (a.qid, res.get("sev"), res.get("probe_error") or res.get("reason")))


if __name__ == "__main__":
    main()
