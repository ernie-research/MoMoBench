#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""蒙皮/形态键撕扯规则判定 (V3.1.8-dev, 2026-11-25, 确定性, 不调 VLM).
跑 skin_probe.py: 每个采样帧上骨骼静息 vs 当前姿态的边长比, 外加静息姿态下相对首个采样帧的边长比(形态键/其他修改器).
  strong (坏边拉长 >= 50 倍, >= 2 个采样帧): 网格被拉成长条/撕开, 一眼可见 -> 可用性至少 flawed (score_engine SCORE_SKIN)
  mild: 只记录, 不罚
  没有带骨架修改器的网格 / 静态场景 = none; probe 崩溃/超时 = n/a, 不罚
用法: skin_check.py --slug S --root ROOT --qid Q   写 <EENV>/skin_verdicts_<slug>.json
"""
import argparse, json, os, subprocess

EENV = os.path.dirname(os.path.abspath(__file__))
BLENDER = os.environ.get("BLENDER_BIN", "/opt/blender/blender")


def check(cdir):
    blend = os.path.join(cdir, "model_orig.blend")
    if not os.path.isfile(blend):
        blend = os.path.join(cdir, "model.blend")
    out = os.path.join(cdir, "skin.json")
    if os.path.exists(out):
        os.remove(out)
    r = subprocess.run([BLENDER, "--background", blend, "--python", os.path.join(EENV, "skin_probe.py"), "--", cdir],
                       capture_output=True, text=True, timeout=1800)
    if not os.path.isfile(out):
        return {"level": "n/a", "probe_error": "rc=%s: %s" % (r.returncode, (r.stdout + r.stderr)[-300:])}
    p = json.load(open(out))
    hit = [m for m in p.get("meshes", []) if m.get("frames")]
    res = {"level": p.get("level", "none"), "n_skinned": p.get("n_skinned"), "note": p.get("note"),
           "meshes": [{k: m.get(k) for k in ("name", "max_share", "max_bad_ratio", "max_sk_ratio", "frame_frac", "worst")}
                      for m in hit[:5]]}
    for key in ("n_visible_skinned", "coverage", "uncovered_meshes", "budget_hit_at", "picks", "frames_checked"):
        if key in p:
            res[key] = p[key]
    if res["level"] == "strong":
        w = max(hit, key=lambda m: m.get("max_bad_ratio", 0))
        res["reason"] = "measured: %s has edges stretched in %d sampled frames (up to %.0fx, worst at frame %s), the mesh is pulled into long strips" % (
            w["name"], len(w["frames"]), w["max_bad_ratio"], w.get("worst"))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--slug", required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--qid", required=True)
    ap.add_argument("--out")
    a = ap.parse_args()
    try:
        res = check(os.path.join(a.root, a.qid))
    except Exception as e:  # noqa: BLE001
        res = {"level": "n/a", "probe_error": repr(e)[:300]}
    out = a.out or os.path.join(EENV, "skin_verdicts_%s.json" % a.slug)
    json.dump({"_doc": __doc__.strip().splitlines()[0], "cases": {a.qid: res}},
              open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("skin_check %s: %s %s" % (a.qid, res.get("level"), res.get("probe_error") or res.get("reason") or ""))


if __name__ == "__main__":
    main()
