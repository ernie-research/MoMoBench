#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""灯光条目判定 (V3.1.7): rubric.anim_checks 里讲灯光/发光/明暗的条目, 改用模型自己的灯光重新判。
动画接触表是评测方中性三点光渲的(模型的灯被藏掉), 灯亮没亮、天黑没黑在那上面看不出来。这里:
light_probe.py 在 Blender 里逐采样帧读灯功率、世界节点、带动画的材质节点、物体可见性, 并用模型自己的灯/世界/相机重渲 24 帧;
图 + 实测曲线一起交给 VLM, 只判灯光条目, 3 票逐条多数(平票判 0)。score_engine 用这些值替换 L7_checks 里同 id 的 VLM 值。
  - 本题没有灯光条目: checks 为空, 不跑 Blender
  - probe 崩溃/超时/没渲出帧: checks 为空 + probe_error (这些条目沿用原 VLM, 不罚)
  - VLM 全票失败: error (score_engine 当缺判, 不出分)
用法: light_check.py --slug S --root ROOT --qid Q --model M [--votes 3]   写 <EENV>/light_verdicts_<slug>.json
"""
import argparse, base64, json, os, re, subprocess, sys, time

EENV = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, EENV)
import vlm_judge  # noqa: E402
from anim_check_judge import KIND_ZH, aggregate, cell_times, make_parser, window_cells  # noqa: E402

BLENDER = os.environ.get("BLENDER_BIN", "/opt/blender/blender")
# 灯光条目: 描述里讲亮度/点亮/发光/昼夜/阴影的; 否定短语("not the camera or lights")先去掉
LIGHT = re.compile(r"bright|\bdim(s|mer|ming|med|ly)?\b|\bdark|\blit\b|unlit|glow|illuminat|lighting|"
                   r"\blights?\b[^.,;]{0,25}\b(on|off|up)\b|turns? on\b|switch(es|ed)? (on|off)\b|flash|flicker|daytime|\bnight\b|\bdusk|"
                   r"sunlight|sunset|sunrise|exposure|emissi|on/off|shadow|light (pattern|beam|shaft|direction)|"
                   r"ignit|\bneon\b|signal light", re.I)
NEG = re.compile(r"\b(not|rather than|instead of)\b[^.,;]*", re.I)


def is_light_check(c):
    return bool(LIGHT.search(NEG.sub("", c.get("desc_en") or c.get("desc") or "")))


SYSTEM = """You are a strict lighting checker of a 3D animation. Someone used a text instruction to have a generative model produce an animated Blender scene.
The task author broke the instruction's animation requirements into atomic checks; you are given only the items about lighting/glow/brightness/day-night, each judged independently as 1 or 0.

You receive:
- frame contact sheets (each 4 columns × 3 rows, row-major, cell indices and frame numbers listed): rendered with the model's own lights, world, emissive materials, color management and camera (Cycles low samples + denoise),
  so the bright/dark in the image is the lighting the model delivered;
- deterministic readings taken from the .blend per sampled frame: each light's power (hidden or scaled to 0 counts as 0), the values that change on world nodes and on animated material nodes
  (e.g. Emission Strength), objects whose render visibility changes; plus each frame's mean image luma and the luma of the image region that changes most.

Judging principles:
1. Each item only looks at the cells inside its time window (cell indices already listed in the checklist); behavior outside the window does not affect that item.
2. The image is primary, the readings are auxiliary. Judge 1: the described phenomenon is visible in the window's cells and does not contradict the readings. The readings confirm temporal order, the order in which things light up one by one,
   and gradual changes or flicker counts that are hard to see by eye.
3. The readings change but the image does not show it (emissive part not in frame, occluded, change too weak, image over/under-exposed) -> 0.
   The readings have no corresponding light/material/visibility change and the image has no bright/dark change -> state-change and timing items judge 0.
4. "Stays stable, no jumps, no flicker" items: judge 1 only when both the image and the readings are smooth; a jump contradictory to the description between adjacent samples judges 0.
5. When an item involves motion (e.g. "lights up before the head turns"), the motion part is also judged from the image.
6. Insufficient evidence is always 0; do not fill in from "the model probably did it". Items are mutually independent.
7. Give each item a one-sentence reason citing a cell, frame number or reading value; when judging 0, state what is missing.

Output: output only one JSON, no other text:
{"checks": {"<id>": 1 or 0, ...}, "check_reasons": {"<id>": "one sentence", ...}}
Every id in the checklist must appear."""


def probe(cdir, blend, timeout=2400):
    try:
        r = subprocess.run([BLENDER, "--background", blend, "--python", os.path.join(EENV, "light_probe.py"), "--", cdir],
                           capture_output=True, text=True, timeout=timeout)
        tail = (r.stdout + r.stderr)[-300:]
    except subprocess.TimeoutExpired:
        tail = "timeout %ss" % timeout
    p = os.path.join(cdir, "light.json")
    return (json.load(open(p)), None) if os.path.isfile(p) else (None, tail)


def fmt(xs):
    return " ".join("%g" % x for x in xs)


def build_prompt(qid, checks, instruction, pr):
    cells = cell_times(pr)
    L = ["# instruction (%s)" % qid, instruction.strip() or "(none)", "",
         "# render: %s, %s samples, color management %s, exposure %s, %s" % (pr.get("engine"), pr.get("samples"), pr.get("view_transform"),
                                                   pr.get("exposure"), "evaluator-added camera (the model has no usable camera)"
                                                   if pr.get("camera_fallback") else "the model's own scene camera"),
         "# sampled cells (cell index -> frame number, normalized time t)", "  ".join("[%d] f%d t=%.2f" % c for c in cells)]
    for s in pr.get("sheets", []):
        L.append("- %s: frame numbers in order %s" % (s["file"], s["frames"]))
    L.append("\n# readings (all series below are ordered by the sampled frames %s, one-to-one with the cell indices%s)" % (
        pr.get("picks"), "" if len(cells) == len(pr.get("picks") or []) else "; note some frames failed to render, cell indices follow the table above"))
    L.append("- lights %d, the strongest in the first frame: %s" % (pr.get("n_lights", 0), ", ".join(
        "%s(%s, energy %g)" % (x["name"], x["type"], x["power0"]) for x in pr.get("lights", [])) or "none"))
    L.append("- emissive materials %d: %s" % (pr.get("n_emissive", 0), ", ".join(pr.get("emissive_materials", [])[:15]) or "none"))
    ch = pr.get("channels") or []
    grp = {}                                   # 曲线完全相同的通道(成组的灯/同一动画驱动的材质)合成一行
    for c in ch:
        ex = ""
        if c.get("color_first"):
            ex = "; color %s -> %s" % (c["color_first"], c["color_last"])
        elif c.get("rgb_first"):
            ex = "; RGB %s -> %s" % (c["rgb_first"], c["rgb_last"])
        grp.setdefault((fmt(c["series"]), ex), []).append(c["key"])
    L.append("- changing light quantities %d, merged by curve into %d groups%s:" % (pr.get("n_channels", len(ch)), len(grp),
                                                   "" if ch else " (no light/world/material value changes between sampled frames)"))
    for (ser, ex), ks in list(grp.items())[:60]:
        nm = ", ".join(ks[:6]) + (" and %d more" % (len(ks) - 6) if len(ks) > 6 else "")
        L.append("  %s: %s%s" % (nm, ser, ex))
    if len(grp) > 60:
        L.append("  (%d more groups omitted)" % (len(grp) - 60))
    tg = pr.get("vis_toggles") or []
    if tg:
        L.append("- objects whose render visibility changes %d (listing the visible sample indices):" % pr.get("n_vis_toggles", len(tg)))
        gv = {}
        for t in tg:
            gv.setdefault(tuple(t["on_cells"]), []).append(t["name"] + (" [emissive material]" if t["emissive"] else ""))
        for cells_, ns in list(gv.items())[:40]:
            L.append("  %s: %s" % (", ".join(ns[:6]) + (" and %d more" % len(ns) if len(ns) > 6 else ""), list(cells_)))
    if pr.get("luma"):
        L.append("- mean image luma (0-1): %s" % fmt(pr["luma"]))
        for g in pr.get("luma_regions") or []:
            L.append("  region %s luma: %s" % (g["region"], fmt(g["series"])))
    L.append("\n# lighting checklist (%d items)" % len(checks))
    for c in checks:
        wc = window_cells(cells, c["window"])
        L.append("- id=%s | kind=%s | window t∈[%.2f, %.2f] -> %s\n    requirement: %s"
                 % (c["id"], KIND_ZH.get(c.get("kind"), c.get("kind")), c["window"][0], c["window"][1],
                    ("cells %s" % ",".join(str(x[0]) for x in wc)) if wc else "no sampled cell in window", c.get("desc_en") or c["desc"]))
    L.append("\nOutput the JSON according to the system instructions.")
    return "\n".join(L)


def judge(qid, cdir, pr, checks, model, votes, instruction=""):
    ids = [c["id"] for c in checks]
    base = {"light_ids": ids, "probe_seconds": pr.get("seconds"), "n_channels": len(pr.get("channels") or []),
            "n_vis_toggles": pr.get("n_vis_toggles"), "engine": pr.get("engine")}
    if pr.get("static_scene") or pr.get("error"):
        return dict(base, checks={}, note="probe: %s, falling back to the original VLM" % (pr.get("error") or "single-frame scene"))
    imgs = []
    for s in pr.get("sheets", []):
        p = os.path.join(cdir, "light", s["file"])
        if os.path.isfile(p):
            imgs.append((s["file"], base64.b64encode(open(p, "rb").read()).decode()))
    if not imgs:
        return dict(base, checks={}, probe_error="no frames rendered")
    t0 = time.time()
    parsed, errs = vlm_judge.vote_call(model, qid, imgs, build_prompt(qid, checks, instruction, pr), make_parser(ids),
                                       system=SYSTEM, votes=votes)
    if not parsed:
        return dict(base, error="all_votes_failed: %s" % " | ".join(errs)[:400])
    return dict(base, vlm_seconds=round(time.time() - t0, 1), **aggregate(parsed, ids))


def check(qid, cdir, rubric, model, votes, instruction=""):
    chk = [c for c in (rubric.get("cases", {}).get(qid, {}).get("anim_checks") or []) if is_light_check(c)]
    if not chk:
        return {"checks": {}, "note": "this task has no lighting item"}
    blend = os.path.join(cdir, "model_orig.blend")
    if not os.path.isfile(blend):
        blend = os.path.join(cdir, "model.blend")
    pr, err = probe(cdir, blend)
    if pr is None:
        return {"checks": {}, "light_ids": [c["id"] for c in chk], "probe_error": err}
    return judge(qid, cdir, pr, chk, model, votes, instruction)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--slug", required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--qid", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--votes", type=int, default=3)
    ap.add_argument("--rubric", default=os.path.join(EENV, "rubric.json"))
    ap.add_argument("--out")
    a = ap.parse_args()
    try:
        ins = json.load(open(os.path.join(EENV, "instructions.json"), encoding="utf-8")).get(a.qid, "")
    except Exception:  # noqa: BLE001
        ins = ""
    try:
        res = check(a.qid, os.path.join(a.root, a.qid), json.load(open(a.rubric, encoding="utf-8")), a.model, a.votes, ins)
    except Exception as e:  # noqa: BLE001
        res = {"error": repr(e)[:300]}
    out = a.out or os.path.join(EENV, "light_verdicts_%s.json" % a.slug)
    json.dump({"_doc": __doc__.strip().splitlines()[0], "cases": {a.qid: res}},
              open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("light_check %s: %s" % (a.qid, res.get("error") or res.get("probe_error") or res.get("note") or
                                  "%d/%d pass" % (sum(res.get("checks", {}).values()), len(res.get("checks", {})))))
    sys.exit(3 if res.get("error") else 0)


if __name__ == "__main__":
    main()
