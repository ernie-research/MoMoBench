#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""动画穿模判定 (V3.1.7): 并入穿模乘数。
anim_clip_probe3.py (11-25, 原 anim_clip_probe.py 的 v3: 24 帧 + 稠密补帧到 96, 演员内部有相对运动的部件对也查, 用"首帧之后新增的插入"去掉装配嵌套) 在 Blender 里逐采样帧查运动物体之间的穿插 (去掉终帧已有的、特效件), 给最严重的至多 3 对渲近景;
这里把图和测量交给 VLM 定级 none/minor/moderate/severe, 3 票取中位数。score_engine 取 静态穿模 与 动画穿模 中更重的一级。
  - 没有候选 (静态场景 / 没有运动物体 / 没测到新增穿插): none, 不调 VLM
  - probe 崩溃或超时: n/a (不罚, 记 probe_error); VLM 全票失败: error (score_engine 当缺判, 不出分)
用法: anim_clip_check.py --slug S --root ROOT --qid Q --model M [--votes 3]   写 <EENV>/anim_clip_verdicts_<slug>.json
"""
import argparse, base64, json, os, re, subprocess, sys, time

EENV = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, EENV)
import vlm_judge  # noqa: E402

BLENDER = os.environ.get("BLENDER_BIN", "/opt/blender/blender")
LEVELS = {"none": 1.0, "minor": 0.9, "moderate": 0.75, "severe": 0.55}     # 与静态穿模同档
ORDER = ["none", "minor", "moderate", "severe"]

RUBRIC = """You are a strict, professional 3D animation clipping reviewer. Someone used a text instruction to have a generative model make an animated Blender scene.
A geometry detector checked, on 24 sampled frames of the animation plus dense in-between frames (about 96 frames total), frame by frame, whether "objects in motion" interpenetrate other objects, and whether two parts of the same character/rig that move relative to each other
(e.g. the arm going into the body while waving, the gripper going into the workpiece, a robot arm self-colliding) interpenetrate; intersections already present at the first frame don't count, and intersections that already exist in the final frame (handled by the static-clipping reviewer)
and FX parts like smoke/water/particles were removed; the at most 3 worst pairs remain (see the user text SUSPECT PAIRS). Each pair has 3 images, all from the frame where the pair interpenetrates deepest:
- ctx: zoomed in on the pair along the audience (scene camera) direction, all other scene objects present, flat grey solid shading;
- v1 / v2: only these two parts kept, the smaller one opaque orange, the larger one semi-transparent blue; v1 seen from the audience side, v2 from the back. The part of the orange that falls inside the blue shell is the interpenetration.
Judge whether these interpenetrations form a clipping defect the audience can see in the animation, and give the scene-level severity.

Not clipping (judge none):
- contact or enclosure by design: hand holding a prop, a foot resting normally on the ground, clothes/sleeves/straps worn on a limb, blade in scabbard, key in lock, plug in socket,
  a tyre pressing slightly into the ground, a slight sink when sitting on a cushion, parts nested by assembly relations;
- things that are meant to pass through / go under: wading, diving underwater, passing through smoke/cloud/light beam, entering a doorway or tunnel, an object dropping into a container;
- fragments of a fracture/explosion coinciding with the original object before it breaks apart; deformation/merge/transformation effects;
- the pair is fully occluded by other objects in the ctx image, so the audience cannot see it.
Clipping (the more severe, the higher the level):
- minor   : slight surface intersection or brief grazing, only visible up close (e.g. the sole sinking slightly into the ground, a hem grazing into the leg);
- moderate: a clearly visible interpenetration affecting the look (e.g. an arm through a tabletop, a body into a wall, a wheel sunk a long way into the ground, a prop through the body);
- severe  : an object entirely or mostly passes through another object, physically impossible (e.g. a car straight through a pedestrian, a character through a wall, two cars through each other).
With several pairs, the level is set by the worst pair. The detector's depth numbers are only a reference; the image wins.
Output requirement: output only one JSON object, no extra text, no markdown fences:
{"sev":"none|minor|moderate|severe","note":"one sentence: which pair, what you saw, why you judged so"}"""


def parse(txt):
    m = re.search(r"\{.*\}", txt or "", re.S)
    if not m:
        return None
    try:
        d = json.loads(m.group(0))
    except Exception:  # noqa: BLE001
        return None
    sev = str(d.get("sev", "")).lower().strip()
    return {"sev": sev, "note": str(d.get("note", ""))[:300]} if sev in LEVELS else None


def probe(cdir, blend, timeout=1800):
    try:
        r = subprocess.run([BLENDER, "--background", blend, "--python", os.path.join(EENV, "anim_clip_probe3.py"), "--", cdir],
                           capture_output=True, text=True, timeout=timeout)
        tail = (r.stdout + r.stderr)[-300:]
    except subprocess.TimeoutExpired:
        tail = "timeout %ss" % timeout
    p = os.path.join(cdir, "anim_clip3.json")
    return (json.load(open(p)), None) if os.path.isfile(p) else (None, tail)


def summary(r):
    return {k: r.get(k) for k in ("a", "b", "max_depth_frac", "max_depth_m", "max_new_frac", "final_depth_frac", "n_frames", "worst",
                                  "within_actor")}


def judge(qid, cdir, pr, model, votes, instruction=""):
    """pr = anim_clip.json 内容。返回 verdict dict。"""
    pairs = pr.get("pairs") or []
    base = {"probe_seconds": pr.get("seconds"), "frames_checked": pr.get("frames_checked"), "n_cand": pr.get("n_cand", 0)}
    if not pairs:
        return dict(base, sev="none", factor=1.0, note="no newly introduced interpenetration measured during motion (%s)" % (pr.get("note") or "no candidate"))
    imgs, lines = [], ["# TASK — the original instruction for this case:", instruction.strip() or "(none)", "",
                       "# SUSPECT PAIRS (newly introduced interpenetration measured on the animation sample frames, depth = penetration depth / the smaller of the two parts):"]
    for i, r in enumerate(pairs):
        lines.append("  - p%d: %s  ×  %s ; deepest at frame %s, depth %.0f%% (about %.3g m), %d/%d sample frames reach 4%%, final-frame depth %.0f%%"
                     % (i, r["a"], r["b"], r["worst"], 100 * r["max_depth_frac"], r["max_depth_m"], r["n_frames"],
                        pr.get("frames_checked") or 24, 100 * r["final_depth_frac"])
                     + ("; two parts inside the same actor" if r.get("within_actor") else ""))
        for fn in r.get("images") or []:
            p = os.path.join(cdir, "aclip3", fn)
            if os.path.isfile(p):
                kind = fn.rsplit("_", 1)[1][:-4]
                imgs.append(("p%d %s frame %s" % (i, kind, r["worst"]), base64.b64encode(open(p, "rb").read()).decode()))
    if not imgs:
        return dict(base, sev="n/a", factor=1.0, probe_error="no image rendered for the candidate pairs", pairs=[summary(r) for r in pairs])
    lines.append("\nJudge the scene-level severity according to the system rubric and output the required JSON.")
    t0 = time.time()
    parsed, errs = vlm_judge.vote_call(model, qid, imgs, "\n".join(lines), parse, system=RUBRIC, votes=votes)
    if not parsed:
        return dict(base, error="all_votes_failed: %s" % " | ".join(errs)[:400], pairs=[summary(r) for r in pairs])
    vs = [p["sev"] for p in parsed]
    sev = ORDER[sorted(ORDER.index(v) for v in vs)[len(vs) // 2]]
    note = next((p["note"] for p in parsed if p["sev"] == sev and p["note"]), "")
    return dict(base, sev=sev, factor=LEVELS[sev], votes=vs, n_votes=len(vs), note=note, vlm_seconds=round(time.time() - t0, 1),
                pairs=[summary(r) for r in pairs])


def check(qid, cdir, model, votes, instruction=""):
    blend = os.path.join(cdir, "model_orig.blend")
    if not os.path.isfile(blend):
        blend = os.path.join(cdir, "model.blend")
    pr, err = probe(cdir, blend)
    if pr is None:
        return {"sev": "n/a", "factor": 1.0, "probe_error": err}
    return judge(qid, cdir, pr, model, votes, instruction)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--slug", required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--qid", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--votes", type=int, default=3)
    ap.add_argument("--out")
    a = ap.parse_args()
    try:
        ins = json.load(open(os.path.join(EENV, "instructions.json"), encoding="utf-8")).get(a.qid, "")
    except Exception:  # noqa: BLE001
        ins = ""
    try:
        res = check(a.qid, os.path.join(a.root, a.qid), a.model, a.votes, ins)
    except Exception as e:  # noqa: BLE001
        res = {"error": repr(e)[:300]}
    out = a.out or os.path.join(EENV, "anim_clip_verdicts_%s.json" % a.slug)
    json.dump({"_doc": __doc__.strip().splitlines()[0], "levels": LEVELS, "cases": {a.qid: res}},
              open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("anim_clip %s: %s" % (a.qid, res.get("error") or res.get("probe_error") or res.get("sev")))
    sys.exit(3 if res.get("error") else 0)


if __name__ == "__main__":
    main()
