#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""动作完成度判定 (V3.1.8-dev, 11-26): 题面要求的动作有没有"做完"。独立乘法因子。
动机: 现有 anim_checks 多数只问"有没有做 X"(举手了没有), 不问 X 做没做完(举了手但没挥、跳了没落地、门开到一半、
动作做到一半时间轴就结束了)。用户 11.23 标注 deepseek q00603"动作没做完"。
做法: act_probe.py 在 Blender 里沿时间轴稠密采样, 给活动曲线、末帧是否还在动、关键帧是否超出 frame_end、
每段时间最活跃的部件; 再把题面 + 这张时间表 + 动画层已渲的接触表(全景 sheet_*.png, 主体近景 subject_*.png)
交给 VLM: 先按题面列出动作, 逐条判 done / partial / absent, 再给场景级严重度。absent(完全没做)由 anim_checks 负责,
这里不计, 避免重复扣分。3 票取中位数。
  none 1.0 / minor .92 / moderate .8 / severe .65
  - 静态题(没有运动) / 题面没有动作: none, 不调 VLM;  probe 失败: n/a 不罚;  VLM 全票失败: error (缺判, 不出分)
用法: act_check.py --slug S --root ROOT --qid Q --model M [--votes 3]  写 <EENV>/act_verdicts_<slug>.json
"""
import argparse, base64, json, os, re, subprocess, sys, time

EENV = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, EENV)
import vlm_judge  # noqa: E402

BLENDER = os.environ.get("BLENDER_BIN", "/opt/blender/blender")
LEVELS = {"none": 1.0, "minor": 0.92, "moderate": 0.8, "severe": 0.65}
ORDER = ["none", "minor", "moderate", "severe"]

RUBRIC = """You are a strict 3D animation reviewer. Someone used a text instruction to have a generative model make an animation in Blender. You judge only one thing: is the action the instruction requires **completed**.
Do not judge modeling, materials, camera work, or whether the action looks good (other reviewers handle those).

You receive:
- the original instruction;
- contact sheets rendered by the animation layer from uniformly sampling the .blend timeline: sheet_* is the wide view, subject_* is the subject close-up (if any), row-major, each cell corresponding to the frame number listed in the user text;
  the yellow arrow at the top-left of a close-up cell is that cell's subject-wide motion direction; a single dot = almost not moving;
- a deterministic timeline: the timeline split into segments, each segment's activity (relative to the clip's high level, 1 ≈ the busiest stretch) and the 3 most active parts (bone names/object names) with their relative speed;
  and whether it is still moving near the end (end_speed_ratio, above 0.3 means still clearly moving at the end), and whether keyframes extend past frame_end (after_end_ratio).

Steps:
1. List the required actions from the instruction (only actions/events, in instruction order, usually 1-6; incidental follow-through like hair/cloth sway is not listed).
2. Judge each:
   - done   : the action is shown completely from start to finish, reaching the end state described by the instruction (wave = hand raised and swung left-right at least one round-trip; jump = leave the ground then land;
              open door = door opens to a clearly open position; walk to a place = arrive; pick up = the object leaves its support surface and follows the hand);
   - partial: the action started but is not finished: only the wind-up pose (raised hand but didn't swing, crouched but didn't jump, reached but didn't grasp), amplitude far short of the instruction,
              the action is truncated by the timeline (still mid-way at the last frame; judge using end_speed_ratio / after_end_ratio and the last few cells);
   - absent : the action is not visible at all (deducted by another reviewer; only recorded here).
   When the timeline and images conflict, the image wins; the timeline is used to confirm "which part is moving during a given stretch".
3. Scene-level severity (only counted from partial and truncation, absent not counted):
   - none    : all performed actions are complete;
   - minor   : one minor/detail action not finished (faint smile, half a nod), main actions complete;
   - moderate: one major action not finished, or the animation ends mid-way through a major action;
   - severe  : two or more major actions not finished, or most of the action sequence stops half-way.
Output requirement: output only one JSON object, no extra text, no markdown fences:
{"actions":[{"act":"action (short description)","status":"done|partial|absent","why":"basis: which cells/time range showed what"}],
 "truncated":true|false,"sev":"none|minor|moderate|severe","note":"one-sentence summary"}"""


def parse(txt):
    m = re.search(r"\{.*\}", txt or "", re.S)
    if not m:
        return None
    try:
        d = json.loads(m.group(0))
    except Exception:  # noqa: BLE001
        return None
    sev = str(d.get("sev", "")).lower().strip()
    acts = d.get("actions") if isinstance(d.get("actions"), list) else []
    if sev not in LEVELS:
        return None
    return {"sev": sev, "truncated": bool(d.get("truncated")), "note": str(d.get("note", ""))[:300],
            "actions": [{k: str(a.get(k, ""))[:200] for k in ("act", "status", "why")} for a in acts[:8] if isinstance(a, dict)]}


def probe(cdir, blend, timeout=1500):
    out = os.path.join(cdir, "act.json")
    try:
        r = subprocess.run([BLENDER, "--background", blend, "--python", os.path.join(EENV, "act_probe.py"), "--", out],
                           capture_output=True, text=True, timeout=timeout)
        tail = (r.stdout + r.stderr)[-300:]
    except subprocess.TimeoutExpired:
        tail = "timeout %ss" % timeout
    return (json.load(open(out)), None) if os.path.isfile(out) else (None, tail)


def timeline_text(pr):
    L = ["# MOTION TIMELINE (act_probe, scene frame %s-%s, keyframes %s-%s, %d sampled frames, %d moving parts)"
         % (pr.get("frame_start"), pr.get("frame_end"), pr.get("key_lo"), pr.get("key_hi"), pr.get("n_samples", 0),
            pr.get("n_moving_parts", 0)),
         "active range f%s-f%s; static share after last frame %s; end_speed_ratio %s; after_end_ratio %s"
         % (pr.get("active_lo"), pr.get("active_hi"), pr.get("tail_static_frac"), pr.get("end_speed_ratio"), pr.get("after_end_ratio"))]
    for b in pr.get("bins") or []:
        L.append("  f%d-f%d  activity %.2f  | %s" % (b["f"][0], b["f"][1], b["act"], ", ".join("%s %.2f" % (k, v) for k, v in b["top"])))
    return "\n".join(L)


def judge(qid, cdir, pr, model, votes, instruction=""):
    base = {k: pr.get(k) for k in ("active_lo", "active_hi", "tail_static_frac", "end_speed_ratio", "after_end_ratio", "key_hi", "frame_end")}
    if pr.get("static"):
        return dict(base, sev="none", factor=1.0, note="no motion on the timeline, action completeness not judged")
    try:
        a = json.load(open(os.path.join(cdir, "anim.json")))
    except Exception:  # noqa: BLE001
        a = {}
    imgs, lines = [], ["# TASK — the original instruction for this case:", instruction.strip() or "(none)", ""]
    sheets = [("wide", s) for s in a.get("sheets") or []] + [("subject close-up", s) for s in (a.get("subject") or {}).get("sheets") or []]
    for kind, s in sheets:
        p = os.path.join(cdir, "anim", s["file"])
        if os.path.isfile(p):
            imgs.append(("%s %s" % (kind, s["file"]), base64.b64encode(open(p, "rb").read()).decode()))
            lines.append("%s %s: frames %s" % (kind, s["file"], s.get("frames")))
    if not imgs:
        return dict(base, sev="n/a", factor=1.0, probe_error="animation layer has no contact sheet")
    lines += ["", timeline_text(pr), "", "Judge each item according to the system rubric and output the required JSON."]
    t0 = time.time()
    parsed, errs = vlm_judge.vote_call(model, qid, imgs, "\n".join(lines), parse, system=RUBRIC, votes=votes)
    if not parsed:
        return dict(base, error="all_votes_failed: %s" % " | ".join(errs)[:400])
    vs = [p["sev"] for p in parsed]
    sev = ORDER[sorted(ORDER.index(v) for v in vs)[len(vs) // 2]]
    pick = next(p for p in parsed if p["sev"] == sev)
    return dict(base, sev=sev, factor=LEVELS[sev], votes=vs, n_votes=len(vs), note=pick["note"], actions=pick["actions"],
                truncated=pick["truncated"], vlm_seconds=round(time.time() - t0, 1))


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
    out = a.out or os.path.join(EENV, "act_verdicts_%s.json" % a.slug)
    json.dump({"_doc": __doc__.strip().splitlines()[0], "levels": LEVELS, "cases": {a.qid: res}},
              open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("act %s: %s" % (a.qid, res.get("error") or res.get("probe_error") or res.get("sev")))
    sys.exit(3 if res.get("error") else 0)


if __name__ == "__main__":
    main()
