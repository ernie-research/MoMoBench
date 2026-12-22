#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""夹爪作业姿态规则 (V3.1.8-dev, 11-25): rubric.anim_checks 里"夹爪/爪子朝向、对准、落到工件上"的条目, 实测夹爪斜着戳向作业面时判 0.
VLM 在 384px 抽检格里看夹爪只有十几像素, 斜 45° 侧躺在台面上夹(glm-flash q00277)也判"朝向工作点"。
grip_probe.py 在 Blender 里找 >=2 根手指/夹口骨, 腕点 W = 共同父骨头部, 指尖中点 F; 在两指开合的帧里,
F 贴近某个非机器人表面(距离 < 0.6 倍夹爪长)时量:
  tilt  = 夹爪轴 F-W 与竖直向下的夹角 (0 = 从上往下夹; 90 = 水平侧夹)
  alpha = 夹爪轴与最近接触面法线的夹角(不分正反, 0..90)
  oblique : tilt 中位数在 [40, 78] 且 alpha 中位数 >= 20 (既不是正上方下探、也不是水平侧夹、也不正对所触的面)  -> 0
  其余 (正对作业面 / 没有手指骨 / 夹爪没开合 / 开合时没贴近任何表面)                                  -> 沿用 VLM
用法: grip_check.py --slug S --root ROOT --qid Q   写 <EENV>/grip_verdicts_<slug>.json
"""
import argparse, json, os, re, subprocess, sys

EENV = os.path.dirname(os.path.abspath(__file__))
BLENDER = os.environ.get("BLENDER_BIN", "/opt/blender/blender")
TILT_LO, TILT_HI, ALPHA_MIN = 40.0, 78.0, 20.0
IDR = re.compile(r"grip|claw|jaw|pincer|effector|prong|tong|grab|grasp", re.I)
ACT = re.compile(r"\b(fac\w*|point\w*|toward|approach\w*|orient\w*|across|onto|aim\w*|square|perpendicular|align\w*)\b", re.I)
# 动物下颌/爪子、手持物件的"握把"不归这里
NOT_GRIP = re.compile(r"mouth|hinge|lower jaw|dragon|bite|teeth|beak|paw|crab|lobster|animal|creature|\bcat\b|\bdog|bird|talon"
                      r"|hand\b|hands\b|palm|weapon|gun|sword|pistol|scanner|holding|held", re.I)


def is_grip_check(c):
    t = c["id"] + " " + c.get("desc", "")
    return c.get("kind") != "timing" and bool(IDR.search(c["id"])) and bool(ACT.search(t)) and not NOT_GRIP.search(t)


def grip_verdict(p):
    if p.get("note") or p.get("tilt_med") is None:
        return (p.get("note") or "no_contact"), None
    if TILT_LO <= p["tilt_med"] <= TILT_HI and (p.get("alpha_med") or 0) >= ALPHA_MIN:
        return "oblique", 0
    return "square", None


REASON = {"oblique": "measured: the gripper jabs obliquely at the work surface while opening/closing; gripper axis deviates %.0f° from vertical and %.0f° from the contacted surface normal (neither straight-down nor a horizontal side grasp)",
          "square": "measured: the gripper faces the work surface squarely when opening/closing; this item falls back to the VLM", "no_finger_bones": "no finger/jaw bone found; this item falls back to the VLM",
          "no_gripper_motion": "the finger bones do not open/close; this item falls back to the VLM", "op_in_air": "opening/closing does not approach any surface; this item falls back to the VLM",
          "no_contact": "contact surface cannot be measured; this item falls back to the VLM"}


def check(qid, cdir, rubric):
    chk = [c for c in (rubric.get("cases", {}).get(qid, {}).get("anim_checks") or []) if is_grip_check(c)]
    if not chk:
        return {"checks": {}, "note": "this task has no gripper-orientation item"}
    blend = os.path.join(cdir, "model_orig.blend")
    if not os.path.isfile(blend):
        blend = os.path.join(cdir, "model.blend")
    out = os.path.join(cdir, "grip.json")
    r = subprocess.run([BLENDER, "--background", blend, "--python", os.path.join(EENV, "grip_probe.py"), "--", out],
                       capture_output=True, text=True, timeout=1800)
    if r.returncode != 0 or not os.path.isfile(out):
        return {"error": "grip_probe rc=%s: %s" % (r.returncode, (r.stdout + r.stderr)[-300:])}
    p = json.load(open(out))
    rule, v = grip_verdict(p)
    info = {k: p.get(k) for k in ("fingers", "wrist", "tilt_med", "alpha_med", "surf", "grip_len", "gap_range")}
    reason = REASON[rule] % (p["tilt_med"], p["alpha_med"]) if rule == "oblique" else REASON.get(rule, rule)
    return {"rule": rule, "info": info, "reason": reason, "checks": {c["id"]: v for c in chk}}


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
        res = {"error": repr(e)[:300]}
    out = a.out or os.path.join(EENV, "grip_verdicts_%s.json" % a.slug)
    json.dump({"_doc": __doc__.strip().splitlines()[0], "cases": {a.qid: res}},
              open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("grip_check %s: %s" % (a.qid, res.get("error") or res.get("rule") or res.get("note")))
    sys.exit(3 if res.get("error") else 0)


if __name__ == "__main__":
    main()
