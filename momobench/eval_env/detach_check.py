#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""部件脱离判定 (V3.1.8-dev, 11-26): 贴在角色身上的刚体件(头盔/眼睛/纽扣/手持工具等单独物体)在动画里没跟着身体走。
动机: 5k_skin 只看带骨架修改器的网格; 没绑骨、也没挂到骨头上的独立部件, 角色一动就留在原地, 现有检查都看不到。
做法: detach_probe.py (Blender, 确定性) 找候选: 静息时贴着蒙皮网格、自身无动画/约束、不挂骨头、也不靠在别的静止物体上,
  按最近蒙皮顶点的主骨预测它该在的位置, 偏差 > .06 角色尺寸且跟随不到一半 = 候选; 每个候选渲首帧/偏差最大帧(候选染红)。
  没有候选: none, 不调 VLM。有候选: 题面 + 图交 VLM 判 defect(本该跟着身体的部件掉队/悬空) / ok(故意分开: 放下、扔出、
  环境物件、标记), 3 票多数。任一候选 defect -> level detached -> 可用性至少 flawed (score_engine SCORE_DETACH)。
  probe 失败: n/a 不罚; VLM 全票失败: error (缺判)。
用法: detach_check.py --slug S --root ROOT --qid Q --model M [--votes 3]  写 <EENV>/detach_verdicts_<slug>.json
"""
import argparse, base64, io, json, os, re, subprocess, sys, time

EENV = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, EENV)
import vlm_judge  # noqa: E402

BLENDER = os.environ.get("BLENDER_BIN", "/opt/blender/blender")
MAXC = 4

RUBRIC = """You are a strict 3D animation reviewer. The program found that some parts on a character/machine (red in the images: standalone small objects, or the piece of a skinned mesh that has no bone weights) do not follow the body during the animation.
Each candidate has one image: left = the animation's first frame, right = the frame of maximum deviation; only this character/machine (grey) and the candidate part (red) are shown.
Judge each candidate:
- defect: this part should be part of the character or worn/held on it all along (helmet, hat, eyes, hair chunk, clothing attachment, button, backpack, a tool held in hand throughout, a hose/cable/guard that follows the machine, etc.),
  and in the right image it lags behind, floats, or stays in place, separated from the body;
- ok: separating is reasonable: an object the instruction requires to be put down/thrown/dropped, a prop or environment object that was beside it to begin with, a ground marker, or in the right image it is actually still attached to the body.
When unsure, judge ok.
Output only one JSON object, no extra text, no markdown fences:
{"cands":[{"k":candidate index,"kind":"defect|ok","why":"one sentence"}]}"""


def parse_for(ks):
    def parse(txt):
        m = re.search(r"\{.*\}", txt or "", re.S)
        if not m:
            return None
        try:
            d = json.loads(m.group(0))
        except Exception:  # noqa: BLE001
            return None
        out = {}
        for c in d.get("cands") or []:
            try:
                k = int(c.get("k"))
            except Exception:  # noqa: BLE001
                continue
            kind = str(c.get("kind", "")).lower().strip()
            if k in ks and kind in ("defect", "ok"):
                out[k] = {"kind": kind, "why": str(c.get("why", ""))[:160]}
        return out if set(out) == set(ks) else None
    return parse


def pair(a, b):
    from PIL import Image
    A, B = Image.open(a).convert("RGB"), Image.open(b).convert("RGB")
    S = Image.new("RGB", (A.width + B.width + 6, max(A.height, B.height)), (20, 20, 20))
    S.paste(A, (0, 0))
    S.paste(B, (A.width + 6, 0))
    buf = io.BytesIO()
    S.save(buf, "PNG")
    return base64.b64encode(buf.getvalue()).decode()


def check(qid, cdir, model, votes, instruction=""):
    blend = os.path.join(cdir, "model_orig.blend")
    if not os.path.isfile(blend):
        blend = os.path.join(cdir, "model.blend")
    out = os.path.join(cdir, "detach.json")
    if os.path.exists(out):
        os.remove(out)
    try:
        r = subprocess.run([BLENDER, "--background", blend, "--python", os.path.join(EENV, "detach_probe.py"), "--", cdir],
                           capture_output=True, text=True, timeout=1800)
        tail = (r.stdout + r.stderr)[-300:]
    except subprocess.TimeoutExpired:
        tail = "timeout"
    if not os.path.isfile(out):
        return {"level": "n/a", "probe_error": tail}
    p = json.load(open(out))
    base = {"n_cands": p.get("n_cands"), "arms": [{k: a.get(k) for k in ("arm", "cands")} for a in p.get("arms", [])]}
    det = [c for c in p.get("detached", []) if len(c.get("shots") or []) == 2][:MAXC]
    if not det:
        return dict(base, level="none", note="no part lags behind the body")
    imgs, lines = [], ["# TASK — the original instruction for this case:", instruction.strip()[:1500] or "(none)", ""]
    for k, c in enumerate(det):
        imgs.append(("candidate %d" % k, pair(*[os.path.join(cdir, "detach", s) for s in c["shots"]])))
        what = ("in object %s, %d vertices (%.0f%%) have no bone weights, the red is this piece" % (c["obj"], c["n_unw"], 100 * c["frac"])
                if c.get("kind") == "unweighted" else "object %s" % c["obj"])
        lines.append("candidate %d: %s, should follow bone %s/%s, right-image frame %d, deviation %.0f%% of character size (following the bone it should move %.0f%%)"
                     % (k, what, c["arm"], c["bone"], c["f_worst"], 100 * c["err"], 100 * c["mov"]))
    lines += ["", "Judge each candidate defect / ok and output the required JSON."]
    ks = list(range(len(det)))
    t0 = time.time()
    parsed, errs = vlm_judge.vote_call(model, qid, imgs, "\n".join(lines), parse_for(ks), system=RUBRIC, votes=votes)
    if not parsed:
        return dict(base, error="all_votes_failed: %s" % " | ".join(errs)[:400])
    per = []
    for k, c in enumerate(det):
        nd = sum(1 for v in parsed if v[k]["kind"] == "defect")
        dfc = nd * 2 > len(parsed)
        why = next((v[k]["why"] for v in parsed if (v[k]["kind"] == "defect") == dfc), "")
        per.append({"obj": c["obj"], "kind": c.get("kind", "part"), "bone": c["bone"], "err": c["err"], "mov": c["mov"], "f": c["f_worst"],
                    "defect_votes": nd, "defect": dfc, "why": why})
    bad = [x for x in per if x["defect"]]
    return dict(base, level="detached" if bad else "none", cands=per, n_votes=len(parsed),
                reason="; ".join("%s(f%d): %s" % (x["obj"], x["f"], x["why"]) for x in bad)[:300],
                vlm_seconds=round(time.time() - t0, 1))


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
    out = a.out or os.path.join(EENV, "detach_verdicts_%s.json" % a.slug)
    json.dump({"_doc": __doc__.strip().splitlines()[0], "cases": {a.qid: res}},
              open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("detach %s: %s" % (a.qid, res.get("error") or res.get("probe_error") or res.get("level")))
    sys.exit(3 if res.get("error") else 0)


if __name__ == "__main__":
    main()
