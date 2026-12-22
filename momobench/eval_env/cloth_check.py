#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""布件戳穿上方的顶 (V3.1.8-dev, 2026-11-26): 门帘/帐篷布/旗面等软件 从屋顶或横梁里戳出去 (门帘没裁到屋顶斜面、
被风吹起的帘子穿过帐篷顶、条纹片斜插穿过篷布). 静态穿模判官看全景分不出这种薄片小穿插 (deepseek q06129 判 none).
anchor_probe.py (确定性, Blender) 对名字是布类、形状是片的件: 向上射线命中最多的别的物体 = 顶;
逐采样帧找 顶点向下先打到顶 (在顶面之上) 且悬空 (eps 内不贴别的物体) 的顶点, 并要求该帧布面与顶面确实相交.
候选: 这种帧 >= max(3, 10%) 且该帧这类顶点 >= 5%、高出顶面 > 10% 布件尺寸. 每题最多 3 个候选 (不同的顶优先),
cloth_shot.py 渲染 布件+顶 两个物体 4 个方位, 交 VLM 3 票定级 none / minor / moderate, 与静态/动画穿模取更重的一级
(穿模乘数同档 minor .9 / moderate .75). 没候选: none, 不调 VLM; probe 崩溃: n/a (不罚); VLM 全票失败: error (缺判).
用法: cloth_check.py --slug S --root ROOT --qid Q --model M [--votes 3] [--out F]
"""
import argparse, base64, json, os, re, subprocess, sys, time

EENV = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, EENV)
BLENDER = os.environ.get("BLENDER_BIN", "/opt/blender/blender")
LEVELS = {"none": 1.0, "minor": 0.9, "moderate": 0.75}
TOP = 3
SYSTEM = """You are the clipping reviewer of a 3D scene. The model under test built a scene and animation in Blender from the instruction.
A deterministic detector found that some cloth-like thin part (curtain, tent fabric, flag face, striped panel, etc.) has a portion sticking out beyond the object above it (roof/awning/beam/tent body),
and the two intersect at this frame. For each candidate you are given 4 close-up views showing only these two objects (Workbench material colors, three oblique angles + one high top-down), with measured data in the text.
Judge whether this is a clipping / badly-cut defect **that the audience can see**:
- moderate: the cloth part clearly pokes a large piece out of the roof face/beam (a curtain rising above the roof slope, a curtain through the awning, a striped panel cutting diagonally through the awning), visible in the final render;
- minor: only a small corner shows above the roof face, or it only slightly passes through on a few frames, not very noticeable from afar;
- none: it is actually normal structure (cloth hung behind/resting on the beam, binding, multiple cloth layers stacked, flag faces offset from each other), or the image shows no interpenetration. When unsure, judge none.
Output only one JSON object, no extra text, no markdown fences:
{"sev":"none|minor|moderate","cand":"the worst candidate (c0/c1/...), empty when none","note":"one sentence: what you saw, why you judged so"}"""


def png_b64(p):
    return base64.b64encode(open(p, "rb").read()).decode()


def flagged(p):
    return len(p["poke_frames"]) >= max(3, 0.1 * p["n_frames"]) and p["poke_max"] >= 0.05 and p["poke_h"] > 0.1


def candidates(probe):
    fl = sorted((p for p in probe.get("parts", []) if flagged(p)), key=lambda p: -p["poke_max"] * p["poke_h"])
    out, roofs = [], set()
    for p in fl:                      # 不同的顶优先, 同一顶下的多片只取最重的一片
        if p["roof"] not in roofs:
            out.append(p)
            roofs.add(p["roof"])
    out += [p for p in fl if p not in out]
    return out[:TOP], len(fl)


def blend_of(cdir):
    b = os.path.join(cdir, "model_orig.blend")
    return b if os.path.isfile(b) else os.path.join(cdir, "model.blend")


def blender(blend, script, args, timeout):
    return subprocess.run([BLENDER, "--background", blend, "--python", os.path.join(EENV, script), "--"] + args,
                          capture_output=True, text=True, timeout=timeout)


def parse(txt):
    m = re.search(r"\{.*\}", txt or "", re.S)
    if not m:
        return None
    try:
        d = json.loads(m.group(0))
    except Exception:  # noqa: BLE001
        return None
    v = str(d.get("sev", "")).lower().strip()
    return {"sev": v, "cand": str(d.get("cand", ""))[:8], "note": str(d.get("note", ""))[:300]} if v in LEVELS else None


def judge(qid, cdir, model, votes, instruction):
    t0 = time.time()
    blend, pj = blend_of(cdir), os.path.join(cdir, "cloth.json")
    if os.path.exists(pj):
        os.remove(pj)
    r = blender(blend, "anchor_probe.py", [pj], 1800)
    if not os.path.isfile(pj):
        return {"sev": "n/a", "factor": None, "probe_error": "rc=%s: %s" % (r.returncode, (r.stdout + r.stderr)[-300:])}
    probe = json.load(open(pj))
    cands, nfl = candidates(probe)
    base = {"n_cloth": len(probe.get("parts", [])), "n_flagged": nfl, "probe_seconds": round(time.time() - t0, 1),
            "cands": [{"part": p["name"], "roof": p["roof"], "poke_max": p["poke_max"], "poke_h": p["poke_h"],
                       "frames": len(p["poke_frames"]), "n_frames": p["n_frames"]} for p in cands]}
    if not cands:
        return dict(base, sev="none", factor=1.0, note="no cloth-like thin part pokes out of the object above it")
    sd = os.path.join(cdir, "cloth_shots")
    os.makedirs(sd, exist_ok=True)
    shots = [{"tag": "c%d" % i, "frame": p["poke_frames"][len(p["poke_frames"]) // 2], "part": p["name"], "roof": p["roof"]}
             for i, p in enumerate(cands)]
    spec = os.path.join(sd, "spec.json")
    json.dump({"shots": shots}, open(spec, "w"))
    r = blender(blend, "cloth_shot.py", [spec, os.path.join(sd, "s")], 1800)
    lab = ("oblique 1", "oblique 2", "oblique 3", "high top-down")
    imgs = []
    for i, s in enumerate(shots):
        for j in range(4):
            f = os.path.join(sd, "s_c%d_%d.png" % (i, j))
            if os.path.isfile(f):
                imgs.append(("c%d frame %d %s" % (i, s["frame"], lab[j]), png_b64(f)))
    if not imgs:
        return dict(base, sev="n/a", factor=None, probe_error="close-up render failed: %s" % (r.stdout + r.stderr)[-300:])
    lines = ["# instruction (%s)" % qid, (instruction or "").strip()[:1500] or "(none)", "", "# candidates (%d parts of this kind in total):" % nfl]
    lines += ["  - c%d: cloth part %s, the roof above %s, frame %d; %d/%d sample frames have >=5%% of vertices hanging above the roof face, at most %.0f%% of vertices, up to %.0f%% of the cloth part's size above the roof face"
              % (i, p["name"], p["roof"], shots[i]["frame"], len(p["poke_frames"]), p["n_frames"], 100 * p["poke_max"], 100 * p["poke_h"])
              for i, p in enumerate(cands)]
    lines.append("\nJudge according to the system rubric and output the required JSON.")
    import vlm_judge
    parsed, errs = vlm_judge.vote_call(model, qid, imgs, "\n".join(lines), parse, system=SYSTEM, votes=votes)
    if not parsed:
        return dict(base, error="all_votes_failed: %s" % " | ".join(errs)[:400])
    order = list(LEVELS)
    vs = sorted((p["sev"] for p in parsed), key=order.index)
    sev = vs[len(vs) // 2]               # 中位档
    pk = next((p for p in parsed if p["sev"] == sev and p["note"]), {})
    res = dict(base, sev=sev, factor=LEVELS[sev], votes=[p["sev"] for p in parsed], note=pk.get("note", ""),
               vlm_seconds=round(time.time() - t0, 1))
    if sev != "none":
        m = re.match(r"c(\d)", pk.get("cand", ""))
        c = cands[int(m.group(1))] if m and int(m.group(1)) < len(cands) else cands[0]
        res["reason"] = "%s pokes out of %s (%d parts of this kind); judge: %s" % (c["name"], c["roof"], nfl, res["note"])
    return res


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
        res = judge(a.qid, os.path.join(a.root, a.qid), a.model, a.votes, ins)
    except Exception as e:  # noqa: BLE001
        res = {"sev": "n/a", "factor": None, "probe_error": repr(e)[:300]}
    out = a.out or os.path.join(EENV, "cloth_verdicts_%s.json" % a.slug)
    json.dump({"_doc": __doc__.strip().splitlines()[0], "levels": LEVELS, "cases": {a.qid: res}},
              open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("cloth %s: %s %s" % (a.qid, res.get("error") or res.get("probe_error") or res.get("sev"), res.get("reason", "")))
    sys.exit(3 if res.get("error") else 0)


if __name__ == "__main__":
    main()
