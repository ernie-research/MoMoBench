#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""人形姿态错误: 关节反折 / 头扭到背后 (/ 挥手时手掌朝向交给 VLM 直接看).
pose_probe.py (确定性, Blender) 逐采样帧在骨骼层面量:
  肘/膝反折: 弯折 > 35° 且弯向偏离解剖学自然方向 > 120°, 帧数 >= max(3, 5%) 才算候选;
            前方 = 角色确实位移时取行进方向(走/跑), 否则退回静息髋向估计(左右大腿头连线叉Z, 不受脚外八/内八影响, 脚只定180°正负; 静态: 只作候选, 不硬判);
  扭头: 头骨相对胸骨的偏航 > 100° 或脸部件(眼/鼻/面罩)相对头骨中心偏到胸前方 100° 以外, 同样帧数门槛.
有候选才渲染近景 (pose_shot.py: Workbench 材质色, 只显示该角色; 全身+关注部位, 正面+侧面, 外加首帧全身参照, 1024px)
交 VLM 5 票多数判 fault / ok. 例外: 肘/膝双向弯折 (hinge_bidir) 是确定的反折, 规则直判 fault 不调 VLM.
fault -> score_engine (SCORE_POSE) 把可用性降到至少 flawed.
没有人形骨架 / 没候选: ok, 不调 VLM; probe 崩溃: n/a (不罚); VLM 全票失败: error (缺判, 不出分).
用法: pose_check.py --slug S --root ROOT --qid Q --model M [--votes 5] [--out F]
"""
import argparse, base64, json, os, re, subprocess, sys, time

EENV = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, EENV)
BLENDER = os.environ.get("BLENDER_BIN", "/opt/blender/blender")
TOP = 3
NSCAN = 6      # 巡检帧数: 骨骼数据最反常的 3 帧 + 均匀 3 帧 (11-26, 不再只靠阈值候选; 规则只负责挑帧, VLM 判)
SYSTEM = """You are the pose reviewer of a 3D character animation. The model under test made a rigged character animation in Blender from the instruction.
You receive two kinds of images (Workbench material-color renders, only this character shown):
- scan sheet scan: several frames picked from the whole animation (the frames where joint bend direction / head deflection is most abnormal in the bone data + evenly spaced frames), two cells per frame column: top = full-body front,
  bottom = full-body side, the frame number written in each cell's top-left; "front" = the side the character's chest faces, the estimate may be wrong, the image wins;
- candidate close-ups c0/c1/... (if any): frames where the deterministic detector measured a suspicious pose, four shots — full-body front/side + focus-part front/side — with measured data in the text;
plus a first-frame full-body reference. Look only at the character's own pose, and judge whether the whole animation contains **anatomical errors an audience can see at a glance**:
Judge fault (error):
- an elbow or knee bends the wrong way: forearm folds behind the upper arm, shin folds forward, like a joint mounted backwards, bending clearly (not a slight hyperextension near straight);
- an arm/leg twists like a wrung cloth (upper arm and forearm directions badly misaligned, palm or sole rotated to an impossible direction), or a limb folds at an impossible angle;
- the head turns behind or nearly behind the torso relative to the trunk (face toward the body's back), or the head/face parts are clearly misaligned/twisted relative to the body;
- the torso twists to an impossible degree (chest and pelvis facing nearly 180° apart);
- while crawling/planking the limbs support the body in a way impossible for a human (elbows propping backwards, knees landing backwards, the body flipped yet propped on upward-facing limbs);
- when raising/waving a hand the palm and thumb orientation is impossible for a human (thumb on the outer side, hand mounted left-right backwards), or the instruction asks to wave at someone yet the back of the hand clearly faces them
  and the whole action therefore looks wrong;
- a limb is so badly distorted/deformed that the audience would consider it broken.
Judge ok (normal):
- normal elbow/knee bends, raising to the side, waving, crouching, kneeling, crawling, any stylized/cartoon proportion; the character facing differs from the estimate but the pose is natural;
- special actions the instruction requires (looking back, handstand, acrobatics) within a reasonable range; joints merely near straight; hands too simple (no fingers/mitten) to tell orientation;
- unclear or occluded image preventing confirmation.
Judge fault if any one frame clearly shows an error above; when unsure, judge ok.
Output only one JSON object, no extra text, no markdown fences:
{"verdict":"fault|ok","cand":"which candidate (c0/c1/...) or scan frame (f<frame number>) when fault, else empty","note":"one sentence: which frame, what you saw, why you judged so"}"""
DESC = {"rev": "%s reverse bend: %d/%d sample frames bend >35° with bend direction deviating >120° from natural (max bend %s°)",
        "tw": "head turn (bone): %d/%d sample frames head-bone yaw >100° relative to chest (max %s°)",
        "ftw": "head turn (face part %s): %d/%d sample frames face part yaw >100° relative to chest front (first frame %s°, max %s°)"}
LIMB = {"arm": ("upperarm", "forearm", "arm/elbow"), "leg": ("thigh", "shin", "leg/knee")}


def png_b64(p):
    return base64.b64encode(open(p, "rb").read()).decode()


def mid(xs):
    return xs[len(xs) // 2]


def candidates(pose, instruction):
    out = []
    for a in pose.get("arms", []):
        B, fw, ch = a.get("bones", {}), a.get("fw"), a.get("bones", {}).get("chest_C")
        base = {"arm": a["arm"], "fw": fw, "chest": ch, "moving": a.get("moving"), "fw_src": a.get("fw_src")}
        for k, v in sorted(a.get("limbs", {}).items()):
            if v["rev_frames"] and v["rev"] >= max(3, 0.05 * v["n"]):
                kind, s = k.split("_")
                u, l, nm = LIMB[kind]
                ks = [(r[k][0], r["f"]) for r in a.get("rows", []) if k in r and r[k][0] > 35 and r[k][1] > 120]
                out.append(dict(base, kind="rev", prio=0, frame=max(ks)[1] if ks else mid(v["rev_frames"]), focus=[B.get("%s_%s" % (u, s)), B.get("%s_%s" % (l, s))],
                                desc=DESC["rev"] % ({"L": "L", "R": "R"}[s] + " " + nm, v["rev"], v["n"], v["bend_max"])))
        h = a.get("head", {})
        foc = [B.get("head_C"), ch]
        if h.get("twist_frames") and h.get("twist", 0) >= max(3, 0.05 * h.get("n", 1)):
            out.append(dict(base, kind="tw", prio=1, frame=mid(h["twist_frames"]), focus=foc,
                            desc=DESC["tw"] % (h["twist"], h["n"], h["yaw_max"])))
        elif h.get("ftwist_frames") and h.get("ftwist", 0) >= max(3, 0.05 * h.get("fn", 1)):
            out.append(dict(base, kind="ftw", prio=2, frame=mid(h["ftwist_frames"]), focus=foc,
                            desc=DESC["ftw"] % ("/".join(a.get("face_objs", [])[:4]), h["ftwist"], h["fn"], h.get("fyaw0"), h.get("fyaw_max"))))
        # palm-backward deterministic candidate removed (2026-12-07): it fired on nearly every model
        # (no discriminative power) and only produced noisy close-up calls. Waving-hand orientation is
        # still judged by the VLM from the images; it is no longer gated by a geometric candidate.
    out.sort(key=lambda c: c["prio"])
    for c in out:
        c["focus"] = [b for b in c["focus"] if b]
    return out[:TOP], pose.get("fs", 1)


def hinge_bidir(pose):
    """肘/膝只能往一个方向弯: 同一关节在动画里既有 > 45° 的向前弯、又有 > 45° 的向后弯 (弯向在上段骨自身坐标系里相差 > 120°),
    两个方向各 >= max(3, 3%) 个采样帧 -> 其中一个方向一定是反折. 与身体前方估计、骨骼 roll 无关, 直接判 fault 不调 VLM.
    (11-26 42 个人形 trial: 只有 gpt-5.6-sol.codex q01270 双臂命中, 标注"手臂处于不可能的状态"; 其余 41 个两方向之一为 0 帧)"""
    hits = []
    for a in pose.get("arms", []):
        rows = a.get("rows", [])
        for k in ("arm_L", "arm_R", "leg_L", "leg_R"):
            xs = [(r["f"], r[k]) for r in rows if k in r]
            fw = [(f, x[0]) for f, x in xs if x[0] > 45 and x[1] < 60]
            bk = [(f, x[0]) for f, x in xs if x[0] > 45 and x[1] > 120]
            if min(len(fw), len(bk)) >= max(3, 0.03 * len(xs)):
                kind, s = k.split("_")
                hits.append({"arm": a["arm"], "limb": k, "n": len(xs), "n_a": len(fw), "n_b": len(bk),
                             "f_a": max(fw, key=lambda t: t[1])[0], "f_b": max(bk, key=lambda t: t[1])[0],
                             "max_a": max(b for _, b in fw), "max_b": max(b for _, b in bk),
                             "desc": "%s %s bidirectional bend: bends >45° one way for %d frames (max %.0f°, frame %d), bends >45° the opposite way for %d frames (max %.0f°, frame %d), %d sample frames total"
                                     % ({"L": "L", "R": "R"}[s], LIMB[kind][2], len(fw), max(b for _, b in fw), max(fw, key=lambda t: t[1])[0],
                                        len(bk), max(b for _, b in bk), max(bk, key=lambda t: t[1])[0], len(xs))})
    return hits


def oddness(r):
    """单帧反常度 (连续值, 只用于挑巡检帧): 肢体 弯折x弯向偏离, 头部偏航 / 脸部件偏航变化 / 头相对胸转角。"""
    o = 0.0
    for k in ("arm_L", "arm_R", "leg_L", "leg_R"):
        v = r.get(k)
        if v:
            o = max(o, min(v[0], 120) / 90.0 * min(v[1], 180) / 180.0)
    return max(o, abs(r.get("yaw", 0)) / 120.0, (r.get("rel") or 0) / 150.0)


def scan_frames(a, fs):
    rows = [r for r in a.get("rows", []) if "f" in r]
    if len(rows) < 4:
        return []
    f0 = rows[0].get("fyaw")
    sc = sorted(rows, key=lambda r: -max(oddness(r), abs((r.get("fyaw") or 0) - (f0 or 0)) / 120.0 if f0 is not None else 0))
    gap = max(2, (rows[-1]["f"] - rows[0]["f"]) * 0.08)
    pick = []
    for r in sc:
        if len(pick) >= NSCAN // 2:
            break
        if all(abs(r["f"] - p) >= gap for p in pick):
            pick.append(r["f"])
    for q in (1 / 6, 3 / 6, 5 / 6):
        f = rows[int(q * (len(rows) - 1))]["f"]
        if len(pick) < NSCAN and all(abs(f - p) >= gap / 2 for p in pick):
            pick.append(f)
    return sorted(pick)


def scan_sheet(sd, tag, frames, out):
    """s_<tag><k>_{0,1}.png -> 一张 2 行 x N 列的巡检表 (每格 240, 左上角帧号)。返回是否成功。"""
    from PIL import Image, ImageDraw
    cols = []
    for k, f in enumerate(frames):
        ims = [os.path.join(sd, "s_%s%d_%d.png" % (tag, k, j)) for j in (0, 1)]
        if all(os.path.isfile(p) for p in ims):
            cols.append((f, [Image.open(p).convert("RGB").resize((240, 240)) for p in ims]))
    if not cols:
        return False
    W = Image.new("RGB", (240 * len(cols), 480), (40, 40, 40))
    d = ImageDraw.Draw(W)
    for i, (f, ims) in enumerate(cols):
        for j, im in enumerate(ims):
            W.paste(im, (240 * i, 240 * j))
            d.rectangle([240 * i, 240 * j, 240 * i + 70, 240 * j + 16], fill=(0, 0, 0))
            d.text((240 * i + 3, 240 * j + 3), "f%d %s" % (f, "front" if j == 0 else "side"), fill=(255, 255, 0))
    W.save(out)
    return True


def blend_of(cdir):
    b = os.path.join(cdir, "model_orig.blend")
    return b if os.path.isfile(b) else os.path.join(cdir, "model.blend")


def blender(blend, script, args, timeout):
    return subprocess.run([BLENDER, "--background", blend, "--python", os.path.join(EENV, script), "--"] + args,
                          capture_output=True, text=True, timeout=timeout)


def judge(qid, cdir, model, votes, instruction):
    t0 = time.time()
    blend, pj = blend_of(cdir), os.path.join(cdir, "pose.json")
    if os.path.exists(pj):
        os.remove(pj)
    r = blender(blend, "pose_probe.py", [pj], 1800)
    if not os.path.isfile(pj):
        return {"verdict": "n/a", "probe_error": "rc=%s: %s" % (r.returncode, (r.stdout + r.stderr)[-300:])}
    pose = json.load(open(pj))
    cands, fs = candidates(pose, instruction)
    base = {"n_arms": len(pose.get("arms", [])), "probe_seconds": round(time.time() - t0, 1),
            "cands": [{k: c[k] for k in ("kind", "arm", "frame", "desc")} for c in cands]}
    hb = hinge_bidir(pose)
    if hb:
        return dict(base, verdict="fault", rule="hinge_bidir", hinge=hb, note="rule auto-fault (no VLM call)",
                    reason="; ".join("%s %s" % (h["arm"], h["desc"]) for h in hb)[:300])
    scans = []
    for a in pose.get("arms", [])[:2]:
        fr = scan_frames(a, fs)
        if fr:
            scans.append((a, fr))
    base["scan"] = [{"arm": a["arm"], "frames": fr} for a, fr in scans]
    if not cands and not scans:
        return dict(base, verdict="ok", note="no humanoid armature or no animation frames to scan")
    sd = os.path.join(cdir, "pose_shots")
    os.makedirs(sd, exist_ok=True)
    shots = [{"tag": "c%d" % i, "arm": c["arm"], "frame": c["frame"], "focus": c["focus"], "chest": c["chest"], "fw": c["fw"]}
             for i, c in enumerate(cands)]
    for n_, (a, fr) in enumerate(scans):
        ch = a.get("bones", {}).get("chest_C")
        shots += [{"tag": "a%d_%d" % (n_, k), "arm": a["arm"], "frame": f, "focus": [], "chest": ch, "fw": a.get("fw")}
                  for k, f in enumerate(fr)]
    ref = cands[0] if cands else {"arm": scans[0][0]["arm"], "chest": scans[0][0].get("bones", {}).get("chest_C"), "fw": scans[0][0].get("fw")}
    shots.append({"tag": "ref", "arm": ref["arm"], "frame": fs, "focus": [], "chest": ref["chest"], "fw": ref["fw"]})
    spec = os.path.join(sd, "spec.json")
    json.dump({"shots": shots}, open(spec, "w"))
    r = blender(blend, "pose_shot.py", [spec, os.path.join(sd, "s")], 2400)
    lab = ("full-body front", "full-body side", "focus-part front", "focus-part side")
    imgs = []
    for n_, (a, fr) in enumerate(scans):
        # pose_shot 写 s_a<n>_<k>_<j>.png; scan_sheet 按 tag 前缀 "a<n>_" + k 读
        sp = os.path.join(sd, "scan_%d.png" % n_)
        if scan_sheet(sd, "a%d_" % n_, fr, sp):
            imgs.append(("scan sheet, character %s frames %s" % (a["arm"], fr), png_b64(sp)))
    for i, c in enumerate(cands):
        for j in range(4):
            p = os.path.join(sd, "s_c%d_%d.png" % (i, j))
            if os.path.isfile(p):
                imgs.append(("c%d frame %d %s" % (i, c["frame"], lab[j]), png_b64(p)))
    for j in range(2):
        p = os.path.join(sd, "s_ref_%d.png" % j)
        if os.path.isfile(p):
            imgs.append(("reference, first frame %d %s" % (fs, lab[j]), png_b64(p)))
    if not any(l.startswith(("c", "scan")) for l, _ in imgs):
        return dict(base, verdict="n/a", probe_error="close-up render failed: %s" % (r.stdout + r.stderr)[-300:])
    def front_note(src, mv):
        if src == "travel":
            return "front = actual travel direction, reliable"
        if mv is False:
            return "character does not translate ('front' is a rest-pose guess, may be wrong; judge from images)"
        return "front estimated from rest hip axis (feet only fix the 180° turn; may still be wrong; the image wins)"

    lines = ["# instruction (%s)" % qid, (instruction or "").strip() or "(none)", "", "# candidates:"]
    lines += ["  - c%d: character rig %s, frame %d, %s (%s)" % (i, c["arm"], c["frame"], c["desc"], front_note(c.get("fw_src"), c.get("moving")))
              for i, c in enumerate(cands)] or ["  (no threshold candidate)"]
    lines += ["# scan frames: character %s frames %s (%s)" % (a["arm"], fr, front_note(a.get("fw_src"), a.get("moving"))) for a, fr in scans]
    lines.append("\nJudge according to the system rubric and output the required JSON.")
    import vlm_judge
    parsed, errs = vlm_judge.vote_call(model, qid, imgs, "\n".join(lines), parse, system=SYSTEM, votes=votes)
    if not parsed:
        return dict(base, error="all_votes_failed: %s" % " | ".join(errs)[:400])
    vs = [p["verdict"] for p in parsed]
    v = "fault" if vs.count("fault") * 2 > len(vs) else "ok"
    pk = next((p for p in parsed if p["verdict"] == v and p["note"]), {})
    res = dict(base, verdict=v, votes=vs, n_votes=len(vs), note=pk.get("note", ""), vlm_seconds=round(time.time() - t0, 1))
    if v == "fault":
        m = re.match(r"c(\d)", pk.get("cand", ""))
        if m and int(m.group(1)) < len(cands):
            c = cands[int(m.group(1))]
            res["reason"] = "%s frame %d %s; judge: %s" % (c["arm"], c["frame"], c["desc"], res["note"])
        else:
            res["reason"] = "scan %s; judge: %s" % (pk.get("cand", ""), res["note"])
    return res


def parse(txt):
    m = re.search(r"\{.*\}", txt or "", re.S)
    if not m:
        return None
    try:
        d = json.loads(m.group(0))
    except Exception:  # noqa: BLE001
        return None
    v = str(d.get("verdict", "")).lower().strip()
    return {"verdict": v, "cand": str(d.get("cand", ""))[:8], "note": str(d.get("note", ""))[:300]} \
        if v in ("fault", "ok") else None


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
        res = {"verdict": "n/a", "probe_error": repr(e)[:300]}
    out = a.out or os.path.join(EENV, "pose_verdicts_%s.json" % a.slug)
    json.dump({"_doc": __doc__.strip().splitlines()[0], "cases": {a.qid: res}},
              open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("pose %s: %s %s" % (a.qid, res.get("error") or res.get("probe_error") or res.get("verdict"), res.get("reason", "")))
    sys.exit(3 if res.get("error") else 0)


if __name__ == "__main__":
    main()
