#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""动画逐条检查判官: 把 rubric 里的 anim_checks 逐条二值判定 (1=满足, 0=不满足), 供 score_engine 的 L7_checks 计分。

与 anim_judge.py 的分工: anim_judge 给四个整体维度(0-4 档); 本脚本逐条核对出题方列出的原子动画要求,
每条带归一化时间窗 [t0,t1] 和类型(presence/subject/path/timing/state/loop/continuity/physics/camera/framing)。
输入: render_anim_frames.py 产出的 <case>/anim.json 与 anim/sheet_*.png (24 帧均匀采样, 每张 4 列x3 行),
      rubric 里的 anim_checks, 英文题面, facts.json。只调用已有渲染产物, 不重新渲染。
每个采样格 i 的归一化时间 t_i = (frame_i - frame_start) / (frame_end - frame_start); 每条检查只看窗内的格子。
投票: 与图像端判官同一实现 (vote_call, 默认 3 票), 每条取多数, 平票判 0 (从严)。
确定性短路 (与 anim_judge 同口径): 单帧场景 / 渲染报错 / 全部采样帧像素无变化且无物体位移 -> 全部检查判 0, 不调 VLM。
产物: anim_check_verdicts_<slug>.json  {"cases": {qid: {"required": bool, "checks": {id: 0/1}, ...}}, "prompt_sha": ...}
用法: python3 anim_check_judge.py --slug harbor --root <root> [--qid q01347] [--votes 3] [--workers 4]
"""
import os, sys, json, re, time, math, hashlib, argparse
from concurrent.futures import ThreadPoolExecutor, as_completed

from vlm_judge import EENV, RUBRIC_PATH, INSTR_PATH, DEFAULT_MODEL, vote_call, JUDGE_VOTES
from anim_judge import case_dir, load_sheets, format_anim

KIND_ZH = {
    "presence": "presence: the motion/change actually appears (amplitude need not be exact)",
    "subject": "subject: the thing moving is the object/part specified by the instruction, not something else",
    "path": "path: direction, trajectory, amplitude, number of turns or steps of the displacement/rotation match the description",
    "timing": "timing: the order, speed, and duration share of the action match the description",
    "state": "state: within the window (or at its end) the object/part is in the described state (open/closed, high/low, visible/hidden, etc.)",
    "loop": "loop: first and last connect, the last cell's pose matches the first or can return to it seamlessly",
    "continuity": "continuity: adjacent cells within the window change smoothly, no teleport/flicker/flip",
    "physics": "physics: post-force behavior credible (falling accelerates, stops or bounces on contact, no penetration, finally settles)",
    "camera": "camera: the camera's motion matches the description",
    "framing": "framing: within the window the subject is always in frame, never out of frame/occluded/whole cell blank",
}

SYSTEM = """You are a strict per-item checker of 3D animation. Someone used a text instruction to have a generative model produce a Blender scene, and the instruction requires motion in it.
The task author broke the instruction's motion requirements into several atomic checks (anim_checks). You must independently judge each as 1 or 0.

You receive: the instruction, several frame contact sheets (each 4 columns × 3 rows, row-major, increasing in time from top-left to bottom-right, with each cell's global cell index, frame number and normalized time t listed),
a set of deterministic time-domain metrics, the scene's structural facts about actions/physics, and the checklist. Each check gives its time window and the corresponding cell indices inside the window.
There may also be "subject tracking" sheets (camera follows the subject) and "local close-up" sheets (zoomed to the parts moving most relative to the body, e.g. car door/rolling shutter/arm, with cells labeling frame numbers separately).
For part motions that are unclear in the contact sheets (door open or not, door leaf stopped or not, did the arm pass into the body), go by the local close-up; when citing, write "close-up k frame number".
The evaluator re-lights every deliverable uniformly with neutral three-point lighting, so light-dark changes in the image do not represent the model's own lighting animation; the camera prefers the model's own camera (including turntables).

Judging principles:
1. Each check only looks at the cells inside its time window (cell indices already listed in the checklist). Behavior outside the window does not affect that check.
2. Judge 1 when: within the window's cells the phenomenon described by the check is directly visible. Judge 0 when: not visible, unclear, contradicts the description, or only guessable.
   Insufficient evidence is always 0; do not fill in from "the model probably did it".
3. The sampling interval is about total_frames/23, so a large displacement between adjacent cells is normal. Only a sudden change inconsistent with the overall rhythm counts as discontinuity; a spike at a rigid-body collision instant is reasonable.
4. For quantity/turn/step requirements, judge by what can be counted in the window's cells; if it can't be counted, judge 0.
5. Checks are mutually independent: do not zero a related check just because one is 0, and vice versa.
6. Give each check a one-sentence reason citing a specific cell or frame number; when judging 0, state what is missing.

Output: output only one JSON, no other text:
{"checks": {"<id>": 1 or 0, ...}, "check_reasons": {"<id>": "one sentence, cite the cell number", ...}}
Every id in the checklist must appear."""
PSHA = hashlib.sha256(SYSTEM.encode("utf-8")).hexdigest()[:16]


def cell_times(meta):
    """每个采样格的 (全局格号, 帧号, 归一化时间)。"""
    fs, fe = meta.get("frame_start", 0), meta.get("frame_end", 1)
    span = float(fe - fs) or 1.0
    return [(i, f["frame"], round((f["frame"] - fs) / span, 4)) for i, f in enumerate(meta.get("frames", []))]


def window_cells(cells, win):
    """窗 [t0,t1] 内的格子; 窗太窄一个格子也没有时取离窗中心最近的一格 (保证每条检查都有可看的证据)。"""
    t0, t1 = float(win[0]), float(win[1])
    hit = [c for c in cells if t0 - 1e-6 <= c[2] <= t1 + 1e-6]
    if hit or not cells:
        return hit
    mid = (t0 + t1) / 2
    return [min(cells, key=lambda c: abs(c[2] - mid))]


def build_prompt(qid, checks, instruction, meta, facts):
    cells = cell_times(meta)
    fs, fe = meta.get("frame_start", 0), meta.get("frame_end", 1)
    span = float(fe - fs) or 1.0
    # 局部加密的额外 sheet: 把每个加密窗口换算成归一化 t 区间, 用来给"窗口与之相交"的检查标注
    # "这条请看加密 sheet"(否则判官不知道这张密集图对应哪几条检查)。
    dens = []
    for i, s in enumerate(meta.get("densified") or []):
        w = s.get("window") or [fs, fe]
        dens.append((i, (float(w[0]) - fs) / span, (float(w[1]) - fs) / span, s))
    lines = ["# instruction (%s)" % qid, instruction.strip(), "", format_anim(meta, facts), "",
             "# sampled cells (global cell index -> frame number, normalized time t)"]
    lines.append("  ".join("[%d] f%d t=%.2f" % c for c in cells))
    lines.append("\n# contact sheets (attached in the following order, each 4 columns × 3 rows, row-major; the 2nd sheet's cell indices continue from the 1st)")
    for s in meta.get("sheets", []):
        lines.append("- %s: frame numbers in order %s" % (s["file"], s["frames"]))
    for i, t0, t1, s in dens:
        lines.append("- densified sheet %d: %s, covers frames %s..%s (t∈[%.2f, %.2f]), 24 densely resampled frames of a short "
                     "action interval — denser than the contact sheets above" % (i + 1, s["file"], s["window"][0], s["window"][1], t0, t1))
    lines.append("\n# checklist (%d items)" % len(checks))
    for c in checks:
        wc = window_cells(cells, c["window"])
        span_ = ("cells %s" % ",".join(str(x[0]) for x in wc)) if wc else "no sampled cell in window"
        # 哪张加密 sheet 覆盖了这条检查的窗口
        cov = [i + 1 for i, t0, t1, s in dens if not (c["window"][1] < t0 - 1e-6 or c["window"][0] > t1 + 1e-6)]
        note = (" [densified sheet %s covers this interval — judge this check from it]" % ",".join(str(k) for k in cov)) if cov else ""
        lines.append("- id=%s | kind=%s | window t∈[%.2f, %.2f] -> %s\n    requirement: %s%s"
                     % (c["id"], KIND_ZH.get(c.get("kind"), c.get("kind")), c["window"][0], c["window"][1], span_,
                        c.get("desc_en") or c["desc"], note))
    lines.append("\nOutput the JSON according to the system instructions.")
    return "\n".join(lines)


def make_parser(ids):
    def parse(text):
        if not text:
            return None
        m = re.search(r"\{.*\}", text, re.S)
        if not m:
            return None
        try:
            d = json.loads(m.group(0))
        except Exception:
            return None
        ck, rs = d.get("checks"), d.get("check_reasons") or {}
        if not isinstance(ck, dict) or any(i not in ck for i in ids):
            return None
        return {"checks": {i: 1 if ck[i] in (1, True, "1", "yes", "true") else 0 for i in ids},
                "check_reasons": {i: str(rs.get(i, ""))[:300] for i in ids}}
    return parse


def aggregate(parsed, ids):
    """逐条多数票: 判 1 的票数须过半, 平票判 0 (从严); reason 取多数侧的第一票。"""
    n = len(parsed)
    checks, reasons, votes = {}, {}, {}
    for i in ids:
        vs = [p["checks"][i] for p in parsed]
        checks[i] = 1 if sum(vs) * 2 > n else 0
        votes[i] = vs
        rep = next(p for p in parsed if p["checks"][i] == checks[i])
        reasons[i] = rep["check_reasons"][i]
    return {"checks": checks, "check_reasons": reasons, "check_votes": votes, "n_votes": n}


def zero_checks(ids, why, tag):
    return {"required": True, "checks": {i: 0 for i in ids}, "check_reasons": {i: why for i in ids},
            "check_votes": {i: [] for i in ids}, "n_votes": 0, "deterministic": tag}


def judge_one(slug, qid, model, rub, instr, votes):
    rc = rub["cases"].get(qid)
    if not rc:
        return qid, None, "no_rubric"
    checks = rc.get("anim_checks") or []
    if not checks:
        return qid, {"required": False}, "no_anim_checks"
    ids = [c["id"] for c in checks]
    cdir = case_dir(slug, qid)
    if not cdir:
        return qid, None, "no_case_dir"
    mp = os.path.join(cdir, "anim.json")
    if not os.path.exists(mp):
        return qid, None, "no_anim.json(先跑 render_anim_frames.py)"
    meta = json.load(open(mp, encoding="utf-8"))
    for why in ("static_scene", "error"):
        if meta.get(why):
            return qid, zero_checks(ids, "deliverable is %s, no temporal content" % (meta.get("error") or "a single-frame scene"), why), \
                "deterministic %s -> 0" % why
    if not meta.get("frames"):
        return qid, None, "no_frames_rendered"
    mt = meta.get("metrics", {})
    if mt.get("motion_energy", 1) < 1e-4 and meta.get("objects_moving", 1) == 0:
        return qid, zero_checks(ids, "sampled frames show no pixel change and no object displacement", "frozen"), "deterministic frozen -> 0"
    fp = os.path.join(cdir, "facts.json")
    facts = json.load(open(fp, encoding="utf-8")) if os.path.exists(fp) else None
    imgs = load_sheets(cdir, meta)
    if not imgs:
        return qid, None, "no_sheets"
    t0 = time.time()
    parsed, errs = vote_call(model, qid, imgs, build_prompt(qid, checks, instr.get(qid, ""), meta, facts),
                             make_parser(ids), system=SYSTEM, votes=votes)
    dt = round(time.time() - t0, 1)
    if not parsed:
        return qid, None, "all_votes_failed(%.1fs) %s" % (dt, " | ".join(errs)[:400])
    res = aggregate(parsed, ids)
    res["required"], res["n_cells"] = True, len(meta["frames"])
    return qid, res, "ok %.1fs %d/%d checks pass" % (dt, sum(res["checks"].values()), len(ids))
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--slug", required=True)
    ap.add_argument("--qid", nargs="*")
    ap.add_argument("--root", default=None)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--out", default=None)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--votes", type=int, default=JUDGE_VOTES)
    ap.add_argument("--resume", action="store_true", help="复用 prompt_sha 一致的已有 verdict, 只补缺的")
    a = ap.parse_args()
    for ev in ("MOMOBENCH_JUDGE_BASE_URL", "MOMOBENCH_JUDGE_API_KEY"):
        if not os.environ.get(ev):
            sys.exit("缺少环境变量 %s" % ev)
    rub = json.load(open(RUBRIC_PATH, encoding="utf-8"))
    instr = json.load(open(INSTR_PATH, encoding="utf-8"))
    qids = a.qid or list(rub["cases"])
    if a.root:
        import glob
        have = {os.path.basename(d.rstrip("/")).split("__")[0] for d in glob.glob(os.path.join(a.root, "q*/"))}
        qids = [q for q in qids if q in have]
    out_path = a.out or os.path.join(EENV, "anim_check_verdicts_%s.json" % a.slug)
    print("anim check judge = %s slug=%s %d cases x %d 票 -> %s" % (a.model, a.slug, len(qids), a.votes, out_path),
          flush=True)
    ver = {"_doc": "VLM(%s) per-item animation check judge: each rubric.anim_checks item binary 0/1, majority of %d votes (tie -> 0); "
                   "24-frame uniformly sampled contact sheets, each item only looks at cells within its normalized time window; rubric in anim_check_judge.py" % (a.model, a.votes),
           "cases": {}, "prompt_sha": PSHA}
    todo = list(qids)
    if a.resume and os.path.exists(out_path):
        old = json.load(open(out_path, encoding="utf-8"))
        if old.get("prompt_sha") == PSHA:
            ver["cases"].update({q: v for q, v in old.get("cases", {}).items() if q in qids})
            todo = [q for q in qids if q not in ver["cases"]]
            print("resume: 复用 %d 题, 重判 %d 题" % (len(qids) - len(todo), len(todo)), flush=True)
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        futs = {ex.submit(judge_one, a.slug, q, a.model, rub, instr, a.votes): q for q in todo}
        for f in as_completed(futs):
            q, v, msg = f.result()
            print("[%s] %s" % (q, msg), flush=True)
            if v is not None:
                ver["cases"][q] = v
    miss = [q for q in qids if q not in ver["cases"]]
    json.dump(ver, open(out_path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("\nwrote %s (%d/%d judged, %d with anim_checks)" % (out_path, len(ver["cases"]), len(qids),
          sum(1 for v in ver["cases"].values() if v.get("required"))), flush=True)
    if miss:
        sys.exit("缺判 %d/%d 题: %s\n该产物不可用于打分。" % (len(miss), len(qids), miss))


if __name__ == "__main__":
    main()
