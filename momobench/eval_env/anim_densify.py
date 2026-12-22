#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""动画局部加密复核 (V3.1.9-dev, 2026-12-08): 首轮 anim_checks 判 0 的条目, 在其时间窗内再采 24 帧渲成额外
的密集 sheet (B3_DENSIFY), 只对这些判 0 的条目重判一次, 其余沿用首轮。

动机: 一个动作只发生在很短的时间窗里, 24 帧均匀采样可能整个跳过它 -> 检查判 0 (看起来像"没做")。
在该窗内加密再判, 把这类"采样假阴性"和真正没做区分开。

成本: 每题重渲一次 (含首轮同样的一次性稠密扫描), 因此只对"有病"的题/子集跑, 不进默认全量 pipeline。
带 --plan-only 只打印将加密的窗口, 不渲不判 (零成本审计)。

用法: python3 anim_densify.py --slug harbor --root ROOT --qid q01234 [q...] [--model M] [--votes 5] [--plan-only]
产物: anim_densify_<slug>.json {"cases": {qid: {"checks": {id: 0/1}, "flipped": [...], "windows": [[a,b]...]}}}
"""
import argparse, json, os, subprocess, sys

EENV = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, EENV)
BLENDER_ENV = os.path.join(EENV, "blender_env.sh")
MAXW = 3           # 每题最多加密窗口数 (成本上限)
NF = 24            # 与 run_anim.sh 一致

from vlm_judge import RUBRIC_PATH, INSTR_PATH, DEFAULT_MODEL, JUDGE_VOTES
from anim_judge import case_dir


def zero_windows(checks, checks_now, fs, fe, maxw=MAXW):
    """首轮判 0 且带时间窗的条目 -> 合并后的帧窗口 [[a,b],...] (每侧留半格 padding 让判官看到起势/收势)。"""
    span = float(fe - fs) or 1.0
    pad = 0.5 * span / max(1, NF - 1)
    out = []
    for c in checks:
        if checks_now.get(c["id"], 1) != 0:
            continue
        w = c.get("window")
        if not (isinstance(w, (list, tuple)) and len(w) == 2 and float(w[1]) > float(w[0])):
            continue
        a, b = fs + float(w[0]) * span, fs + float(w[1]) * span
        a, b = max(fs, a - pad), min(fe, b + pad)
        if b - a >= 1.0:
            out.append([int(round(a)), int(round(b))])
    out.sort()
    merged = []
    for a, b in out:
        if merged and a <= merged[-1][1] + 1:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    return merged[:maxw]


def find_blend(case):
    for n in ("model_orig.blend", "model.blend"):
        p = os.path.join(case, n)
        if os.path.isfile(p) and os.path.getsize(p) > 0:
            return p
    import glob
    hits = [h for h in glob.glob(os.path.join(case, "*.blend")) if os.path.getsize(h) > 0]
    return hits[0] if hits else None


def render(case, windows):
    """用 B3_DENSIFY 重渲本题 (base sheet + 加密窗), 写回 anim.json。返回 True/False。"""
    blend = find_blend(case)
    if not blend:
        return False
    cmd = ["bash", "-c",
           'source "%s"; run_blender --background "%s" --python "%s/render_anim_frames.py" -- "%s" %d 512 16'
           % (BLENDER_ENV, blend, EENV, case, NF)]
    env = dict(os.environ, B3_DENSIFY=json.dumps(windows))
    p = subprocess.run(cmd, cwd=EENV, env=env, capture_output=True, text=True, timeout=3600)
    return p.returncode == 0 and "ANIM_OK" in (p.stdout + p.stderr)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--slug", required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--qid", nargs="+", required=True)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--votes", type=int, default=JUDGE_VOTES)
    ap.add_argument("--plan-only", action="store_true", help="只打印将加密的窗口, 不渲不判")
    ap.add_argument("--apply", action="store_true", help="把结果并回 anim_check_verdicts_<slug>.json (score_v31 从此读)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    rub = json.load(open(RUBRIC_PATH, encoding="utf-8"))
    instr = json.load(open(INSTR_PATH, encoding="utf-8"))
    p1 = os.path.join(EENV, "anim_check_verdicts_%s.json" % a.slug)
    base_ver = (json.load(open(p1, encoding="utf-8")).get("cases", {}) if os.path.exists(p1) else {})
    if not a.plan_only:
        for ev in ("MOMOBENCH_JUDGE_BASE_URL", "MOMOBENCH_JUDGE_API_KEY"):
            if not os.environ.get(ev):
                sys.exit("缺少环境变量 %s" % ev)
        import anim_check_judge as ACJ
    out = {"_doc": "targeted local densification of judged-0 anim_checks (24 denser frames per failed window, re-judged); "
                   "only the previously-0 covered checks are overridden, others keep the first-pass verdict",
           "cases": {}}
    for qid in a.qid:
        rc = rub["cases"].get(qid) or {}
        checks = rc.get("anim_checks") or []
        case = case_dir(a.slug, qid)
        if not checks or not case:
            print("[%s] skip (no anim_checks / no case_dir)" % qid)
            continue
        mp = os.path.join(case, "anim.json")
        if not os.path.exists(mp):
            print("[%s] skip (no anim.json)" % qid)
            continue
        meta = json.load(open(mp, encoding="utf-8"))
        fs, fe = meta.get("frame_start", 0), meta.get("frame_end", 1)
        bv = base_ver.get(qid) or {}
        bc = bv.get("checks") or {}
        if not bc:
            print("[%s] skip (no first-pass anim_check verdict)" % qid)
            continue
        wins = zero_windows(checks, bc, fs, fe)
        nz = sum(1 for c in checks if bc.get(c["id"], 1) == 0)
        if not wins:
            print("[%s] no windowed 0-check to densify (%d zero checks)" % (qid, nz))
            continue
        print("[%s] first-pass 0-checks=%d -> densify windows %s" % (qid, nz, wins))
        if a.plan_only:
            out["cases"][qid] = {"windows": wins, "plan_only": True, "checks": bc}
            continue
        if not render(case, wins):
            print("[%s] render FAILED, keep first-pass verdict" % qid)
            continue
        _, res, msg = ACJ.judge_one(a.slug, qid, a.model, rub, instr, a.votes)
        if not res or "checks" not in res:
            print("[%s] re-judge failed (%s), keep first-pass" % (qid, msg))
            continue
        # 只覆盖"首轮判 0 且带窗"的条目 (加密窗正是为它们渲的); 其余沿用首轮, 避免票噪声搅动无关条目。
        targeted = {c["id"] for c in checks if bc.get(c["id"], 1) == 0 and isinstance(c.get("window"), (list, tuple))}
        merged, flipped = dict(bc), []
        for cid in targeted:
            if cid in res["checks"]:
                merged[cid] = res["checks"][cid]
                if bc.get(cid) == 0 and res["checks"][cid] == 1:
                    flipped.append(cid)
        out["cases"][qid] = {"checks": merged, "flipped": flipped, "windows": wins,
                             "reasons": {c["id"]: res.get("check_reasons", {}).get(c["id"], "") for c in checks if c["id"] in targeted}}
        print("[%s] re-judged: %d targeted, flipped 0->1: %s" % (qid, len(targeted), flipped or "none"))
    op = a.out or os.path.join(EENV, "anim_densify_%s.json" % a.slug)
    json.dump(out, open(op, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("\nwrote %s (%d cases)" % (op, len(out["cases"])))
    if a.apply and not a.plan_only:
        # 并回首轮 anim_check verdict: score_v31 读的就是这个文件 (SCORE_ACV)。只替换被判 0 且加密重判过的条目。
        merged_cases = {q: v for q, v in out["cases"].items() if not v.get("plan_only")}
        touched = 0
        for q, v in merged_cases.items():
            if q not in base_ver:
                continue
            base_ver[q]["checks"] = v["checks"]
            base_ver[q]["check_reasons"] = dict(base_ver[q].get("check_reasons") or {},
                                                **{k: x for k, x in (v.get("reasons") or {}).items()})
            base_ver[q]["densified_windows"] = v["windows"]
            touched += 1
        if touched:
            doc = json.load(open(p1, encoding="utf-8"))
            doc["cases"] = base_ver
            doc.setdefault("densified_applied", [])
            doc["densified_applied"] = sorted(set(doc["densified_applied"]) | set(merged_cases))
            tmp = p1 + ".tmp"
            json.dump(doc, open(tmp, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
            os.replace(tmp, p1)
            print("applied %d cases into %s" % (touched, p1))


if __name__ == "__main__":
    main()
