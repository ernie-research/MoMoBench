#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""VLM 可用性判官 —— 从"普通用户能否直接用"的角度给整件产物定级。

与 vlm_judge.py 的区别: vlm_judge 做逐条二值细则 + 美学分, 关注"题面要求是否满足";
本判官只回答一个总括问题——**把这 4 视角渲染图交给一个普通用户, 他拿到的是不是一个可用的成品?**
分三档 usable / flawed / broken, 映射到乘法惩罚因子(usable 1.0 / flawed 0.6 / broken 0.25),
在 score_engine.py 里独立乘到总分上(与穿模惩罚同机制, 不被分层几何平均稀释)。

设立动机: 现行分层评分里 L3_script(场景图部件存在性) 与 L4(材质/组织/能力) 对"几何是否可用"
不敏感——一个畸形团块只要场景图里对象/材质齐全, 仍能借几何平均从这些层拿到五六十分。
本判官专门兜住"干净但完全不像主体的团块"(如神奇女侠手办被捏成光滑团块, deform_ok 反而通过)
以及"碎裂多边形草地"这类对用户完全不可用、却骗过逐条细则的产物。

用法:
  export MOMOBENCH_JUDGE_BASE_URL=... MOMOBENCH_JUDGE_API_KEY=...
  python3 usability_judge.py --slug gpt56sol
  python3 usability_judge.py --slug deepseek --qid q03668 q08194
  python3 usability_judge.py --slug gpt56sol --model claude-opus-5-5 --out /tmp/uv.json
"""
import os, sys, json, re, time, glob, argparse
from concurrent.futures import ThreadPoolExecutor, as_completed

# 复用 vlm_judge 已验证的 HTTP/图像/目录定位逻辑, 不重复实现
from vlm_judge import (EENV, RUBRIC_PATH, INSTR_PATH, DEFAULT_MODEL,
                       render_dir, load_images, vote_call, JUDGE_VOTES,
                       load_scenecam, SCENECAM_NOTE, load_subject, SUBJECT_NOTE)

LEVELS = {"usable": 1.0, "flawed": 0.6, "broken": 0.25}
ORDER = ["usable", "flawed", "broken"]      # 由好到坏(序数量, 投票取中位)
SEQUENCE_QIDS = {"q03276"}

SEQUENCE_NOTE = """This task explicitly allows several assets to be shown one after another. A frame contact sheet from the original animation project is attached and serves together with the static views as delivery evidence.
Do not treat "the final state shows only one asset" as the others missing; check frame by frame whether each asset is actually shown. When static-view framing fails, also check whether the sequence images clearly show the subject. Do not infer completeness of the set from object names or the mere presence of animation.
A sequence presentation does not excuse real defects: stringing, tearing, broken faces, hair penetrating the head or not following the head are still graded by severity.
Distinguish local tip deformation from root detachment, and do not automatically treat the former as the latter."""

JUDGE_SYSTEM = """You are a strict 3D asset acceptance reviewer. Someone used a text prompt to have a generative model produce a Blender 3D scene,
and 4 images were rendered for you from 4 horizontal azimuths (45°/135°/225°/315°, elevation about 20°). You **cannot see** which model produced it.

You only answer **one overall question**: if this deliverable were handed to an ordinary user (who only wants the thing described by the TASK),
which usability tier is it in? Judge from the **user's point of view**, do not give benefit-of-the-doubt points, and do not be fooled by "the scene graph has all the objects/materials" —
the user looks at whether the rendered result resembles and is usable as the intended thing, not at scene-graph structure.

================ Three tiers (usability) ================
- **usable**: the subject is clearly recognizable, the form is basically complete, proportions are roughly right, and there is no severe deformity/clipping/placeholder block.
  An ordinary user immediately recognizes "this is what I wanted" and can use it directly or with only minor tweaks. Even in low-poly/simplified style,
  as long as the subject is accurately recognizable and presented cleanly, it counts as usable.
- **flawed**: the subject is still recognizable as the intended thing, but has obvious defects —
  local broken faces/missing parts, unbalanced proportions, framing fails in more than half the views (background plane swallows the subject), large areas of placeholder grey-white material,
  or it is obviously so crude that it needs rework. The user frowns but can still make do.
- **broken**: the subject is **unrecognizable** as the intended thing / squashed into a deformed blob or a smooth ball /
  large broken faces, holes, stretching, shattered polygons / the subject is swallowed by a giant placeholder block / nearly all 4 views are blank and lose the subject.
  An ordinary user would feel "this is broken / not at all what I wanted" and cannot use it.
  Note: **"a blob whose geometry surface is clean but which doesn't look at all like the subject" is also broken** — clean does not mean usable.

================ Key points ================
1. First ask "what is this?" — if from the 4 views you cannot recognize the intended subject (the object/character stated in the TASK), it is directly broken.
2. Then ask "is it broken?" — large broken faces/shattering/holes/deformity -> broken; local small damage -> at most flawed.
3. Framing failure (background plane/floor fills the frame, subject too small and lost) in more than half the views -> at least flawed; failure in all views -> broken.
4. low-poly / cartoon simplification **does not lower the tier**; as long as the subject is accurately recognizable and clean, it can still be usable.
5. Insufficient evidence or ambiguity -> grade one tier lower (prefer strict).
6. For interior/showroom scenes the render is a **cut-away view**: to reveal the interior, the wall and ceiling on the camera side have been removed (the room in the image has only the far wall and floor);
   this is not the model missing walls or a ceiling — do not lower the tier for "missing walls/ceiling"; evaluate only the subject and arrangement inside the room.

================ Output format (strict) ================
Output only one JSON object, with no extra text and no markdown fences:
{
  "usability": "usable" | "flawed" | "broken",
  "subject": "what you recognize as the subject from the images (one sentence)",
  "reason": "basis for the tier: what subject you did/did not recognize, and any deformity/framing/placeholder problems (one sentence)"
}"""


def build_prompt(qid, rub_case, instruction):
    lines = ["# TASK — the original instruction for this case (the prompt the generating model received):", instruction.strip(), "",
             "# Case tags: %s   label: %s"
             % (",".join(rub_case.get("tags", [])), rub_case.get("label", "")),
             "",
             "Judge only from 'can an ordinary user directly use this deliverable?', grade according to the three-tier rubric given in the system prompt, and output the required JSON."]
    return "\n".join(lines)


def parse_usability(text, strict=True):
    """抽 JSON, 规范到 usable/flawed/broken。

    strict=True(默认, 判官必须用): 档位非法/缺失就返回 None 交给 call_vlm 重试。
    以前非法档位兜底成 broken —— 那是 -75% 的惩罚, 从一条被截断的回复里推出这个
    结论正是要消灭的无声改分。真要判 broken, 得是模型明确说 broken。"""
    if not text:
        return None
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None
    try:
        d = json.loads(m.group(0))
    except Exception:
        return None
    lv = str(d.get("usability", "")).strip().lower()
    if lv not in LEVELS:
        if strict:
            return None
        lv = "broken"
    return {"usability": lv, "factor": LEVELS[lv],
            "subject": str(d.get("subject", ""))[:200],
            "reason": str(d.get("reason", ""))[:400]}


def judge_one(slug, qid, model, rub, instr, votes=JUDGE_VOTES):
    rub_case = rub["cases"].get(qid)
    if not rub_case:
        return qid, None, "no_rubric"
    rdir = render_dir(slug, qid)
    if not rdir:
        return qid, None, "no_render_dir"
    imgs = load_images(rdir)
    if len(imgs) < 2:
        return qid, None, "renders<2(%d)" % len(imgs)
    prompt = build_prompt(qid, rub_case, instr.get(qid, ""))
    sx = load_scenecam(rdir)                 # 11-25: 大地形场景的场景相机视角(见 vlm_judge.SCENECAM_NOTE)
    if sx:
        imgs = imgs + sx
        prompt = prompt + "\n" + SCENECAM_NOTE
    jx = load_subject(rdir)                  # 11-25: 大场景里的小角色特写(见 vlm_judge.SUBJECT_NOTE)
    if jx:
        imgs = imgs + jx
        prompt = prompt + "\n" + SUBJECT_NOTE
    sequence = qid in SEQUENCE_QIDS
    if sequence:
        from anim_judge import case_dir, load_sheets
        cdir = case_dir(slug, qid)
        meta_path = os.path.join(cdir, "anim.json") if cdir else ""
        if not os.path.isfile(meta_path):
            return qid, None, "sequence_evidence_missing(anim.json)"
        meta = json.load(open(meta_path, encoding="utf-8"))
        sheets = load_sheets(cdir, meta)
        if not sheets or meta.get("error"):
            return qid, None, "sequence_evidence_missing(sheets)"
        imgs = imgs + sheets
        prompt += "\n# Sequence delivery evidence\n" + SEQUENCE_NOTE
    t0 = time.time()
    system = JUDGE_SYSTEM + ("\n" + SEQUENCE_NOTE if sequence else "")
    parsed, errs = vote_call(model, qid, imgs, prompt, parse_usability,
                             system=system, votes=votes)
    dt = round(time.time() - t0, 1)
    if not parsed:
        return qid, None, "all_votes_failed(%.1fs) %s" % (dt, " | ".join(errs)[:400])
    # 可用性是有序量(usable>flawed>broken), 故取序数中位数 —— 与穿模判官同口径,
    # 中位数对单次离群最稳。票数为偶且相左时偏向较差那档(从严, 与细则"模棱两可往低判"一致)。
    vs = [v["usability"] for v in parsed]
    ranks = sorted(ORDER.index(x) for x in vs)
    lv = ORDER[ranks[len(ranks) // 2]]
    rep = next(v for v in parsed if v["usability"] == lv)
    out = {"usability": lv, "factor": LEVELS[lv],
           "subject": rep["subject"], "reason": rep["reason"],
           "n_votes": len(parsed), "votes": vs,
           "evidence_mode": "static_and_sequence" if sequence else "static"}
    return qid, out, "ok %.1fs %s (%.2f) [%s] %s" % (
        dt, lv, LEVELS[lv], "/".join(vs), rep["subject"][:40])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--slug", required=True, help="deepseek / gpt56sol / ...")
    ap.add_argument("--qid", nargs="*", help="指定题号(默认全部)")
    ap.add_argument("--root", default=None,
                    help="case 根目录; 给了就只判该根下实际存在的题(与 eval_pipeline --root 同口径)。"
                         "rubric.json 是全题库(209题)而一个 slug 只覆盖其中一部分, 不限制会把"
                         "没有产物的题当缺判, 整条流水线被拦下。")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--out", default=None, help="默认 eval_env/usability_verdicts_<slug>.json")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--votes", type=int, default=JUDGE_VOTES, help="每题投票数(默认3, 取序数中位)")
    args = ap.parse_args()

    for ev in ("MOMOBENCH_JUDGE_BASE_URL", "MOMOBENCH_JUDGE_API_KEY"):
        if not os.environ.get(ev):
            sys.exit("缺少环境变量 %s" % ev)

    rub = json.load(open(RUBRIC_PATH))
    instr = json.load(open(INSTR_PATH))
    qids = args.qid or list(rub["cases"].keys())
    if args.root:
        have = {os.path.basename(d.rstrip("/")).split("__")[0]
                for d in glob.glob(os.path.join(args.root, "q*/"))}
        skipped = [q for q in qids if q not in have]
        qids = [q for q in qids if q in have]
        if not qids:
            sys.exit("在 %s 下没找到任何 rubric 里的 case 目录" % args.root)
        if skipped:
            print("root 下无产物, 跳过 %d 题(不计缺判)" % len(skipped), flush=True)
        # 与 score_engine.score_case 的 L0 门禁同口径: audit.ok=false(blend 打不开/无网格)的题门禁=0、
        # 总分=0, 打分时根本不取 usability verdict, 也无渲染图可判。把它当"缺判"会让整条流水线
        # 被一个真·打不开的产物拦死; 这里显式跳过并列出, 不是静默放过。
        unopen = []
        for d in glob.glob(os.path.join(args.root, "q*/")):
            q = os.path.basename(d.rstrip("/")).split("__")[0]
            if q not in qids:
                continue
            try:
                if json.load(open(os.path.join(d, "audit.json"))).get("ok") is False:
                    unopen.append(q)
            except (OSError, ValueError):
                pass                      # audit 缺失/损坏: 不豁免, 照常判(判不出则缺判硬失败)
        if unopen:
            qids = [q for q in qids if q not in unopen]
            print("audit.ok=false(门禁0, 不取可用性判定), 跳过 %d 题: %s" % (len(unopen), sorted(unopen)), flush=True)
    out_path = args.out or os.path.join(EENV, "usability_verdicts_%s.json" % args.slug)

    print("usability judge = %s   slug = %s   %d cases × %d 票 -> %s"
          % (args.model, args.slug, len(qids), args.votes, out_path), flush=True)
    verdicts = {"_doc": "VLM(%s) usability judge usable/flawed/broken; rubric in usability_judge.py; "
                        "temperature=0, ordinal median of %d votes; slug=%s"
                % (args.model, args.votes, args.slug),
                "levels": LEVELS, "cases": {}}
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(judge_one, args.slug, q, args.model, rub, instr, args.votes): q
                for q in qids}
        for f in as_completed(futs):
            qid, v, msg = f.result()
            print("[%s] %s" % (qid, msg), flush=True)
            if v is not None:
                verdicts["cases"][qid] = v
    done = list(verdicts["cases"].keys())
    miss = [q for q in qids if q not in verdicts["cases"]]
    json.dump(verdicts, open(out_path, "w"), ensure_ascii=False, indent=1)
    print("\nwrote %s  (%d/%d cases judged)" % (out_path, len(done), len(qids)), flush=True)
    if miss:
        # 硬失败: 缺 entry 时 score_engine 原本默认 usable/1.0, 等于白送一档(×1.667),
        # 而退出码 0 让上层照样打分。宁可整条流水线停下, 也不出一份悄悄偏高的榜单。
        sys.exit("缺判 %d/%d 题: %s\n该产物**不可用于打分**, 请排查渲染图/代理后复跑。"
                 % (len(miss), len(qids), miss))


if __name__ == "__main__":
    main()
