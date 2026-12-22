#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""VLM 图像端评判器（替代人工 image_verdicts）。

对每个 case 的 4 视角渲染图，连同原始题面(instructions.json)和该题的
image_checks(rubric.json)一起喂给一个**中立强视觉模型**(默认 claude-opus-5-5，
不在被测榜单内，避免自评偏好)，让它逐条二值判定 + 打 0~1 美学分，产出与
score_engine.py 所需格式完全一致的 image_verdicts_<slug>.json。

打分细则(JUDGE_RUBRIC)全部写死在本文件里，评判口径可复现、可审计。

用法:
  export MOMOBENCH_JUDGE_BASE_URL=... MOMOBENCH_JUDGE_API_KEY=...
  python3 vlm_judge.py --slug gpt56sol              # 评 gpt56sol 全部10题
  python3 vlm_judge.py --slug deepseek              # 评 deepseek 基线(渲染图在 sampled_cases)
  python3 vlm_judge.py --slug gpt56sol --qid q01690 q02542   # 只评指定题
  python3 vlm_judge.py --slug gpt56sol --model gemini-3.1-pro-preview --out /tmp/iv.json
"""
import os, sys, json, base64, time, re, glob, argparse, uuid, random
import urllib.request, urllib.error
from concurrent.futures import ThreadPoolExecutor, as_completed

EENV = "/opt/b3bench/eval_env"
RUBRIC_PATH = os.path.join(EENV, "rubric.json")
INSTR_PATH = os.path.join(EENV, "instructions.json")
SAMPLED = "/opt/b3bench/sampled_cases"
RUNS = "/opt/b3bench/model_runs"

VIEWS = ["view_045.png", "view_135.png", "view_225.png", "view_315.png"]
AZ_LABEL = {"view_045.png": "azimuth 45°", "view_135.png": "azimuth 135°",
            "view_225.png": "azimuth 225°", "view_315.png": "azimuth 315°"}

DEFAULT_MODEL = "claude-opus-5-5"   # 中立强视觉模型(不在被测榜单)

# ======================================================================
# 打分细则（judge rubric）—— 评判者必须严格遵守
# ======================================================================
JUDGE_RUBRIC = """You are a strict, professional, impartial 3D asset reviewer (VLM judge). Someone used a text prompt
to have a generative model produce a Blender 3D scene, and 4 images were rendered for you from 4 horizontal
azimuths (45°/135°/225°/315°, elevation about 20°). You do NOT see which model produced it, and do NOT guess —
judge these 4 images objectively based only on the task (TASK) and the rules below.

================ 1. Binary check verdicts (checks) ================
For each given image_check, output only 1 or 0:
- Sufficient for 1: the feature holds clearly, explicitly and unambiguously in at least one view, and does not
  contradict the other views.
- Cases for 0 (strict): the feature is missing / only barely imaginable / occupied by a backdrop or blank area so
  it cannot be confirmed / the object is so broken it is unrecognizable / faked with a placeholder material (flat
  grey/white, no texture) / severe clipping or floating makes the feature unreliable.
- "No damage / no clipping / no missing parts"-style NEGATIVE items: if in any of the 4 views there is an obvious
  broken face, stretching, hole, unshaded grey block, part clipping/floating, or the subject is swallowed by a huge
  placeholder block, judge 0; only clean and complete gets 1.
- Shape/identity items (e.g. "looks like a clone trooper", "recognizable as Vegeta", "R34 shape"): go by whether an
  ordinary person can recognize the intended subject at a glance — blocky but still recognizable → 1; a broken blob
  that cannot be recognized → 0.
- **A part that is "present" but whose form does not hold → judge 0** (this is the item judges most often let
  slide): when an item asks "is there some part", do not just look for "something at that position". If that part
  is melted/collapsed, stretched into mush, interpenetrating or misaligned with the car body/torso, obviously
  missing faces leaving gaps, or is just a flat slab/box standing in for it, then even if the outline position is
  right, judge 0. Example: roof and windshield fused into a wrinkled blob, glass entirely missing leaving only a
  black slot → judge "suv_shape" 0; do not let it pass just because "the overall silhouette is still a boxy SUV".
- Be restrained and unoptimistic: when the evidence is insufficient, judge 0; do not give "benefit of the doubt".

================ 2. Framing ================
This is a common failure mode; check it explicitly and call it out in the note:
- If any of the 4 images is filled by a huge dark/light backdrop, curtain, or ground platform, or the whole frame
  is near-solid blank (subject lost / too small), treat it as FRAMING FAILURE. The more views fail framing, the
  more items such as studio_clean / neutral_bg / "clean presentation" should be judged 0, and the aesthetic score
  should also be pushed down accordingly.
- If the 4 views are almost the same image (no view difference), the camera did not actually orbit; that is
  abnormal — note it.

================ 3. Integrity (0.0~1.0) ================
This is INDEPENDENT of the aesthetic score: aesthetics asks "does it look good / professional", integrity only asks
**"is this geometry broken or not"** — regardless of whether the style is crude or refined, only whether the form
holds. Judge only the geometric form itself; do NOT count ugly colors, plain materials, low-poly style, or lack of
lighting.
Reference bands:
- 0.90~1.00 intact: no broken faces/holes/melting/stretching, parts in place, joints normal, reasonable proportions.
- 0.75~0.89 mostly intact: only a few small seams, slight misalignment, or one or two negligible interpenetrations.
- 0.55~0.74 localized damage: clear missing parts/holes/floating parts/part interpenetration, but the main form
  still holds.
- 0.35~0.54 multiple defects: several parts melted/collapsed, stretched into mush, obvious missing faces leaving
  gaps, or proportions distorted.
- 0.15~0.34 severe deformation: the main mass largely melted/shattered/dismembered, parts scattered and floating,
  the form barely guessable but no longer holding.
- 0.00~0.14 collapse: kneaded into a deformed blob/smooth meatball, swallowed by a huge placeholder block, subject
  completely unrecognizable.
Keep the score consistent with the binary items: if you judged 0 for "part present but form does not hold",
integrity should not be higher than 0.55.
Typical examples: roof and windshield fused into a wrinkled blob, all window glass missing leaving a black slot →
integrity ≈ 0.2; figure missing both arms, hands/feet become floating white boxes, subject tilted off its base →
integrity ≈ 0.1.

================ 4. Aesthetic score (0.0~1.0) ================
Combine shape accuracy, material quality, proportions, composition and presentation professionalism into one
continuous score. Reference bands:
- 0.90~1.00 professional: comparable to product/library renders; accurate shape, well-partitioned materials,
  harmonious proportions, clean framing.
- 0.75~0.89 high completion: subject accurate and recognizable, materials/colors in place, only minor blemishes.
- 0.60~0.74 good: clearly recognizable, basically formed, but obviously simplified, low-poly, or with a few small
  issues.
- 0.40~0.59 crude: blocky/simple, parts roughly complete but low quality, small volume, or local issues.
- 0.20~0.39 poor: severe deformation, framing fails more than half, large blank areas, or colors/proportions
  clearly broken.
- 0.00~0.19 near-failure: subject unrecognizable, swallowed by placeholder blocks, multiple views blank, delivery
  basically invalid.
The score must be consistent with how the binary items passed: it is not allowed to give a high aesthetic score
when many items were judged 0.

================ 5. Output format (strict) ================
Output only one JSON object, with no extra explanation text and no markdown code fences. Structure:
{
  "checks": { "<check_id>": 1, "<check_id>": 0, ... (must cover every given check_id)},
  "check_reasons": { "<check_id>": "short reason: what was / was not seen, and why judged this way", ... },
  "integrity": 0.00,
  "integrity_reason": "one sentence on the basis for the integrity score (point out specifically where broken
faces / melting / missing parts / floating / interpenetration are)",
  "aesthetic": 0.00,
  "aesthetic_reason": "one sentence on the basis for the aesthetic score (including whether framing failed)",
  "note": "one-sentence overall comment (what the subject is + the single most important strength/defect)"
}
All check_ids must and can only use the ids given under TASK image_checks; do not add or rename any."""


def render_dir(slug, qid):
    """定位某 slug/qid 的 4 视角渲染目录。
    deepseek 基线渲染在 sampled_cases/<qid>__*/eval_render；其余模型在 model_runs/<slug>/<qid>/eval_render。"""
    if slug == "deepseek":
        hits = glob.glob(os.path.join(SAMPLED, qid + "__*", "eval_render"))
        return hits[0] if hits else None
    d = os.path.join(RUNS, slug, qid, "eval_render")
    return d if os.path.isdir(d) else None


def load_images(rdir):
    imgs = []
    for v in VIEWS:
        p = os.path.join(rdir, v)
        if os.path.exists(p):
            imgs.append((v, base64.b64encode(open(p, "rb").read()).decode()))
    return imgs


# 11-24: render_views 把离主体较远、被挪出 4 视角取景的一组物体(零件托盘/样品陈列)单独渲成 aside_view.png。
# 只给 rubric 图像条目判官(eval_pipeline.judge_image_one / judge_auto_one), 其余消费者仍只看 4 视角。
AZ_LABEL["aside_view.png"] = "aside object group (a separate group of objects placed apart from the subject in the scene; the 4 azimuth views frame only the subject and this image shoots that group specifically)"
ASIDE_NOTE = ("One additional [aside object group] image is attached: a group of objects placed apart from the subject "
              "in the scene (e.g. a parts tray, a product display). The 4 azimuth views frame only the subject and do "
              "not include this group. For any item that concerns this group (tray/display/spare parts etc.), go by "
              "this image; all other items are still judged from the 4 azimuth views — do not judge 0 just because "
              "this group does not appear in the 4 views.")


def load_aside(rdir):
    p = os.path.join(rdir, "aside_view.png")
    if not os.path.exists(p):
        return []
    return [("aside_view.png", base64.b64encode(open(p, "rb").read()).decode())]


# 11-25: 大地形场景(扁平地形 + 取景隐藏/挪出了天空球、远山等布景)render_views 另渲 scenecam_view.png:
# 模型自己的场景相机、灯光和世界环境。给 rubric 图像条目判官和可用性判官。
AZ_LABEL["scenecam_view.png"] = "scene camera view (the scene camera, lights and world environment the model set up itself)"
SCENECAM_NOTE = ("One additional [scene camera view] image is attached: rendered with the scene camera, lights and "
                 "world environment the model set up itself. This is a large-terrain / distant-view scene: the 4 "
                 "azimuth views use uniform evaluation lighting, hide the sky dome and frame only the terrain "
                 "subject, so distant or fine elements such as far mountains, sky, clouds, grass blades and water "
                 "surface may not be visible in the 4 views. For items about these elements and the overall image "
                 "composition, go by the scene camera view; modelling defects clearly visible in the 4 views (broken "
                 "faces, interpenetration, hovering, missing parts) are still judged as usual — do not let them pass "
                 "just because the scene-camera image looks good.")


def load_scenecam(rdir):
    p = os.path.join(rdir, "scenecam_view.png")
    if not os.path.exists(p):
        return []
    return [("scenecam_view.png", base64.b64encode(open(p, "rb").read()).decode())]


# 11-25: 角色在大场景里很小(角色对角线 < 取景主体 40%)时 render_views 另渲 subject_view.png: 正面 3/4 角色特写。
AZ_LABEL["subject_view.png"] = "subject close-up (the 4 azimuth views frame the whole scene and the character is small; this image shoots the character specifically)"
SUBJECT_NOTE = ("One additional [subject close-up] image is attached: the 4 azimuth views must frame the whole scene "
                "and the character is small within it; this image shoots the character specifically from 30° off its "
                "front. For items about the character itself (looks, clothing, equipment, pose, hands, face, "
                "proportions), go by this image — do not judge 0 just because the character is too small to see "
                "clearly in the 4 views; character defects visible in this image (broken faces, distortion, "
                "interpenetration, missing parts) are judged the same way.")


def load_subject(rdir):
    p = os.path.join(rdir, "subject_view.png")
    if not os.path.exists(p):
        return []
    return [("subject_view.png", base64.b64encode(open(p, "rb").read()).decode())]


def build_prompt(qid, rub_case, instruction):
    checks = rub_case.get("image_checks", [])
    lines = ["# TASK — the original task instruction for this case (the prompt the generating model received):", instruction.strip(), "",
             "# image_checks for this case (judge each binary; ids are fixed and cannot be changed):"]
    for c in checks:
        lines.append("  - id=%s : %s" % (c["id"], c.get("desc", "")))
    lines.append("")
    lines.append("# Case tags: %s   label: %s" % (",".join(rub_case.get("tags", [])), rub_case.get("label", "")))
    lines.append("")
    lines.append("Judge these 4 rendered images strictly according to the scoring rubric given in the system prompt, and output the specified JSON.")
    return "\n".join(lines)


def _log_usage(model, qid, imgs, u, ok):
    """每次判官调用的 token 用量追加到 B3_USAGE_LOG (默认 /logs/verifier/judge_usage.jsonl, 随 Harbor 结果下载), 只记账不影响判分"""
    p = os.environ.get("B3_USAGE_LOG") or ("/logs/verifier/judge_usage.jsonl" if os.path.isdir("/logs/verifier") else "")
    if not p:
        return
    try:
        with open(p, "a") as f:
            f.write(json.dumps({"script": os.path.basename(sys.argv[0]), "model": model, "qid": qid, "n_imgs": len(imgs),
                                "ok": ok, "usage": u, "t": time.time()}) + "\n")
    except Exception:  # noqa: BLE001
        pass


# V3.1.1: max_tokens 4000 -> 16000. 判官先输出 thinking 再出正文, 八维判官(11 图)的 thinking 会吃光 4000,
# 得到 stop_reason=max_tokens 且正文为空 (表现为"空回复"), 重试同样失败 -> 整题 unscored。
def call_vlm(model, qid, imgs, user_text, runid, retries=4, system=None,
             validate=None, max_tokens=16000, errbox=None):
    """Anthropic /v1/messages 流式调用。content = 4 图(各带方位角文字标签) + 评判指令。
    system 默认用 JUDGE_RUBRIC(图像端二值评判); 传入其它 system 可复用本函数做穿模确认等。

    validate: 可选校验器 f(txt)->解析结果或None。**传了就必须校验通过才算成功**,
    否则当失败走 retry。SSE 流偶发在 JSON 中途断掉(实测某 case ~25% 复现), 以前只要
    txt 非空就返回, 上层 parse 再把缺失字段补 0 —— 截断与"真判0"无法区分, 悄悄改分。
    temperature=0: 以前完全没传, 等于跑在默认 1.0 上, 同一产物重判分数会漂。

    errbox: 可选 list, 失败时 append 最后一次失败原因。必须有这个出口 ——
    以前上层只能报"校验重试后仍不可解析", HTTP 502/429 和"模型答得不合格"长一个样,
    排查只能靠猜(实测代理抖一下, 10 题全灭却看不出是网络问题)。
    retries=4 + 指数退避: 代理偶发成片返错(一批 9 次调用 45 秒内全败), 原来 2 次
    退避 2s/5s 跨不过这种窗口, 等于让一次代理抖动否掉整个模型的评测。"""
    base = os.environ["MOMOBENCH_JUDGE_BASE_URL"].rstrip("/")
    url = base if base.endswith("/messages") else (base + "/messages" if base.endswith("/v1") else base + "/v1/messages")
    sk = os.environ["MOMOBENCH_JUDGE_API_KEY"]
    content = []
    for v, b64 in imgs:
        content.append({"type": "text", "text": ("[%s]" if v in ("aside_view.png", "subject_view.png") else "[view %s]") % AZ_LABEL.get(v, v)})
        content.append({"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": b64}})
    content.append({"type": "text", "text": user_text})
    body = {
        "model": model, "max_tokens": max_tokens, "stream": True, "temperature": 0,
        # temperature=0 只是把解码压到近贪心, **不等于可复现**。实测(/tmp/temp_probe.py):
        # 同一高熵请求 temperature=0 打 8 次得 4 种答案(737/734/738/743, 紧密聚拢),
        # temperature=1 得 5 种(含 473/472/673 远离众数) —— 说明代理确实转发了
        # temperature 且确实起作用, 但后端(批处理/MoE)留有残余不确定性, API 层消不掉。
        # 也试过 thinking:{"type":"disabled"}(确实生效, content 只剩 text 块): 同一产物
        # gpt56sol 10 题对照, 票间分歧没降(图像条目都是 1/44), 美学票极差反而从均值
        # 0.027 升到 0.038、可用性分歧 0->1/10, 还白丢了判官的推理过程。故不关 thinking。
        # 残余方差改由 JUDGE_VOTES 投票吸收, 并把票数组留档(aes_votes/check_votes)以便随时量。
        "system": system or JUDGE_RUBRIC,
        "messages": [{"role": "user", "content": content}],
    }
    last = ""
    n429, attempt = 0, 0
    while attempt <= retries:
        req = urllib.request.Request(url, data=json.dumps(body).encode(),
            headers={"Authorization": "Bearer " + sk, "x-api-key": sk, "anthropic-version": "2023-06-01", "Content-Type": "application/json",
                     "Accept": "text/event-stream"})
        try:
            # B3_JUDGE_TIMEOUT: per-request read timeout. Default 300 s (direct neo streams). The RLE verifier image
            # sets 14400: the 8220 gateway buffers the SSE stream, so the first byte only arrives when generation ends.
            r = urllib.request.urlopen(req, timeout=int(os.environ.get("MOMOBENCH_JUDGE_TIMEOUT") or os.environ.get("B3_JUDGE_TIMEOUT", "300")))
            out, _u = [], {}
            for raw in r:
                line = raw.decode("utf-8", "ignore").strip()
                if not line.startswith("data:"):
                    continue
                d = line[5:].strip()
                if d in ("", "[DONE]"):
                    continue
                try:
                    ev = json.loads(d)
                except Exception:
                    continue
                if ev.get("type") == "message_start":
                    _u.update((ev.get("message") or {}).get("usage") or {})
                elif ev.get("type") == "message_delta" and ev.get("usage"):
                    _u.update(ev["usage"])
                if ev.get("type") == "content_block_delta":
                    t = ev.get("delta", {}).get("text", "")
                    if t:
                        out.append(t)
            txt = "".join(out).strip()
            _log_usage(model, qid, imgs, _u, bool(txt))
            if txt:
                if validate is None or validate(txt) is not None:
                    return txt
                last = "回复不合格(len=%d): %s" % (len(txt), txt[:80].replace("\n", " "))
            else:
                last = "空回复(可能只出了 thinking 块或流被掐断)"
        except urllib.error.HTTPError as e:
            detail = ""
            try:
                detail = e.read().decode("utf-8", "ignore")[:160].replace("\n", " ")
            except Exception:
                pass
            last = "HTTP %s %s" % (e.code, detail)
            # 429 = 每分钟 token 配额(与在跑的批次共用 key): 退避必须跨过 1 分钟窗口, 且不占普通重试次数, 最多 10 次
            if e.code == 429 and n429 < 10:
                n429 += 1
                time.sleep(min(30 * n429, 120) + random.uniform(0, 20))
                continue
        except Exception as e:
            last = repr(e)[:160]
        if attempt < retries:
            time.sleep(3 * (2 ** attempt))      # 3/6/12/24s
        attempt += 1
    if errbox is not None:
        errbox.append(last)
    return None


def parse_verdict(text, check_ids, strict=False):
    """从模型回复里抽 JSON, clamp 美学分与形态完整度。返回规范 verdict dict 或 None。

    strict=True(判官必须用): 回复不完整就返回 None 交给 call_vlm 重试 ——
    缺任一 check_id、或 aesthetic/integrity 不是数, 都算失败。非 strict 的宽松补 0 行为
    会把"流被截断"伪装成"真判 0 + 美学分 0.0", 是无声改分的根源。"""
    if not text:
        return None
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None
    try:
        d = json.loads(m.group(0))
    except Exception:
        return None
    checks_in = d.get("checks", {}) or {}
    reasons_in = d.get("check_reasons", {}) or {}
    if strict and any(cid not in checks_in for cid in check_ids):
        return None
    checks, reasons = {}, {}
    for cid in check_ids:
        v = checks_in.get(cid)
        checks[cid] = 1 if (v in (1, True, "1", "yes", "true")) else 0
        reasons[cid] = str(reasons_in.get(cid, ""))[:300]
    nums = {}
    for key in ("aesthetic", "integrity"):
        try:
            nums[key] = max(0.0, min(1.0, float(d.get(key))))
        except Exception:
            if strict:
                return None
            nums[key] = 0.0
    return {"checks": checks, "check_reasons": reasons,
            "aesthetic": round(nums["aesthetic"], 3),
            "aesthetic_reason": str(d.get("aesthetic_reason", ""))[:400],
            "integrity": round(nums["integrity"], 3),
            "integrity_reason": str(d.get("integrity_reason", ""))[:400],
            "note": str(d.get("note", ""))[:300]}


# ======================================================================
# 判官投票(三个判官共用唯一实现)
# ----------------------------------------------------------------------
# 动机: 单次采样的判官方差实测很大 —— 同一批产物重判, 逐题 |Δtotal| 均值 .049
# / P90 .206, 可用性档位翻转 7/40。temperature=0 压掉大部分, 投票兜住残余的
# 后端不确定性, 并且把"残余方差多大"变成可直接从产物里量出来的东西(votes 字段)。
# ======================================================================
JUDGE_VOTES = 5


def vote_call(model, qid, imgs, user_text, parse, system=None, votes=JUDGE_VOTES):
    """投 votes 票, 每票 call_vlm(validate=parse) 自带校验重试。
    返回 (parsed_list, errs); parsed_list 只含校验通过的票, 全失败则为空。
    errs 带 call_vlm 报上来的真实原因(HTTP码/空回复/回复不合格), 别再只说"不可解析"。"""
    parsed, errs = [], []
    for i in range(votes):
        box = []
        try:
            txt = call_vlm(model, qid, imgs, user_text, str(uuid.uuid4()),
                           system=system, validate=parse, errbox=box)
        except Exception as e:
            errs.append("vote%d 调用异常%s" % (i, repr(e)[:60]))
            continue
        v = parse(txt) if txt else None
        if v is None:
            errs.append("vote%d %s" % (i, box[0] if box else "parse 返回 None"))
            continue
        parsed.append(v)
    return parsed, errs


def median_of(vals):
    s = sorted(vals)
    return s[len(s) // 2]


def aggregate_image_votes(parsed, check_ids):
    """图像端多票聚合: 美学分与形态完整度各取中位数; 每条 check 取多数(≥半数判1),
    平票判 0(从严, 与 JUDGE_RUBRIC「证据不足一律判 0」同口径)。
    理由逐条取"投了多数值的那一票", 保证理由↔判定自洽; note/aesthetic_reason 取
    美学分等于中位数的那一票, integrity_reason 取完整度等于中位数的那一票。
    votes 原始值一并留档供事后量方差。"""
    aes_votes = [p["aesthetic"] for p in parsed]
    aes = median_of(aes_votes)
    rep = next(p for p in parsed if p["aesthetic"] == aes)
    int_votes = [p.get("integrity", 0.0) for p in parsed]
    integ = median_of(int_votes)
    irep = next(p for p in parsed if p.get("integrity", 0.0) == integ)
    n = len(parsed)
    checks, reasons, check_votes = {}, {}, {}
    for cid in check_ids:
        vs = [int(p["checks"].get(cid, 0)) for p in parsed]
        val = 1 if sum(vs) * 2 > n else 0
        checks[cid] = val
        check_votes[cid] = vs
        src = next((p for p, v in zip(parsed, vs)
                    if v == val and p["check_reasons"].get(cid)), None)
        reasons[cid] = (src or rep)["check_reasons"].get(cid, "")
    return {"checks": checks, "check_reasons": reasons, "aesthetic": aes,
            "aesthetic_reason": rep["aesthetic_reason"],
            "integrity": integ, "integrity_reason": irep.get("integrity_reason", ""),
            "note": rep["note"], "n_votes": n, "aes_votes": aes_votes,
            "int_votes": int_votes, "check_votes": check_votes}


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
    check_ids = [c["id"] for c in rub_case.get("image_checks", [])]
    prompt = build_prompt(qid, rub_case, instr.get(qid, ""))
    t0 = time.time()
    parsed, errs = vote_call(model, qid, imgs, prompt,
                             lambda t: parse_verdict(t, check_ids, strict=True),
                             votes=votes)
    dt = round(time.time() - t0, 1)
    if not parsed:
        return qid, None, "all_votes_failed(%.1fs) %s" % (dt, " | ".join(errs)[:400])
    v = aggregate_image_votes(parsed, check_ids)
    npass = sum(v["checks"].values())
    return qid, v, "ok %.1fs %d/%d integ=%.2f aes=%.2f (%d/%d票%s)" % (
        dt, npass, len(check_ids), v["integrity"], v["aesthetic"], len(parsed), votes,
        " " + " | ".join(errs)[:200] if errs else "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--slug", required=True, help="deepseek / gpt56sol / ...")
    ap.add_argument("--qid", nargs="*", help="指定题号(默认全部10题)")
    ap.add_argument("--root", default=None,
                    help="case 根目录; 给了就只判该根下实际存在的题。rubric.json 是全题库, "
                         "一个 slug 只覆盖其中一部分, 不限制会把没有产物的题当缺判。")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--out", default=None, help="默认 eval_env/image_verdicts_<slug>_vlm.json")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--votes", type=int, default=JUDGE_VOTES, help="每题投票数(默认3, 取中位/多数)")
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
    out_path = args.out or os.path.join(EENV, "image_verdicts_%s_vlm.json" % args.slug)

    print("judge model = %s   slug = %s   %d cases × %d 票 -> %s"
          % (args.model, args.slug, len(qids), args.votes, out_path), flush=True)
    verdicts = {"_doc": "VLM(%s) automatic image-side verdict; scoring rubric in vlm_judge.py JUDGE_RUBRIC; "
                        "temperature=0, %d votes (aesthetic/integrity take the median, checks take the majority); slug=%s"
                        % (args.model, args.votes, args.slug)}
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(judge_one, args.slug, q, args.model, rub, instr, args.votes): q
                for q in qids}
        for f in as_completed(futs):
            qid, v, msg = f.result()
            print("[%s] %s" % (qid, msg), flush=True)
            if v is not None:
                verdicts[qid] = v
    done = [q for q in qids if q in verdicts]
    miss = [q for q in qids if q not in verdicts]
    json.dump(verdicts, open(out_path, "w"), ensure_ascii=False, indent=1)
    print("\nwrote %s  (%d/%d cases judged)" % (out_path, len(done), len(qids)), flush=True)
    if miss:
        # 硬失败: 缺判会让 score_engine 把 L3_image 当 0、L2_aes 当 N/A(白扣约 0.09),
        # 以前只打印提示、退出码 0, 于是上层继续打分、产出一份悄悄错掉的榜单。
        sys.exit("缺判 %d/%d 题: %s\n该产物**不可用于打分**, 请排查渲染图/代理后复跑。"
                 % (len(miss), len(qids), miss))


if __name__ == "__main__":
    main()


