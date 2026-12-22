#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""一体化评测编排器（唯一入口）。

输入 = case 题面(instructions.json 按 qid) + 模型产物(每个 <root>/<qid>/ 下的
gen_script.py 或已构建的 model.blend)；一条命令跑完整条评测流水线并直接出每题得分 + 排名：

  build(blender_runner) → audit → render(4视角) → clip(几何预筛)
  → L2(siglip/dino, venv) → aggregate → VLM图像端判定 → VLM穿模确认(几何候选)
  → score_engine(冻结 cal) → 排名表

架构约束: audit/render/clip 跑 Blender 内嵌 python; L2 跑 venv(torch/transformers);
VLM 是纯 HTTP。三者不能同进程, 故本脚本是 orchestrator, subprocess 调各专用步骤,
不重写任何已验证逻辑。单 case 失败写占位 json, 不中断整批(门禁自然判 0)。

用法:
  export MOMOBENCH_JUDGE_BASE_URL=... MOMOBENCH_JUDGE_API_KEY=...
  python3 eval_pipeline.py --root /path/to/model_runs/<slug> --slug <slug>
  python3 eval_pipeline.py --root ... --slug gpt56sol --qid q02542 q08194 --skip-build
  python3 eval_pipeline.py --root ... --slug foo --cal within-batch --samples 24
"""
import os, sys, json, glob, time, argparse, subprocess, uuid, re
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

EENV = "/opt/b3bench/eval_env"
BL_SYSROOT = "/opt/b3bench/sysroot"
BL_BIN = os.path.join(EENV, "blender-5.0.1-linux-x64/blender")
VENV = os.path.join(EENV, "venv/bin/python")
CAL_SHARED = os.path.join(EENV, "cal_shared.json")
INSTR_PATH = os.path.join(EENV, "instructions.json")
RUBRIC_PATH = os.path.join(EENV, "rubric.json")
# 题面自动拆解的图像端 checkpoint 缓存(跨模型共享: 由题面决定, 与模型无关 → 保证可比)。
AUTO_CKPT_PATH = os.path.join(EENV, "auto_checks.json")
LEVELS = {"none": 1.0, "minor": 0.9, "moderate": 0.75, "severe": 0.55}
CLIP_VOTES = 3      # 穿模裁定投票数(取中位数), 压 VLM 单次方差
GEN_MODEL_DEFAULT = "claude-opus-5-5"   # checkpoint 生成用强文本模型

sys.path.insert(0, EENV)
import vlm_judge  # 复用 load_images/build_prompt/call_vlm/parse_verdict (不改其逻辑)

# ---------------------------------------------------------------------------
# 穿模确认判官细则(CLIP_JUDGE_RUBRIC): 几何端只给"候选穿插 pair", 由 VLM 看 4 视角
# 确认是否存在"肉眼可见"的穿插/异常突出, 并定级。纯几何无法区分正常装配嵌套(护甲叠片/
# 轮辋入胎/眼球套眼眶/仪表圈套表盘)与真穿模, 故最终严重度以图像为准。
# ---------------------------------------------------------------------------
CLIP_JUDGE_RUBRIC = """You are a strict, professional 3D interpenetration reviewer. Someone used a text prompt to have a
generative model produce a Blender scene, and 4 images were rendered from 4 horizontal azimuths (45°/135°/225°/315°,
elevation about 20°). A geometry detector has pre-screened several "suspected interpenetrating part pairs" (see
SUSPECT PAIRS in the user text). Using **only these 4 images**, decide whether these suspected interpenetrations
constitute a **visually obvious** clipping defect, and give a scene-level severity.

Key distinction (**normal assembly nesting ≠ clipping**; the following count as none even if they embed
geometrically):
- Rim set into the tire, brake disc into the hub, spokes into the rim; armor plates / pauldrons / bracers
  overlapping; cuff/collar around the arm; eyeball/iris/pupil set into the eye socket; brass bezel around a gauge
  face; grille slats set into the front of the car; teeth into the gums; screw/washer into a hole; saddle/shorts
  touching the frame; hair/cap over the scalp; lens into the frame — these are by-design assembly, not clipping.

**This item judges only one defect: "clipping (parts stabbing through each other)".** The following two classes are
**not** this item and are already penalized separately elsewhere; do **not** raise the severity because of them (if
there is no true interpenetration besides them, judge none):
- Scale/placeholder failure: some part is absurdly sized (e.g. a giant block/sphere swallowing the subject, a part
  off by tens of times). This comes from "forgot to scale" and is handled by the image-side deform/aesthetic and the
  usability judge.
- Whole-body collapse/deformation failure: the subject is no longer formed, mushed into a blob, fragments hovering,
  unrecognizable. This is "modelling failure", handled by the image-side no_broken/deform_ok and the usability judge.
  In such scenes almost everything interpenetrates, but that is the **result** of the collapse, not a separate
  clipping defect.
Criterion: assume the part's size/shape is correct — is its **relative position** to other parts still wrong? Only
then is it clipping.

Cases that count as a clipping defect (more severe = higher level):
- none    : no abnormal interpenetration/protrusion visible; or the suspected pair is actually the normal assembly
            nesting above; or the only problem is scale/collapse failure.
- minor   : slight, unobtrusive surface intersection/edge overlap, visible only up close, does not hurt overall
            readability.
- moderate: clearly visible part interpenetration (e.g. a handlebar through the torso, a limb into the body, a skirt
            panel through the thigh, a prop through a wall), hurts the look but the subject is still recognizable.
- severe  : multiple or large-area parts stabbing through each other, and **each part's own size and shape is normal**,
            purely misplaced to the point of breaking the structure.

Output requirement: output only one JSON object, with no extra text and no markdown fences:
{"sev":"none|minor|moderate|severe","note":"one sentence: which interpenetration was / was not seen and why judged so (name the parts)"}"""


# ---------------------------------------------------------------------------
# subprocess 封装
# ---------------------------------------------------------------------------
def _rb_env():
    e = dict(os.environ)
    e["LD_LIBRARY_PATH"] = BL_SYSROOT + ":" + e.get("LD_LIBRARY_PATH", "")
    return e

def run(cmd, timeout, env=None, cwd=None):
    """跑子进程, 返回 (ok, stdout+stderr)。超时/异常不抛, 返回 (False, msg)。"""
    try:
        p = subprocess.run(cmd, timeout=timeout, env=env, cwd=cwd,
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        return p.returncode == 0, p.stdout.decode("utf-8", "ignore")
    except subprocess.TimeoutExpired:
        return False, "TIMEOUT(%ss)" % timeout
    except Exception as e:
        return False, repr(e)[:200]

def blender(args, timeout):
    return run([BL_BIN, "--background"] + args, timeout, env=_rb_env())


# ---------------------------------------------------------------------------
# 逐 case 步骤: build / audit / render / clip (都跑 Blender 内嵌 python)
# ---------------------------------------------------------------------------
def step_build(cdir, skip_build):
    """gen_script.py → model.blend。skip_build 或已有 blend 则跳过构建。"""
    blend = os.path.join(cdir, "model.blend")
    script = os.path.join(cdir, "gen_script.py")
    log = os.path.join(cdir, "run_log.txt")
    if skip_build or os.path.exists(blend):
        return os.path.exists(blend), "skip(exists)" if os.path.exists(blend) else "no_blend"
    if not os.path.exists(script):
        return False, "no_gen_script"
    ok, _ = blender(["--python", os.path.join(EENV, "blender_runner.py"),
                     "--", script, blend, log], timeout=900)
    st = ""
    if os.path.exists(log):
        for ln in open(log):
            if ln.startswith("STATUS="):
                st = ln.strip().split("=", 1)[1]; break
    return os.path.exists(blend), "built(status=%s)" % (st or "?")

def step_audit(cdir):
    blend = os.path.join(cdir, "model.blend")
    out = os.path.join(cdir, "audit.json")
    if not os.path.exists(blend):
        json.dump({"ok": False, "gate": "NO_BLEND"}, open(out, "w"))
        return
    blender([blend, "--python", os.path.join(EENV, "audit_blend.py"), "--", out], timeout=300)
    if not os.path.exists(out):
        json.dump({"ok": False, "gate": "AUDIT_FAIL"}, open(out, "w"))

RENDER_RUNGS = (0, 1, 3)

def step_render(cdir, samples, skip_render=False):
    blend = os.path.join(cdir, "model.blend")
    rdir = os.path.join(cdir, "eval_render")
    existing = glob.glob(os.path.join(rdir, "view_*.png"))
    if skip_render and len(existing) >= 4:
        return len(existing)             # 复用已有渲染(已验证的产物)
    if not os.path.exists(blend):
        return 0
    os.makedirs(rdir, exist_ok=True)
    # rung 0 渲出 4 张却是空帧(取景问题)时依次试 rung 1、rung 3(见 render_rungs), 每档都记进 render_attempts.json;
    # rung 0 正常的题成像不变。仍是空帧则交给下面的空帧门禁。
    attempts = []
    for rung in RENDER_RUNGS:
        for f in glob.glob(os.path.join(rdir, "view_*.png")):
            os.remove(f)
        env = _rb_env()
        env["RENDER_RUNG"] = str(rung)
        ok, out = run([BL_BIN, "--background", blend, "--python", os.path.join(EENV, "render_views.py"),
                       "--", rdir, str(samples)], int(os.environ.get("B3_RENDER_TIMEOUT", "1800")), env=env)
        try:
            rep = json.load(open(os.path.join(rdir, "render_report.json")))
        except Exception:
            rep = None
        n = len(glob.glob(os.path.join(rdir, "view_*.png")))
        attempts.append(rep or {"rung": rung, "n_views": n})
        # 11-12 Cycles 崩溃兜底: 渲染进程没跑完(本档没写 render_report, 也不是超时)且不足 4 张 = Blender/Cycles 崩溃
        # (q09263/q09393: Cycles 对交付场景段错误, EEVEE 正常)。写 engine_fallback.json, 用 EEVEE 按同一档重渲;
        # 之后本 case 的特写/遮挡/动画帧渲染都读这个标记用 EEVEE。正常出图的题不受影响。
        if (not (rep and rep.get("rung") == rung) and n < 4 and not out.startswith("TIMEOUT(")
                and not os.path.exists(os.path.join(cdir, "engine_fallback.json"))):
            json.dump({"engine": "EEVEE", "reason": "cycles_crash", "rung": rung, "n_views_cycles": n,
                       "tail": out[-600:]}, open(os.path.join(cdir, "engine_fallback.json"), "w"), ensure_ascii=False)
            for f in glob.glob(os.path.join(rdir, "view_*.png")):
                os.remove(f)
            run([BL_BIN, "--background", blend, "--python", os.path.join(EENV, "render_views.py"),
                 "--", rdir, str(samples)], int(os.environ.get("B3_RENDER_TIMEOUT", "1800")), env=env)
            try:
                rep = json.load(open(os.path.join(rdir, "render_report.json")))
            except Exception:
                rep = None
            attempts.append(dict(rep or {"rung": rung, "n_views": len(glob.glob(os.path.join(rdir, "view_*.png")))},
                                 engine_fallback="EEVEE"))
        if not (rep and rep.get("rung") == rung and rep.get("blank") and rep.get("n_views") == 4):
            break
    json.dump(attempts, open(os.path.join(rdir, "render_attempts.json"), "w"), ensure_ascii=False)
    return len(glob.glob(os.path.join(rdir, "view_*.png")))

def step_occl(cdir, qid):
    """V3.1.4: 为脚本检查命中的部件渲隔离特写(occl/), 供图像端遮挡复核。失败不影响主流程。"""
    blend = os.path.join(cdir, "model.blend")
    if not os.path.exists(blend):
        return 0
    try:
        rc = json.load(open(RUBRIC_PATH))["cases"].get(qid) or {}
    except Exception:
        return 0
    groups = []
    for sc in rc.get("script_checks", []):
        a = sc.get("args", {})
        if sc.get("checker") == "names_match":
            pat = "|".join("(?:%s)" % p for p in a.get("patterns_all", []))
        elif sc.get("checker") == "names_count_ge":
            pat = a.get("pattern", "")
        else:
            continue
        if pat:
            groups.append({"gid": sc["id"], "pattern": pat})
    if not groups:
        return 0
    odir = os.path.join(cdir, "occl")
    os.makedirs(odir, exist_ok=True)
    gj = os.path.join(odir, "groups.json")
    json.dump(groups, open(gj, "w"), ensure_ascii=False)
    blender([blend, "--python", os.path.join(EENV, "occlusion_views.py"), "--", odir, gj], timeout=900)
    return len(glob.glob(os.path.join(odir, "*.png")))

def step_clip(cdir):
    blend = os.path.join(cdir, "model.blend")
    out = os.path.join(cdir, "clip.json")
    if not os.path.exists(blend):
        json.dump({"no_blend": True}, open(out, "w"))
        return
    blender([blend, "--python", os.path.join(EENV, "clip_detect.py"), "--", out], timeout=600)
    if not os.path.exists(out):
        json.dump({"no_blend": True}, open(out, "w"))


# ---------------------------------------------------------------------------
# 批处理步骤: L2(siglip/dino, venv 一次性载模型) / aggregate
# ---------------------------------------------------------------------------
def step_l2(case_dirs):
    env = dict(os.environ)
    env["HF_HUB_OFFLINE"] = "1"; env["TRANSFORMERS_OFFLINE"] = "1"
    ok, out = run([VENV, os.path.join(EENV, "siglip_dino_score.py")] + case_dirs,
                  timeout=3600, env=env)
    return ok, out

def step_aggregate(root):
    ok, out = run([sys.executable, os.path.join(EENV, "aggregate_report.py"), root], timeout=300)
    return ok, out


# ---------------------------------------------------------------------------
# VLM 图像端判定: 复用 vlm_judge 的 helper, 但用显式渲染目录(绕开其写死的 render_dir)
# ---------------------------------------------------------------------------
def judge_image_one(qid, cdir, model, rub, instr, votes):
    """返回 (qid, verdict|None, msg, fatal)。
    fatal=True 只给"判官/代理失败"; 产物自身没渲染出图(renders<2)不算 fatal ——
    那是被测产物坏了, 由 score_engine 的门禁判 0, 不该让整条流水线停。"""
    rub_case = rub["cases"].get(qid)
    if not rub_case:
        return qid, None, "no_rubric", False
    rdir = os.path.join(cdir, "eval_render")
    imgs = vlm_judge.load_images(rdir)
    if len(imgs) < 2:
        return qid, None, "renders<2(%d)" % len(imgs), False
    check_ids = [c["id"] for c in rub_case.get("image_checks", [])]
    prompt = vlm_judge.build_prompt(qid, rub_case, instr.get(qid, ""))
    ax = vlm_judge.load_aside(rdir)          # 11-24: 被挪出 4 视角取景的零件托盘/陈列组
    if ax:
        imgs = imgs + ax
        prompt = prompt + "\n" + vlm_judge.ASIDE_NOTE
    sx = vlm_judge.load_scenecam(rdir)       # 11-25: 大地形场景的场景相机视角
    if sx:
        imgs = imgs + sx
        prompt = prompt + "\n" + vlm_judge.SCENECAM_NOTE
    jx = vlm_judge.load_subject(rdir)        # 11-25: 大场景里的小角色特写
    if jx:
        imgs = imgs + jx
        prompt = prompt + "\n" + vlm_judge.SUBJECT_NOTE
    t0 = time.time()
    parsed, errs = vlm_judge.vote_call(
        model, qid, imgs, prompt,
        lambda t: vlm_judge.parse_verdict(t, check_ids, strict=True), votes=votes)
    dt = round(time.time() - t0, 1)
    if not parsed:
        return qid, None, "all_votes_failed(%.1fs) %s" % (dt, " | ".join(errs)[:400]), True
    v = vlm_judge.aggregate_image_votes(parsed, check_ids)
    try:                                    # V3.1.4: 被遮挡部件的隔离特写复核(失败则保持原判)
        import occlusion_recheck
        occ_msg = occlusion_recheck.recheck(qid, cdir, model, rub_case, instr.get(qid, ""), v, votes)
    except Exception as e:
        occ_msg = "occl recheck error %r" % (e,)
    npass = sum(v["checks"].values())
    return qid, v, "ok %.1fs %d/%d integ=%.2f aes=%.2f (%d/%d票) %s" % (
        dt, npass, len(check_ids), v["integrity"], v["aesthetic"], len(parsed), votes, occ_msg), False

def run_image_judge(case_dirs_map, model, workers, votes):
    rub = json.load(open(RUBRIC_PATH)); instr = json.load(open(INSTR_PATH))
    verdicts = {"_doc": "VLM(%s) automatic image-side verdict; rubric in vlm_judge.JUDGE_RUBRIC; "
                        "temperature=0, %d votes (median for aesthetic/integrity, majority for binary checks)" % (model, votes)}
    fatal = []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(judge_image_one, q, d, model, rub, instr, votes): q
                for q, d in case_dirs_map.items()}
        for f in as_completed(futs):
            qid, v, msg, is_fatal = f.result()
            print("  [img %s] %s" % (qid, msg), flush=True)
            if v is not None:
                verdicts[qid] = v
            elif is_fatal:
                fatal.append("%s: 图像端判官失败(%s)" % (qid, msg))
    return verdicts, fatal


# ---------------------------------------------------------------------------
# 题面自动 checkpoint: 用强文本模型把题面拆成"看图可证伪"的二值检查点, 再用 VLM
# 核查其在 4 视角渲染里是否成立。checkpoint 由题面决定(与模型无关) → 跨模型共享缓存,
# 保证可比; VLM 核查结果并入 L3_image(图像端达成), 融进现有评分, 不改分层权重。
# ---------------------------------------------------------------------------
CKPT_GEN_RUBRIC = """You are a test-point (checkpoint) design expert for 3D asset evaluation. You are given a task (TASK) that asks a
generative model to produce a Blender 3D scene from a text prompt. Break the task's **hard requirements that can be
verified by eye from the rendered images** into a set of mutually independent binary checkpoints.
Keep only points that "can be judged true/false just by looking at the image", covering the following dimensions
(not every task has all of them):
- existence: whether the key objects/parts named in the task appear (e.g. "bread", "spare tire", "helmet antenna",
  "stool").
- attribute: key shape features (e.g. "tall racing spoiler", "rounded cockpit", "knee-high boots").
- material: the required material quality (e.g. "glossy reflective white armor", "worn metal trim", "kraft-paper
  wrinkled texture").
- color: explicitly required colors (e.g. "dark red hair", "red frame", "golden crown").
Do not generate points that need scripts/physics/armature internal state to judge (those are checked separately on the
script side); do not split one sentence into duplicate points; each point focuses on one falsifiable fact, described in
an affirmative sentence. 6~12 points per task is appropriate.
Output strict JSON, with no extra text and no markdown fences:
{"checkpoints":[{"id":"auto_xxx","desc":"one sentence stating the fact to verify (affirmative)","kind":"existence|attribute|material|color"}, ...]}
id uses lowercase letters + underscores, starts with auto_, and is unique within the task."""


def call_text(model, task, user_text, system, retries=2):
    """纯文本(无图)调用, 用于 checkpoint 生成。Anthropic /v1/messages 非流式。"""
    base = os.environ["MOMOBENCH_JUDGE_BASE_URL"].rstrip("/")
    url = base if base.endswith("/messages") else (base + "/messages" if base.endswith("/v1") else base + "/v1/messages")
    sk = os.environ["MOMOBENCH_JUDGE_API_KEY"]
    body = {"model": model, "max_tokens": 3000, "stream": False, "system": system,
            "messages": [{"role": "user", "content": [{"type": "text", "text": user_text}]}],
            }
    last = ""
    for attempt in range(retries + 1):
        try:
            req = urllib.request.Request(url, data=json.dumps(body).encode(),
                headers={"Authorization": "Bearer " + sk, "x-api-key": sk, "anthropic-version": "2023-06-01", "Content-Type": "application/json"})
            r = urllib.request.urlopen(req, timeout=int(os.environ.get("MOMOBENCH_JUDGE_TIMEOUT") or os.environ.get("B3_JUDGE_TIMEOUT", "180")))
            d = json.loads(r.read().decode("utf-8", "ignore"))
            txt = "".join(b.get("text", "") for b in d.get("content", []) if b.get("type") == "text").strip()
            if txt:
                return txt
            last = "empty"
        except Exception as e:
            last = repr(e)[:120]
        time.sleep(2 + attempt * 3)
    return None


def _parse_checkpoints(txt):
    """从生成回复抽 checkpoints JSON: 去重、补 auto_ 前缀、过滤空描述。"""
    if not txt:
        return []
    m = re.search(r"\{.*\}", txt, re.S)
    if not m:
        return []
    try:
        d = json.loads(m.group(0))
    except Exception:
        return []
    out, seen = [], set()
    for c in d.get("checkpoints", []) or []:
        cid = str(c.get("id", "")).strip().lower()
        if not cid:
            continue
        if not cid.startswith("auto_"):
            cid = "auto_" + cid
        if cid in seen:
            continue
        desc = str(c.get("desc", "")).strip()
        if not desc:
            continue
        seen.add(cid)
        out.append({"id": cid, "desc": desc, "kind": str(c.get("kind", "")).strip() or "attribute"})
    return out


def gen_checkpoints(qids, instr, model, cache_path, force=False):
    """为每题生成/读取 checkpoint。缓存按 qid 共享(与模型无关), 已有则复用。返回 {qid: [ckpt,...]}。"""
    cases = {}
    if os.path.exists(cache_path) and not force:
        try:
            cases = (json.load(open(cache_path)) or {}).get("cases", {}) or {}
        except Exception:
            cases = {}
    changed = False
    for qid in qids:
        if cases.get(qid) and not force:
            continue
        text = instr.get(qid, "")
        if not text:
            print("  [ckpt %s] 无题面, 跳过" % qid, flush=True)
            continue
        user = "# TASK — the original instruction for this case:\n" + text.strip() + "\n\nOutput this case's checkpoints JSON according to the system rubric."
        cps = _parse_checkpoints(call_text(model, qid, user, CKPT_GEN_RUBRIC))
        if cps:
            cases[qid] = cps
            changed = True
            print("  [ckpt %s] %d 条" % (qid, len(cps)), flush=True)
        else:
            print("  [ckpt %s] 生成失败/空" % qid, flush=True)
    if changed:
        json.dump({"_doc": "image-side checkpoints auto-decomposed from the instruction (shared across models, model-independent)",
                   "gen_model": model, "cases": cases},
                  open(cache_path, "w"), ensure_ascii=False, indent=1)
    return cases


def judge_auto_one(qid, cdir, model, auto_cases, instr):
    """VLM 核查某题 auto checkpoint: 复用 vlm_judge 的图像端判定(把 ckpt 当 image_checks 喂)。"""
    cps = auto_cases.get(qid) or []
    if not cps:
        return qid, None, "no_ckpt"
    rdir = os.path.join(cdir, "eval_render")
    imgs = vlm_judge.load_images(rdir)
    if len(imgs) < 2:
        return qid, None, "renders<2(%d)" % len(imgs)
    synth = {"image_checks": cps, "tags": [], "label": ""}
    check_ids = [c["id"] for c in cps]
    prompt = vlm_judge.build_prompt(qid, synth, instr.get(qid, ""))
    ax = vlm_judge.load_aside(rdir)          # 11-24: 同 judge_image_one
    if ax:
        imgs = imgs + ax
        prompt = prompt + "\n" + vlm_judge.ASIDE_NOTE
    sx = vlm_judge.load_scenecam(rdir)       # 11-25: 同 judge_image_one
    if sx:
        imgs = imgs + sx
        prompt = prompt + "\n" + vlm_judge.SCENECAM_NOTE
    jx = vlm_judge.load_subject(rdir)        # 11-25: 大场景里的小角色特写
    if jx:
        imgs = imgs + jx
        prompt = prompt + "\n" + vlm_judge.SUBJECT_NOTE
    t0 = time.time()
    # 与另三个判官同口径: strict 解析当校验器, 截断/缺条目就重试, 不再补 0。
    # (AUTO=0 时本函数不跑; 保持口径一致, 免得这里留一个无声补 0 的后门。)
    val = lambda t: vlm_judge.parse_verdict(t, check_ids, strict=True)
    try:
        txt = vlm_judge.call_vlm(model, qid, imgs, prompt, str(uuid.uuid4()), validate=val)
    except Exception as e:
        return qid, None, "vlm_err %s" % repr(e)[:80]
    v = val(txt) if txt else None
    dt = round(time.time() - t0, 1)
    if v is None:
        return qid, None, "parse_fail(%.1fs)" % dt
    npass = sum(v["checks"].values())
    return qid, v, "ok %.1fs %d/%d" % (dt, npass, len(check_ids))


def run_auto_check(case_dirs_map, model, workers, auto_cases, instr):
    av = {}
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(judge_auto_one, q, d, model, auto_cases, instr): q
                for q, d in case_dirs_map.items()}
        for f in as_completed(futs):
            qid, v, msg = f.result()
            print("  [autochk %s] %s" % (qid, msg), flush=True)
            if v is not None:
                av[qid] = v
    return av


# ---------------------------------------------------------------------------
# VLM 穿模确认: 只对几何预筛出候选(geo_candidate)的 case 发图确认; 其余直接 none
# ---------------------------------------------------------------------------
def parse_clip(txt):
    """穿模裁定解析: 必须给出合法 sev 才算成功, 否则返回 None 交给 call_vlm 重试。
    以前「抽不出 JSON / sev 非法」一律默认 none(=不扣分), 等于把解析失败当成合格。"""
    if not txt:
        return None
    m = re.search(r"\{.*\}", txt, re.S)
    if not m:
        return None
    try:
        d = json.loads(m.group(0))
    except Exception:
        return None
    sev = str(d.get("sev", "")).lower().strip()
    if sev not in LEVELS:
        return None
    return {"sev": sev, "note": str(d.get("note", ""))[:300]}

def confirm_clip_one(qid, cdir, model, votes=CLIP_VOTES):
    """返回 (qid, verdict, msg, fatal)。verdict 里带 "error" = 未能裁定 ——
    score_engine 对门禁通过的 case 见到 error 会硬失败, gate=0 的不追究。"""
    cp = os.path.join(cdir, "clip.json")
    geo = {}
    if os.path.exists(cp):
        try: geo = json.load(open(cp))
        except Exception: geo = {}
    pairs = geo.get("candidate_pairs", []) or []
    geo_pair = ";".join("%s×%s" % (p.get("a"), p.get("b")) for p in pairs[:4])
    if not geo.get("geo_candidate"):
        return qid, {"sev": "none", "factor": 1.0, "geo_pair": "",
                     "note": "geometry pre-screen found no candidate interpenetration (clip_geo=%s)" % geo.get("clip_geo"),
                     "clip_geo": geo.get("clip_geo")}, "none(no-cand)", False
    rdir = os.path.join(cdir, "eval_render")
    imgs = vlm_judge.load_images(rdir)
    if len(imgs) < 2:
        # 以前"无足够渲染图"保守判 none(=白送不扣分)。现在标 error: 产物连图都没渲出来
        # 本该走 gate=0; 若它居然过了门禁, score_engine 会因这个 error 硬失败。
        return qid, {"error": "renders<2(%d), cannot confirm the geometry candidate interpenetration" % len(imgs),
                     "geo_pair": geo_pair, "clip_geo": geo.get("clip_geo")}, "ERR(no-img)", False
    lines = ["# SUSPECT PAIRS (geometry pre-screen suspected interpenetrating part pairs; check each against these 4 images for a real visible interpenetration):"]
    for p in pairs:
        lines.append("  - %s  ×  %s   (containment=%s, small-part penetrated-face share=%s, volume ratio=%s, geometry candidate level=%s)" %
                     (p.get("a"), p.get("b"), p.get("contain"), p.get("surf"),
                      p.get("vol_ratio"), p.get("geo_sev")))
    lines.append("\nJudge the scene-level severity according to the given system [clipping review rubric], and output the specified JSON.")
    user = "\n".join(lines)
    # 单次 VLM 裁定方差明显(实测同一 case 在 moderate/minor 间跳), 故投票取中位数。
    # 中位数而非众数: 严重度是有序量, 中位数对单次离群更稳。
    t0 = time.time()
    parsed, errs = vlm_judge.vote_call(model, qid, imgs, user, parse_clip,
                                       system=CLIP_JUDGE_RUBRIC, votes=votes)
    dt = round(time.time() - t0, 1)
    if not parsed:
        return qid, {"error": "all_votes_failed: %s" % " | ".join(errs)[:400],
                     "geo_pair": geo_pair, "clip_geo": geo.get("clip_geo")}, "ERR(vlm)", True
    order = ["none", "minor", "moderate", "severe"]
    vs = [p["sev"] for p in parsed]
    ranks = sorted(order.index(v) for v in vs)
    sev = order[ranks[len(ranks) // 2]]
    # 理由取"票值等于中位数"的那一票, 保证理由与分级自洽
    note = next((p["note"] for p in parsed if p["sev"] == sev and p["note"]), "") or "VLM gave no reason"
    return qid, {"sev": sev, "factor": LEVELS[sev], "geo_pair": geo_pair,
                 "n_votes": len(parsed), "votes": vs, "note": note,
                 "clip_geo": geo.get("clip_geo")}, \
           "%s %s %.1fs" % (sev, "/".join(vs), dt), False

def run_clip_verdicts(case_dirs_map, model, workers, slug, votes=CLIP_VOTES):
    cases, fatal = {}, []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(confirm_clip_one, q, d, model, votes): q
                for q, d in case_dirs_map.items()}
        for f in as_completed(futs):
            qid, v, msg, is_fatal = f.result()
            print("  [clip %s] %s" % (qid, msg), flush=True)
            cases[qid] = v
            if is_fatal:
                fatal.append("%s: 穿模判官失败(%s)" % (qid, v.get("error", msg)))
    return {"_doc": "VLM(%s) clipping verdict: geometry pre-screen candidates -> image confirmation, temperature=0, median of %d votes; slug=%s"
                    % (model, votes, slug),
            "levels": LEVELS, "cases": cases}, fatal


# ---------------------------------------------------------------------------
# 打分 + 排名
# ---------------------------------------------------------------------------
def run_score(root, slug, iv_path, cv_path, cal_mode, rubric_path=None, qids=None):
    out_path = os.path.join(EENV, "scores_all_%s.json" % slug)
    env = dict(os.environ)
    env["SCORE_ROOT"] = root
    env["SCORE_IV"] = iv_path
    env["SCORE_CV"] = cv_path
    env["SCORE_OUT"] = out_path
    # 子集评测(--qid)时必须把范围传下去: score_engine 自己扫 root 会扫出全部题,
    # 没评的那些会触发缺 verdict 严检, 把整次打分拦掉。
    if qids:
        env["SCORE_QID"] = " ".join(qids)
    else:
        env.pop("SCORE_QID", None)
    if rubric_path:
        env["SCORE_RUBRIC"] = rubric_path   # auto-check 融合时用的增强 rubric(image_checks 含 auto_*)
    if cal_mode == "frozen":
        env["SCORE_CAL"] = CAL_SHARED
    else:
        env.pop("SCORE_CAL", None)   # within-batch: score_engine 用组内 min-max
    ok, out = run([sys.executable, os.path.join(EENV, "score_engine.py")], timeout=300, env=env)
    return ok, out, out_path

def print_ranking(out_path, slug):
    d = json.load(open(out_path))
    rk = d.get("ranking", [])
    print("\n" + "=" * 78)
    print("  排名 (slug=%s, cal=%s)" % (slug, d.get("calibration")))
    print("=" * 78)
    print("%-5s%-9s%-8s%-6s%-7s%-7s%-7s%-7s%s" %
          ("rank", "qid", "total", "gate", "L1", "L2", "L3", "L4", "label"))
    tot = 0.0
    for i, r in enumerate(rk, 1):
        ls = r.get("layer_scores") or {}
        def g(k): return "-" if ls.get(k) is None else "%.2f" % ls[k]
        tot += r.get("total", 0.0)
        print("%-5d%-9s%-8.3f%-6d%-7s%-7s%-7s%-7s%s" %
              (i, r["qid"], r.get("total", 0.0), r.get("gate", 0),
               g("L1"), g("L2"), g("L3"), g("L4"), r.get("label", "")))
    print("-" * 78)
    print("avg_total(全%d题, gate0计0) = %.4f" % (len(rk), tot / len(rk) if rk else 0.0))


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="一体化 Blender 评测编排器")
    ap.add_argument("--root", required=True, help="模型产物根目录(含 q*/ 子目录), 如 model_runs/<slug>")
    ap.add_argument("--slug", required=True, help="模型标签, 用于命名各产物 json")
    ap.add_argument("--qid", nargs="*", help="只评指定题号(默认全部 q*/)")
    ap.add_argument("--samples", type=int, default=24, help="渲染采样数(默认24)")
    ap.add_argument("--model", default=vlm_judge.DEFAULT_MODEL, help="VLM 判官模型")
    ap.add_argument("--cal", choices=["frozen", "within-batch"], default="frozen",
                    help="L2 标定: frozen=冻结 cal_shared(可比) / within-batch=组内重算")
    ap.add_argument("--workers", type=int, default=4, help="VLM 并发数")
    ap.add_argument("--phase1-workers", type=int, default=1,
                    help="阶段1(build/audit/render/clip)跨 case 并发数, 默认 1 即原串行行为")
    ap.add_argument("--stop-after", choices=["phase1", "l2", "all"], default="all",
                    help="提前收工: phase1=只做 build/audit/render/clip; l2=再做 L2+aggregate; "
                         "all=整条跑完(默认)。前两档不读 rubric, 可在 rubric 还没齐时先把"
                         "Blender 渲染这段耗时的活干掉, 之后再 --skip-build --skip-render 续跑。")
    ap.add_argument("--votes", type=int, default=vlm_judge.JUDGE_VOTES,
                    help="判官投票数(默认3: 图像端美学取中位/条目取多数, 穿模与可用性取序数中位)")

    ap.add_argument("--skip-build", action="store_true", help="跳过构建, 直接用已有 model.blend")
    ap.add_argument("--skip-render", action="store_true", help="已有 4 视角 view_*.png 时复用, 不重渲")
    ap.add_argument("--no-auto-check", dest="auto_check", action="store_false",
                    help="关闭题面自动 checkpoint(默认开启: 强文本模型拆题面→VLM看图核查→并入 L3_image)")
    ap.set_defaults(auto_check=True)
    ap.add_argument("--gen-model", default=GEN_MODEL_DEFAULT, help="checkpoint 生成用的强文本模型")
    ap.add_argument("--regen-ckpt", action="store_true", help="强制重算共享 checkpoint 缓存(默认复用 auto_checks.json, 全模型共用同一份)")
    args = ap.parse_args()

    root = os.path.abspath(args.root)
    if not os.path.isdir(root):
        sys.exit("root 不存在: %s" % root)
    for ev in ("MOMOBENCH_JUDGE_BASE_URL", "MOMOBENCH_JUDGE_API_KEY"):
        if not os.environ.get(ev):
            print("警告: 缺少 %s, VLM 步骤将失败(其余步骤仍跑)" % ev, flush=True)

    # 发现 case 目录
    dirs = {}
    for d in sorted(glob.glob(os.path.join(root, "q*/"))):
        qid = os.path.basename(d.rstrip("/")).split("__")[0]
        if args.qid and qid not in args.qid:
            continue
        dirs[qid] = d.rstrip("/")
    if not dirs:
        sys.exit("在 %s 下没找到 q*/ case 目录" % root)
    print("### 评测 slug=%s  root=%s  %d 题: %s" %
          (args.slug, root, len(dirs), ",".join(dirs)), flush=True)

    # 阶段1: 逐 case build/audit/render/clip (Blender 内嵌 python)
    # 四步都是 subprocess 且只写本 case 目录, 故可跨 case 并行; 单 case 内仍严格串行
    # (audit/render/clip 都要读 build 产出的 model.blend)。口径与串行完全一致。
    def phase1(item):
        qid, cdir = item
        t0 = time.time()
        ok, msg = step_build(cdir, args.skip_build)
        step_audit(cdir)
        nv = step_render(cdir, args.samples, args.skip_render)
        step_clip(cdir)
        step_occl(cdir, qid)
        return "[%s] build:%s render:%d views  (%.1fs)" % (qid, msg, nv, time.time() - t0)

    items = list(dirs.items())
    if args.phase1_workers > 1:
        print("### 阶段1 并行 %d 路 (%d case) ..." % (args.phase1_workers, len(items)), flush=True)
        n = 0
        with ThreadPoolExecutor(max_workers=args.phase1_workers) as ex:
            for line in ex.map(phase1, items):
                n += 1
                print("  [%d/%d] %s" % (n, len(items), line), flush=True)
    else:
        for item in items:
            print(phase1(item), flush=True)

    # 空帧门禁: 4 视角是纯底色/逐字节相同 = 取景或相机出错, 不是模型没建出东西。
    # 放过去判官会给 0 分, 且无声。发现即中止, 要求先修渲染。
    # 检查需要 numpy/PIL, 系统 python 没有 → 走 venv 子进程; 子进程失败本身也是硬失败, 不当作"无空帧"。
    _r = subprocess.run([VENV, os.path.join(EENV, "check_renders.py"), "--json", root],
                        capture_output=True, text=True)
    if _r.returncode != 0:
        print("### 空帧门禁自身执行失败(不放行): %s" % _r.stderr[-500:], flush=True)
        sys.exit(2)
    _blank = [b for b in json.loads(_r.stdout) if b[0] in dirs]
    if _blank:
        print("### 空帧门禁失败 %d 题: %s" % (len(_blank), _blank), flush=True)
        sys.exit(2)

    if args.stop_after == "phase1":
        print("### --stop-after phase1: 阶段1 完成, 收工", flush=True)
        return

    # 阶段2: L2(批量) + aggregate
    print("### L2 siglip/dino ...", flush=True)
    ok, out = step_l2(list(dirs.values()))
    if not ok:
        print("  L2 警告: %s" % out[-200:], flush=True)
    print("### aggregate -> eval_summary.json ...", flush=True)
    step_aggregate(root)

    if args.stop_after == "l2":
        print("### --stop-after l2: L2+aggregate 完成, 收工", flush=True)
        return

    # 阶段3: VLM 图像端判定 + 穿模确认
    print("### VLM 图像端判定 (model=%s, %d票) ..." % (args.model, args.votes), flush=True)
    iv, img_fatal = run_image_judge(dirs, args.model, args.workers, args.votes)
    iv_path = os.path.join(EENV, "image_verdicts_%s_vlm.json" % args.slug)
    json.dump(iv, open(iv_path, "w"), ensure_ascii=False, indent=1)
    print("### VLM 穿模确认 (仅几何候选 case) ...", flush=True)
    cv, clip_fatal = run_clip_verdicts(dirs, args.model, args.workers, args.slug, args.votes)
    cv_path = os.path.join(EENV, "clip_verdicts_%s.json" % args.slug)
    json.dump(cv, open(cv_path, "w"), ensure_ascii=False, indent=1)

    # 判官产物完整性闸门: 判官/代理失败就**不进入打分**。
    # 缺 image verdict 会让 L3_image 当 0、L2_aes 当 N/A(白扣约0.09); 穿模裁定失败以前
    # 兜底成 none(白送不扣分)。两者都是无声改分, 宁可不出榜单也不出错榜单。
    # 注意只拦 fatal(判官侧失败): 产物自身没渲染出图不算 fatal —— 那是被测产物坏了,
    # 若该题门禁仍通过, score_engine 的缺 verdict 严检会在打分阶段硬失败。
    bad = img_fatal + clip_fatal
    if bad:
        print("\n!! 判官产物不完整, 已中止(未打分):", flush=True)
        for b in bad:
            print("   " + b, flush=True)
        print("   产物已写出供排查: %s / %s" % (iv_path, cv_path), flush=True)
        sys.exit(2)

    # 阶段3.5(可选): 题面自动 checkpoint → VLM 核查 → 融入 L3_image
    aug_rubric_path = None
    if args.auto_check:
        instr_map = json.load(open(INSTR_PATH))
        print("### 题面自动 checkpoint 生成 (gen=%s) ..." % args.gen_model, flush=True)
        auto_cases = gen_checkpoints(list(dirs), instr_map, args.gen_model, AUTO_CKPT_PATH, args.regen_ckpt)
        print("### VLM 核查 auto checkpoint (model=%s) ..." % args.model, flush=True)
        av = run_auto_check(dirs, args.model, args.workers, auto_cases, instr_map)
        # 融合: 把 auto 条目并入每题 image_checks(写增强 rubric), auto verdict 并入 image_verdicts。
        # score_engine 读 SCORE_RUBRIC 的增强 rubric, L3_image 自然在"原 image_checks + auto"合集上算达成率。
        rub = json.load(open(RUBRIC_PATH))
        n_add = 0
        for qid in dirs:
            cps = auto_cases.get(qid) or []
            if not cps:
                continue
            rc = rub["cases"].setdefault(qid, {})
            ic = rc.setdefault("image_checks", [])
            exist = {c["id"] for c in ic}
            for c in cps:
                if c["id"] not in exist:
                    ic.append({"id": c["id"], "desc": c["desc"]})
                    n_add += 1
            if qid in av:
                iv.setdefault(qid, {}).setdefault("checks", {}).update(av[qid]["checks"])
                iv[qid].setdefault("check_reasons", {}).update(av[qid].get("check_reasons", {}))
        aug_rubric_path = os.path.join(EENV, "rubric_aug_%s.json" % args.slug)
        json.dump(rub, open(aug_rubric_path, "w"), ensure_ascii=False, indent=1)
        json.dump(iv, open(iv_path, "w"), ensure_ascii=False, indent=1)   # 重写含 auto 判定的 iv
        print("  融合: 并入 %d 条 auto checkpoint → %s" % (n_add, aug_rubric_path), flush=True)

    # 阶段4: 打分 + 排名
    print("### score_engine (cal=%s%s) ..." % (args.cal, ", +auto-check" if args.auto_check else ""), flush=True)
    ok, out, out_path = run_score(root, args.slug, iv_path, cv_path, args.cal, aug_rubric_path,
                                  qids=list(dirs) if args.qid else None)
    if not ok:
        print("score_engine 失败:\n%s" % out[-800:], flush=True)
        sys.exit(1)
    print_ranking(out_path, args.slug)
    print("\n产物:\n  图像判定  %s\n  穿模裁定  %s\n  打分结果  %s" % (iv_path, cv_path, out_path), flush=True)
    if args.auto_check:
        print("  自动检查点  %s\n  增强rubric  %s" % (AUTO_CKPT_PATH, aug_rubric_path), flush=True)


if __name__ == "__main__":
    main()



