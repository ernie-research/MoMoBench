#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""动画采样判官: 只对"题面要求了时间内容"的 case 打分, 其余 case 不参与该层 (不是满分, 也不是零分)。

输入: render_anim_frames.py 产出的 <case>/anim.json 与 anim/sheet_*.png (默认 24 帧均匀采样, 12 格一张);
      另附 facts.json 里的动作/物理事实。仅用标准库, 不依赖 numpy/PIL。
四个维度, 档位 0-4, 缺陷来自封闭清单, 与 dim_judge 同一套"锚定档位 + 缺陷码 + 逐维 N/A + 3 票(文件存 votes 与中位 level, 计分取均值)":
  motion   运动存在与幅度   smooth   连贯与节奏
  physical 物理与因果 (无接触/重力内容时 N/A)   follow  贴合题面
确定性短路: 题面要求动画, 但场景是单帧 / 没有渲染出任何帧 / 没有几何 -> 全维 0 档, 不调用 VLM。
是否"要求动画": rubric 的 dynamic 条目含 ANIM/PHYSICS, 或题面命中动画关键词。

用法: python3 anim_judge.py --slug gpt56sol --root <root> [--qid q04009] [--votes 3] [--workers 4]
产物: anim_verdicts_<slug>.json  {"cases": {qid: {"required": bool, ...}}}
"""
import os, sys, json, re, time, glob, base64, argparse
from concurrent.futures import ThreadPoolExecutor, as_completed

from vlm_judge import EENV, RUBRIC_PATH, INSTR_PATH, DEFAULT_MODEL, vote_call, JUDGE_VOTES

ADIMS = ["motion", "smooth", "physical", "follow"]
ADIM_ZH = {"motion": "existence & amplitude of motion", "smooth": "continuity & rhythm", "physical": "physics & causality", "follow": "faithful to the instruction"}
MAX_LEVEL = 4
ADEFECTS = {
    "motion": ["AM_STATIC", "AM_TINY", "AM_WRONG_PART", "AM_LOST_SUBJECT"],
    "smooth": ["AS_JUMP", "AS_STUTTER", "AS_LOOP_BREAK", "AS_UNEVEN", "AS_FLICKER"],
    "physical": ["AP_PENETRATE", "AP_FLOAT", "AP_EXPLODE", "AP_NO_SETTLE", "AP_NO_CONTACT",
                 "AP_GAIT", "AP_LIMB_BREAK", "AP_FOOT_SLIDE"],
    "follow": ["AF_MISSING", "AF_DIRECTION", "AF_SPEED", "AF_SCOPE", "AF_FACING"],
}
# V3.1.7 缺陷码封顶(每票解析时执行): 码 -> 该维 level 上限
CAPS = {"AP_LIMB_BREAK": 1, "AP_GAIT": 2, "AF_FACING": 1}
ANIM_WORDS = re.compile(r"animat|turntable|rotat(e|ing) (slowly|around|continuously)|simulat|keyframe|walk cycle|"
                        r"falling|bounce|drop(s|ped)? |wind|breeze|spin|orbit|"
                        r"动画|转台|旋转|模拟|关键帧|掉落|下落|飘动|摆动", re.I)
REQUIRE_IDS = {"ANIM", "PHYSICS"}

SYSTEM = """You are a 3D animation reviewer. Someone used a text instruction to have a generative model produce a Blender scene, and the instruction requires motion in it.
You receive: the instruction, frame contact sheets uniformly sampled over the scene's frame range (each sheet is 4 columns × 3 rows, row-major, increasing in time from top-left to bottom-right, with the frame number for each cell listed),
a set of deterministic time-domain metrics, and the scene's structural facts about actions/physics. You cannot see which model produced it, do not guess.
The evaluator re-lights every deliverable uniformly with neutral three-point lighting, so light-dark changes in the image do not represent the model's own lighting animation; the camera prefers the model's own camera (including turntables).
When the scene has an obvious moving subject, a **subject-tracking contact sheet** is also attached (labeled "subject tracking", likewise 4×3 with the same frame numbers): the evaluator's camera only translates to follow the subject, facing fixed,
and the subject fills the frame; the **yellow arrow in the dark box at the top-left of each cell = the subject's world-space movement direction projected onto this image** (up = top of image), a cyan dot = coming toward the camera,
a magenta dot = moving away from the camera, only a yellow dot = essentially not moving at that moment. The tracking sheet is specifically for looking at gait, head-body orientation, limb joints, and foot-ground contact;
because the camera follows, it is normal in the tracking sheet for the background to move while the subject stays put — to judge whether motion exists, look at the ordinary contact sheet.

1. Four dimensions, each 0-4 (integer)
1. motion — existence and amplitude of motion
   4 = motion clear, amplitude commensurate with the instruction, subject always in frame
   3 = motion clear but rather small/brief, or for a short stretch the subject is half out of frame
   2 = there is motion but only in a small part of the object/time, or it is mainly the camera moving while the instruction wants object motion
   1 = almost no visible change (need to look closely to tell adjacent cells apart)
   0 = static throughout, or the required moving object does not move at all
   Defect codes: AM_STATIC overall static | AM_TINY amplitude too small | AM_WRONG_PART the moving thing is not the object/part the instruction requires | AM_LOST_SUBJECT subject out of frame/occluded/whole cell blank
   "Blank cell" evidence: when blank_frames in the metrics is non-empty, check the contact sheet to confirm whether the subject really disappeared; that is AM_LOST_SUBJECT.
2. smooth — continuity and rhythm
   4 = changes between adjacent sampled cells are even and smooth, no sudden jumps; a loop's first and last frames connect
   3 = overall smooth, individual intervals slightly uneven
   2 = obvious speed-up/slow-down or one sudden change
   1 = multiple teleports/flicker/pose flips
   0 = almost no temporal continuity between frames (each cell looks like an independent image)
   Defect codes: AS_JUMP teleport/sudden change | AS_STUTTER pause then jump | AS_LOOP_BREAK instruction wants a loop but first/last don't connect | AS_UNEVEN uneven rhythm | AS_FLICKER image flicker
   Flicker evidence (V3.1.4): "continuous-frame flicker" in the metrics is computed by rendering 6 consecutive frames in the middle of the animation and measuring the pixel fraction whose brightness toggles back and forth (level=none/mild/strong),
   "geometry coplanar duplicate faces" is the area share of same-facing coincident faces in the mesh (typical causes: duplicated un-merged meshes, flush stacked face cards). Both are deterministic measurements, not your subjective impression.
   level=strong AND geometry also detects coincident faces -> the image really has z-fighting-style flicker, smooth gets at most level 2 with AS_FLICKER listed;
   if only one of the two holds, judge with the contact sheet, and an isolated mild does not lower the level.
   Note: the sampling interval is about total_frames/23, so a large displacement between adjacent cells is normal; only "a sudden change inconsistent with the overall rhythm" counts as a defect.
   A large jump_ratio and isolated spikes in step_series are sudden-change clues, but confirm on the image; a spike at a rigid-body collision instant is reasonable.
   Per-frame geometry scan (V3.1.7, measured every frame, unaffected by the 24-frame sampling interval): "teleport" = an actor/bone's single-frame displacement far exceeds its median step,
   "twitch" = the velocity direction flips back and forth every frame. When the listed frame numbers line up with pose jumps/jitter in the contact sheet, mark AS_JUMP / AS_STUTTER;
   if the first/last loop jump-back matters because the instruction wants a loop, it counts as AS_LOOP_BREAK. "Continuous-frame brightness scan" renders up to 96 consecutive frames under the model's camera;
   level=strong brightness toggling is direct evidence of AS_FLICKER; pops (abrupt overall brightness change) may be shot cuts — check against the contact sheet.
3. physical — physics and causality
   Applicability: gravity/collision/cloth/wind and other simulations, AND **any character, animal, or limb-bearing machine's body motion** (walking, running, jumping, waving, riding...):
   for such motion, judge body-ground/object contact, center of mass and support, whether joints hold, and whether the body interpenetrates other objects.
   When the evidence pack says "the subject is a character bound to an armature", physical MUST apply. Only pure turntables, pure camera motion, and abstract/non-contact motion are applicable=false.
   4 = post-force behavior credible: falling accelerates, stops or bounces on contact, doesn't penetrate, finally settles; character gait natural, feet planted on the ground, joints oriented correctly
   3 = basically credible, minor flaws (slight interpenetration, slightly stiff stop, slight foot slide)
   2 = visibly simulating but with obvious implausibility (object sunk into the ground, hovering, wrong direction); character gait awkward but still visibly walking/running
   1 = simulation present but the result is chaotic (flying apart, jitter, large-area penetration); character joints bend backward/head-body twisted/limbs pass through the body or ground
   0 = simulation produced no visible effect, or the result is completely implausible
   Defect codes: AP_PENETRATE penetration | AP_FLOAT should-have-landed didn't | AP_EXPLODE flying apart/exploding | AP_NO_SETTLE still not settled at the end | AP_NO_CONTACT objects that should collide didn't
          AP_GAIT unnatural gait (legs don't alternate/same-hand-same-foot/dragging/legs don't bend/stiff upper body translating) | AP_LIMB_BREAK joints bend backward, head or torso twisted 180°, limbs disconnected
          AP_FOOT_SLIDE foot sliding (foot slides along the ground during the support phase)
   Caps: AP_GAIT -> physical no higher than 2; AP_LIMB_BREAK -> no higher than 1.
   Per-frame clipping (V3.1.7): the evidence pack's "motion clipping" is mesh-intersection and inside/outside testing between **different actors** (the same character's body/clothes/eyes are not cross-checked) over the 24 sampled frames,
   listing depth (as a fraction of the smaller party's size) and frame number. level=strong AND the contact/tracking sheet shows interpenetration in the corresponding frame -> mark AP_PENETRATE, physical no higher than 2;
   a foot sunk into the ground by a few centimetres (depth <4%) is not listed and need not be deducted.
   Self-clipping (2026-11-23): the same character/robot's hand, fingers, forearm passing into its own other arm, torso, leg or head is not caught by the geometry scan and must be judged on the image:
   the "local close-up" images translate with the torso and show only parts moving relative to the torso, so an enlarged arm is easiest to read. If in the close-up or contact sheet, for >=2 consecutive cells,
   part of the hand/forearm is inside another part of the same body (not the part a joint ring already encloses) -> mark AP_PENETRATE, physical no higher than 2; only 1 cell and very shallow -> a level-3 minor flaw.
4. follow — faithful to the instruction
   4 = every motion named in the instruction (object, direction, speed, scope) is achieved
   3 = main motion achieved, one minor requirement missing or off
   2 = only half of the motion requirements achieved
   1 = there is motion but it is almost unrelated to the instruction
   0 = none of the motions the instruction requires
   Defect codes: AF_MISSING a motion the instruction requires is missing | AF_DIRECTION wrong direction/axis | AF_SPEED speed inconsistent with the instruction | AF_SCOPE wrong scope (e.g. asked to go full circle but only turned a few dozen degrees)
          AF_FACING subject facing inconsistent with travel direction: walking/running backward, sliding sideways, head or face facing opposite to the body (except when the instruction explicitly requires backward/sideways motion)
   Caps: AF_FACING -> follow no higher than 1. To judge AF_FACING use the subject-tracking sheet: see where the face/chest/toes point, then where the yellow arrow points; if they are opposite, it is walking backward.

2. Judging principles
- First mentally decompose the instruction's "motion requirements" into items (who, how, how fast, how long), then check each against the contact sheet, and finally give the follow level.
- Rely only on the contact sheets, tracking sheet and metrics; do not fill in from "the model probably did it"; if you can't see it, treat it as absent.
- Character/animal motion: the subject is usually small in the ordinary contact sheet — go by the subject-tracking sheet for gait, facing, joints, and foot-ground contact; when there is no tracking sheet, judge conservatively from the ordinary contact sheet.
- Give a reason for each applicable dimension (one sentence, citing specific cell/frame numbers); level 4 lists no defects, other levels list at least one defect code.

3. Output
Output only one JSON, no other text:
{"subject": "<the moving object in one sentence>",
 "motion": {"applicable": true, "level": 0-4, "defects": [..], "reason": "..."},
 "smooth": {...}, "physical": {"applicable": true/false, ...}, "follow": {...}}
motion / smooth / follow must apply; N/A is not allowed for them."""
ALWAYS_ON = {"motion", "smooth", "follow"}


def case_dir(slug, qid):
    base = os.path.join("/opt/b3bench", "sampled_cases" if slug == "deepseek" else "model_runs/" + slug)
    hits = glob.glob(os.path.join(base, qid + "__*")) if slug == "deepseek" else [os.path.join(base, qid)]
    return hits[0] if hits and os.path.isdir(hits[0]) else None


def requires_motion(rub_case, instruction):
    # ANIM_ALL=1: 303 题库每题题面都带动画要求, 不再靠 rubric/关键词猜 (默认关, 旧题库口径不变)。
    if os.environ.get("ANIM_ALL") == "1":
        return True
    ids ={d.get("id") for d in rub_case.get("dynamic", [])}
    return bool(ids & REQUIRE_IDS) or bool(ANIM_WORDS.search(instruction or ""))


def format_anim(meta, facts):
    m = meta.get("metrics", {})
    L = ["# sampling & metrics (deterministic, measured by the render script)",
         "frame range %s-%s, %s fps, %d frames sampled; physics needs sequential simulation: %s; camera: %s"
         % (meta.get("frame_start"), meta.get("frame_end"), meta.get("fps"), len(meta.get("frames", [])),
            meta.get("sequential_sim"), "evaluator-added default camera" if meta.get("camera_fallback") else "model's own camera"),
         "geometry objects whose displacement exceeds 1%% of the bbox diagonal: %s; largest single-object displacement as a fraction of the diagonal %s"
         % (meta.get("objects_moving"), meta.get("max_object_disp_frac"))]
    if meta.get("shot_cuts"):
        L.append("the model set up its own shot cuts (timeline camera markers); the contact sheets are rendered following the model's cuts: main camera %s; camera switches starting at these cells %s. "
                 "The overall image change at a cut is a shot edit, not a teleport/sudden change/subject loss — do not deduct for it; judge camera-type checks by the model's whole camera set."
                 % (meta["frames"][0].get("camera"),
                    ", ".join("cell%d(frame%d)->%s" % (c["idx"], c["frame"], c["camera"]) for c in meta["shot_cuts"])))
    if m:
        L.append("motion_energy=%s static_pair_ratio=%s jump_ratio=%s loop_gap_ratio=%s first_last_diff=%s"
                 % (m.get("motion_energy"), m.get("static_pair_ratio"), m.get("jump_ratio"),
                    m.get("loop_gap_ratio"), m.get("first_last_diff")))
        L.append("blank_frames (cell index, 0-based): %s" % m.get("blank_frames"))
        L.append("adjacent-cell change series: %s" % m.get("step_series"))
    fl = meta.get("flicker") or {}
    if fl.get("level"):
        L.append("continuous-frame flicker (frames %s, pixel fraction with toggling brightness): flip_ratio=%s level=%s"
                 % (fl.get("frames"), fl.get("flip_ratio"), fl.get("level")))
    zf = meta.get("_zfight") or {}
    if zf.get("sev") and zf.get("sev") != "none":
        L.append("geometry coplanar duplicate faces: same-facing coincident area share cov=%s level=%s worst pair=%s intra-object duplicate=%s"
                 % (zf.get("cov"), zf.get("sev"), zf.get("worst_pairs", [])[:2], zf.get("dup_objs", [])[:2]))
    L += format_v317(meta)
    if facts:
        ac = facts.get("actions") or {}
        L.append("\n# structural facts: actions")
        for a in (ac.get("actions") or [])[:8]:
            L.append("- %s: %s curves, frames %s, channels %s, cyclic=%s"
                     % (a.get("name"), a.get("n_fcurves"), a.get("frame_range"), a.get("channel_kinds"), a.get("cyclic")))
        ph = facts.get("physics") or {}
        rw = ph.get("rigid_world") or {}
        L.append("rigid world: %s; other simulation systems: %s" % (rw if rw.get("present") else "none",
                                                [s.get("type", s) if isinstance(s, dict) else s for s in ph.get("systems", [])][:6]))
    return "\n".join(L)


def subject_info(meta):
    s = meta.get("subject")
    return s if isinstance(s, dict) and s.get("sheets") else None


def detail_info(meta):
    d = meta.get("detail")
    return [x for x in (d.get("sheets") or []) if x.get("file")] if isinstance(d, dict) else []


def format_v317(meta):
    """V3.1.7 证据: 运动演员、逐帧几何扫描、运动中穿模、连续帧亮度扫描、主体跟拍。"""
    L = []
    if meta.get("moving_actors") is not None:
        L.append("moving actors (merged by parent/armature binding, displacement or deformation >= 2%% of own size): %s" % (meta.get("moving_actors") or "none"))
    dn = meta.get("dense") or {}
    if dn.get("level"):
        L.append("per-frame geometry scan (%s frames): level=%s" % (dn.get("n_frames"), dn["level"]))
        for j in dn.get("jumps", [])[:4]:
            L.append("  teleport %s frame %s: single-step displacement = own size x %s, median step x %s"
                     % (j["key"], j["frame"], j["step_frac"], j["x_median"]))
        for j in dn.get("jitters", [])[:4]:
            L.append("  twitch %s: direction-reversal ratio %s (%s steps), frames %s" % (j["key"], j["reversal_ratio"], j["n_steps"], j["frames"]))
    mc = meta.get("motion_clip") or {}
    if mc.get("frames_checked"):
        L.append("motion clipping (%s sampled frames, only between different actors): level=%s" % (mc["frames_checked"], mc.get("level")))
        for r in mc.get("pairs", [])[:4]:
            L.append("  %s: max depth = smaller party size x %s (%s m), frames %s, objects %s"
                     % (" <-> ".join(r["actors"]), r["max_depth_frac"], r["max_depth_m"], r["frames"][:8], r["objects"][:2]))
    dl = meta.get("dense_luma") or {}
    if dl.get("level") and not dl.get("skipped"):
        L.append("continuous-frame brightness scan (model camera, frames %s, %s frames): level=%s flicker_ratio=%s flicker frames=%s pops=%s"
                 % (dl.get("window"), dl.get("n_frames"), dl["level"], dl.get("flicker_ratio"),
                    dl.get("flicker_frames"), dl.get("pops")))
    si = subject_info(meta)
    if si:
        L.append("subject tracking: actor %s, %s, size %s m, net first-to-last displacement %s m, cumulative path %s m, %s"
                 % (si["actor"], "the subject is a character bound to an armature (physical must apply)" if si.get("is_character") else "non-armature object",
                    si.get("size"), si.get("travel"), si.get("path", "?"), si.get("camera")))
        L.append("  per-cell movement direction (in-image)/subject-center speed (m/frame): " + ", ".join(
            "%s:%s" % (r["frame"], r["dir"]) + ("/%.3g" % r["speed"] if r.get("speed") is not None else "")
            for r in si.get("frames", [])))
    for i, x in enumerate(detail_info(meta)):
        if x.get("track"):
            L.append("local close-up %d: within actor %s the part group with the largest motion relative to the body %s (relative displacement %s m); the camera zooms in following this part group frame by frame (fixed direction), "
                     "the frame includes the adjacent torso/other arm, used to see whether the hand/forearm passes into the body; frames %s"
                     % (i + 1, x["actor"], x["parts"][:8], x["rel"], x["frames"]))
        elif x.get("host"):
            L.append("local close-up %d: within actor %s the part group with the largest motion relative to the body %s (relative displacement %s m); the camera translates with the body %s, canceling the overall motion, "
                     "so the changes in the image are these parts' motion relative to the body; the near-clip plane is pushed in front of the target, foreground occlusion removed, a light added at the camera; frames %s"
                     % (i + 1, x["actor"], x["parts"][:8], x["rel"], x["host"], x["frames"]))
        else:
            L.append("local close-up %d: independent moving object %s (displacement/deformation %s m); the camera is fixed on the range it sweeps; the near-clip plane is pushed in front of the target, "
                     "foreground occlusion removed, a light added at the camera; frames %s" % (i + 1, x["parts"][:8], x["rel"], x["frames"]))
    L += format_gait(meta.get("gait"))
    return L


def format_gait(g):
    """骨骼几何的朝向/步态检查(gait.py)。strong 级别在聚合后确定性封顶, 这里只给判官看证据。"""
    if not isinstance(g, dict) or g.get("skipped") or g.get("error"):
        return []
    L = ["facing/gait check from bone geometry (toe/pelvis geometry, every one of %s frames, armature %s): facing=%s head=%s gait=%s"
         % (g.get("n_frames"), g.get("armature"), g.get("facing"), g.get("head"), g.get("gait"))]
    L.append("  over %s s of movement: body facing opposite to movement direction (>120°) %s, moving sideways (60~120°) %s; opposite frame ranges %s"
             % (g.get("moving_seconds"), g.get("backward_frac"), g.get("sideways_frac"), g.get("backward_frames")))
    L.append("  head/face facing opposite to body (>100°) %s, frame ranges %s" % (g.get("head_rev_frac"), g.get("head_rev_frames")))
    if g.get("knee_face_samples"):
        L.append("  knees facing the back of the face (>100°, legs look like they grew backward: the read is body facing back, head twisted 180°, face and back same direction) %s of bent-knee samples "
                 "(%s samples), frame ranges %s; bent-knee samples while moving %s"
                 % (g.get("knee_face_rev_frac"), g.get("knee_face_samples"), g.get("knee_face_rev_frames"),
                    g.get("knee_moving_samples")))
    L.append("  knees bending sideways/backward (deviating from body front >60°) %s of bent-knee frames (%s samples), frame ranges %s"
             % (g.get("knee_bad_frac"), g.get("knee_bent_samples"), g.get("knee_bad_frames")))
    L.append("  toes flipping behind the body (>100°) %s of upright frames, frame ranges %s" % (g.get("foot_flip_frac"), g.get("foot_flip_frames")))
    L.append("  travel %s m, steps %s, glide=%s, slide ratio of planted foot=%s"
             % (g.get("travel"), g.get("steps"), g.get("glide"), g.get("slide_ratio")))
    return L


# gait.py strong 结论 -> (维度, 缺陷码, 上限)
GAIT_CAPS = (("facing", "follow", "AF_FACING", 1), ("head", "physical", "AP_LIMB_BREAK", 1),
             ("gait", "physical", "AP_GAIT", 2))


def apply_gait(res, g):
    """聚合后按骨骼几何确定性封顶; 返回触发的规则。"""
    hit = []
    if not isinstance(g, dict):
        return hit
    for key, dim, code, cap in GAIT_CAPS:
        v = res.get(dim)
        if g.get(key) != "strong" or not v or not v.get("applicable"):
            continue
        if v["level"] > cap:
            v["level"], v["score"] = cap, round(cap / MAX_LEVEL, 4)
            v["reason"] = ("[bone-geometry %s=strong cap %d] " % (key, cap)) + v["reason"]
        if code not in v["defects"]:
            v["defects"] = sorted(v["defects"] + [code])
        hit.append("%s:%s<=%d" % (key, dim, cap))
    return hit


def build_prompt(qid, rub_case, instruction, meta, facts):
    dyn = [d for d in rub_case.get("dynamic", []) if d.get("id") in REQUIRE_IDS]
    lines = ["# instruction (%s)" % qid, instruction.strip(), ""]
    if dyn:
        lines.append("# dynamic requirements annotated by the task author")
        lines += ["- %s: %s" % (d["id"], d.get("desc", "")) for d in dyn]
        lines.append("")
    lines.append(format_anim(meta, facts))
    lines.append("\n# contact sheets (attached in the following order, each 4 columns × 3 rows, row-major)")
    for s in meta.get("sheets", []):
        lines.append("- %s: frame numbers in order %s" % (s["file"], s["frames"]))
    si = subject_info(meta)
    if si:
        for s in si["sheets"]:
            lines.append("- subject tracking %s: frame numbers in order %s" % (s["file"], s["frames"]))
    for s in meta.get("densified") or []:
        lines.append("- densified sheet %s (window %s..%s, %d frames, resampled denser than the sheets above): "
                     "frame numbers in order %s" % (s["file"], s["window"][0], s["window"][1],
                                                    len(s.get("frames") or []), s.get("frames")))
    lines.append("\nOutput the JSON according to the system instructions.")
    return "\n".join(lines)


def parse_anim(text, clip_strong=False, need_phys=False):
    if not text:
        return None
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None
    try:
        d = json.loads(m.group(0))
    except Exception:
        return None
    out = {"subject": str(d.get("subject", ""))[:200]}
    for k in ADIMS:
        x = d.get(k)
        if not isinstance(x, dict) or not isinstance(x.get("applicable"), bool):
            return None
        if (k in ALWAYS_ON or (need_phys and k == "physical")) and not x["applicable"]:
            return None
        lv = None
        if x["applicable"]:
            lv = x.get("level")
            if isinstance(lv, bool) or not isinstance(lv, int) or not 0 <= lv <= MAX_LEVEL:
                return None
        df = x.get("defects", [])
        if not isinstance(df, list):
            return None
        df = [c for c in df if c in ADEFECTS[k]]
        if lv is not None:
            for c, cap in CAPS.items():
                if c in df:
                    lv = min(lv, cap)
            if clip_strong and "AP_PENETRATE" in df:
                lv = min(lv, 2)
        if lv == MAX_LEVEL:
            df = []
        out[k] = {"applicable": x["applicable"], "level": lv, "defects": df, "reason": str(x.get("reason", ""))[:300]}
    return out


def aggregate(parsed):
    out = {"subject": parsed[0]["subject"], "n_votes": len(parsed)}
    for k in ADIMS:
        vs = [p[k] for p in parsed]
        app = [v for v in vs if v["applicable"]]
        if len(app) * 2 < len(vs):
            out[k] = {"applicable": False, "level": None, "score": None, "defects": [],
                      "votes": [v["level"] for v in vs], "reason": vs[0]["reason"]}
            continue
        lvls = sorted(v["level"] for v in app)
        lv = lvls[(len(lvls) - 1) // 2]
        cnt = {}
        for v in app:
            for c in set(v["defects"]):
                cnt[c] = cnt.get(c, 0) + 1
        rep = next(v for v in app if v["level"] == lv)
        out[k] = {"applicable": True, "level": lv, "score": round(lv / MAX_LEVEL, 4),
                  "defects": sorted(c for c, n in cnt.items() if n * 2 > len(app)) if lv < MAX_LEVEL else [],
                  "votes": [v["level"] for v in vs], "reason": rep["reason"]}
    return out


def load_sheets(cdir, meta):
    out = []
    for i, s in enumerate(meta.get("sheets", [])):
        p = os.path.join(cdir, "anim", s["file"])
        if os.path.exists(p):
            tag = "frame contact sheet %d/%d (frames %s..%s)" % (i + 1, len(meta["sheets"]), s["frames"][0], s["frames"][-1])
            out.append((tag, base64.b64encode(open(p, "rb").read()).decode()))
    si = subject_info(meta)
    for i, s in enumerate(si["sheets"] if si else []):
        p = os.path.join(cdir, "anim", s["file"])
        if os.path.exists(p):
            tag = "subject tracking %d/%d (frames %s..%s)" % (i + 1, len(si["sheets"]), s["frames"][0], s["frames"][-1])
            out.append((tag, base64.b64encode(open(p, "rb").read()).decode()))
    for i, s in enumerate(detail_info(meta)):
        p = os.path.join(cdir, "anim", s["file"])
        if os.path.exists(p):
            tag = "local close-up %d (frames %s)" % (i + 1, ",".join(str(f) for f in s["frames"]))
            out.append((tag, base64.b64encode(open(p, "rb").read()).decode()))
    for i, s in enumerate(meta.get("densified") or []):
        p = os.path.join(cdir, "anim", s["file"])
        if os.path.exists(p):
            fr = s.get("frames") or []
            tag = "densified sheet %d (window %s..%s, %d frames, denser sampling of the flagged interval)" % (
                i + 1, s["window"][0], s["window"][1], len(fr))
            out.append((tag, base64.b64encode(open(p, "rb").read()).decode()))
    return out


def zero_verdict(why):
    d = {k: {"applicable": True, "level": 0, "score": 0.0, "defects": [], "votes": [], "reason": why}
         for k in ADIMS if k != "physical"}
    d["physical"] = {"applicable": False, "level": None, "score": None, "defects": [], "votes": [], "reason": why}
    d["subject"] = ""
    d["n_votes"] = 0
    return d


def judge_one(slug, qid, model, rub, instr, votes):
    rc = rub["cases"].get(qid)
    if not rc:
        return qid, None, "no_rubric"
    cdir = case_dir(slug, qid)
    if not cdir:
        return qid, None, "no_case_dir"
    if not requires_motion(rc, instr.get(qid, "")):
        return qid, {"required": False}, "not_required"
    mp = os.path.join(cdir, "anim.json")
    if not os.path.exists(mp):
        return qid, None, "no_anim.json(先跑 render_anim_frames.py)"
    meta = json.load(open(mp, encoding="utf-8"))
    for why in ("static_scene", "error"):
        if meta.get(why):
            v = zero_verdict("the instruction requires motion, but the deliverable is %s" % (meta.get("error") or "a single-frame scene"))
            v["required"], v["deterministic"] = True, why
            return qid, v, "deterministic %s -> 0" % why
    if not meta.get("frames"):
        return qid, None, "no_frames_rendered"
    mt = meta.get("metrics", {})
    if mt.get("motion_energy", 1) < 1e-4 and meta.get("objects_moving", 1) == 0:
        # 所有采样帧像素几乎逐位相同, 且没有任何几何物体发生位移: 不需要 VLM 来确认"没动"
        v = zero_verdict("sampled frames show no pixel change and no object displacement (motion_energy=%s, frame range %s-%s)"
                         % (mt.get("motion_energy"), meta.get("frame_start"), meta.get("frame_end")))
        v["required"], v["deterministic"] = True, "frozen"
        return qid, v, "deterministic frozen -> 0"
    fp = os.path.join(cdir, "facts.json")
    facts = json.load(open(fp, encoding="utf-8")) if os.path.exists(fp) else None
    imgs = load_sheets(cdir, meta)
    try:
        meta["_zfight"] = (json.load(open(os.path.join(cdir, "clip.json"), encoding="utf-8")) or {}).get("zfight") or {}
    except Exception:
        meta["_zfight"] = {}
    if not imgs:
        return qid, None, "no_sheets"
    t0 = time.time()
    si = subject_info(meta)
    flags = {"clip_strong": (meta.get("motion_clip") or {}).get("level") == "strong",
             "need_phys": bool(si and si.get("is_character"))}
    parsed, errs = vote_call(model, qid, imgs, build_prompt(qid, rc, instr.get(qid, ""), meta, facts),
                             lambda t: parse_anim(t, **flags), system=SYSTEM, votes=votes)
    dt = round(time.time() - t0, 1)
    if not parsed:
        return qid, None, "all_votes_failed(%.1fs) %s" % (dt, " | ".join(errs)[:400])
    res = aggregate(parsed)
    gait_hit = apply_gait(res, meta.get("gait"))
    res["required"] = True
    res["n_sampled"] = len(meta["frames"])
    res["metrics"] = {k: v for k, v in meta.get("metrics", {}).items() if k not in ("step_series", "cover_series")}
    res["v317"] = dict(flags, dense=(meta.get("dense") or {}).get("level"),
                       motion_clip=(meta.get("motion_clip") or {}).get("level"),
                       dense_luma=(meta.get("dense_luma") or {}).get("level"),
                       subject=si["actor"] if si else None, n_images=len(imgs), vote_errors=errs,
                       gait={k: (meta.get("gait") or {}).get(k) for k in ("facing", "head", "gait", "error", "skipped")},
                       gait_caps=gait_hit)
    brief = " ".join("%s=%s" % (k[:3], res[k]["level"] if res[k]["applicable"] else "NA") for k in ADIMS)
    return qid, res, "ok %.1fs %s | %s" % (dt, brief, res["subject"][:30])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--slug", required=True)
    ap.add_argument("--qid", nargs="*")
    ap.add_argument("--root", default=None)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--out", default=None)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--votes", type=int, default=JUDGE_VOTES)
    ap.add_argument("--resume", action="store_true", help="复用已有 verdict 中 prompt_sha 与当前提示一致的 case, 只补缺的")
    a = ap.parse_args()
    for ev in ("MOMOBENCH_JUDGE_BASE_URL", "MOMOBENCH_JUDGE_API_KEY"):
        if not os.environ.get(ev):
            sys.exit("缺少环境变量 %s" % ev)
    rub = json.load(open(RUBRIC_PATH))
    instr = json.load(open(INSTR_PATH))
    qids = a.qid or list(rub["cases"])
    if a.root:
        have = {os.path.basename(d.rstrip("/")).split("__")[0] for d in glob.glob(os.path.join(a.root, "q*/"))}
        qids = [q for q in qids if q in have]
    out_path = a.out or os.path.join(EENV, "anim_verdicts_%s.json" % a.slug)
    print("anim judge = %s slug=%s %d cases x %d 票 -> %s" % (a.model, a.slug, len(qids), a.votes, out_path), flush=True)
    ver = {"_doc": "VLM(%s) animation judge motion/smooth/physical/follow, levels 0-4; 24-frame uniformly sampled contact sheets; rubric in anim_judge.py; "
                   "temperature=0, ordinal median of %d votes; tasks that don't require motion are required=false and do not participate in this layer" % (a.model, a.votes),
           "dims": ADIMS, "max_level": MAX_LEVEL, "cases": {}, "prompt_sha": PSHA}
    todo = list(qids)
    if a.resume and os.path.exists(out_path):
        old = json.load(open(out_path, encoding="utf-8"))
        if old.get("prompt_sha") == PSHA:
            ver["cases"].update({q: v for q, v in old.get("cases", {}).items() if q in qids})
            todo = [q for q in qids if q not in ver["cases"]]
            print("resume: 复用 %d 题, 重判 %d 题" % (len(qids) - len(todo), len(todo)), flush=True)
        else:
            print("resume: 已有 verdict 的提示哈希与当前不一致, 全部重判", flush=True)
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        futs = {ex.submit(judge_one, a.slug, q, a.model, rub, instr, a.votes): q for q in todo}
        for f in as_completed(futs):
            q, v, msg = f.result()
            print("[%s] %s" % (q, msg), flush=True)
            if v is not None:
                ver["cases"][q] = v
    miss = [q for q in qids if q not in ver["cases"]]
    json.dump(ver, open(out_path, "w"), ensure_ascii=False, indent=1)
    print("\nwrote %s (%d/%d judged, %d required motion)" % (out_path, len(ver["cases"]), len(qids),
          sum(1 for v in ver["cases"].values() if v.get("required"))), flush=True)
    if miss:
        sys.exit("缺判 %d/%d 题: %s\n该产物不可用于打分。" % (len(miss), len(qids), miss))


PSHA = __import__("hashlib").sha256(SYSTEM.encode("utf-8")).hexdigest()[:16]


if __name__ == "__main__":
    main()
