#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""四维度判官: 支撑与物理合理 / 布局与空间关系 / 比例与尺度 / 光照与材质质感。

设计要点:
  1. **证据包**: 把 spatial_audit.py 测得的客观事实(米制尺寸、悬空候选、物件关系、灯光/世界、
     材质占位比、原生渲染曝光统计)和图一起给裁判 —— 让裁判做"度量感知"的判断, 而不是凭一眼印象。
  2. **锚定 5 档(0-4) + 固定缺陷清单**: 每档给出可核对的定义, 缺陷必须从封闭清单里选,
     不是自由 1-10 分; 可复核、可统计"哪类缺陷最常见"。
  3. **逐维 N/A**: 单体题没有"布局", 抽象题没有"重力", 不适用的维度不参与计分 (score_engine 归一)。
  4. **悬空只是候选**: 飞行器/悬挂物是合理的, 是否算错由裁判结合题面判定 (与穿模判官同机制)。
  5. 光照/材质维度额外看**模型自带灯光**的原生渲染 (评测固定灯会盖住模型的布光)。
  6. 3 票, 逐维记录每票档位(votes)与中位档(level); 计分时 score_engine 在 SCORE_VOTEMEAN=1 下取 votes 均值/4; 缺陷取多数票; 适用性取多数票。

用法 (先跑 spatial_audit.py 产出 <case>/spatial.json 与 native_render/):
  python3 dim_judge.py --slug gemini38 --qid q00349
  python3 dim_judge.py --slug deepseek --out /tmp/dv.json
"""
import os, sys, json, re, time, glob, base64, argparse
from concurrent.futures import ThreadPoolExecutor, as_completed

from vlm_judge import (EENV, RUBRIC_PATH, INSTR_PATH, DEFAULT_MODEL,
                       render_dir, load_images, vote_call, JUDGE_VOTES)

DIMS_V2 = ["support", "layout", "scale", "lightmat"]          # 旧四维(dim_verdicts 旧文件的口径)
DIMS = DIMS_V2 + ["intent", "style", "craft", "complete"]     # 2026-10-20 扩为八维
DIM_ZH = {"support": "support & physical plausibility", "layout": "layout & spatial relations",
          "scale": "proportion & scale", "lightmat": "lighting & material feel",
          "intent": "faithful to the task", "style": "style & palette", "craft": "modeling quality", "complete": "delivery completeness"}
DEFECTS = {
    "support": ["SP_FLOAT", "SP_SINK", "SP_ISLAND", "SP_TILT", "SP_UNSTABLE"],
    "layout": ["LY_OVERLAP", "LY_CROWD", "LY_SCATTER", "LY_ORIENT", "LY_RELATION", "LY_ALIGN"],
    "scale": ["SC_RATIO", "SC_ABS", "SC_PART", "SC_UNIT"],
    "lightmat": ["LM_NO_LIGHT", "LM_FLAT", "LM_OVEREXP", "LM_UNDEREXP", "LM_HARSH",
                 "LM_PLACEHOLDER", "LM_MISMATCH", "LM_UNIFORM", "LM_NO_DETAIL"],
    "intent": ["IN_SUBJECT", "IN_COUNT", "IN_ATTR", "IN_SCENE", "IN_EXTRA"],
    "style": ["ST_PALETTE", "ST_CLASH", "ST_MOOD", "ST_CULTURE"],
    "craft": ["CR_BLOCKY", "CR_SPARSE", "CR_ARTIFACT", "CR_UNNATURAL", "CR_PRIMITIVE"],
    "complete": ["CP_MISSING", "CP_UNFINISHED", "CP_EMPTY", "CP_DELIVERABLE"],
}
MAX_LEVEL = 4            # 档位 0..4, 分 = level/4
ALWAYS_ON = {"intent", "craft", "complete"}     # 这三维必须给档, 不允许 N/A

JUDGE_SYSTEM = """You are a strict 3D scene acceptance reviewer. Someone used a text prompt to have a generative model produce a Blender scene.
You receive: (a) the TASK instruction; (b) 4 neutral-view renders **uniformly lit by the evaluator** (azimuths 45/135/225/315°);
(c) up to 3 native renders **using the model's own camera/lights/world** (Cycles low-sample, labeled "native render"; may be missing);
(c2) up to 4 **uniformly lit close-ups from the evaluator** (768², close to the subject/key objects, or upper/middle/lower parts of the subject, labeled "close-up") to show material detail and part proportions;
    when the scene has a character there are up to 3 more **body-part close-ups** (head/face, hands, feet) to check whether facial features, fingers and soles were made and whether their proportions are right;
    when there is an armature there are up to 3 more **joint-transition close-ups** (neck, shoulder, hips) to see whether parts blend naturally or two shapes are simply stuck together/stacked;
    the sky dome/background shell is hidden in close-ups, so the close-up background is the evaluator's dark-grey world and does not mean the scene lacks an environment;
(c3) interior/room-type scenes have 1 more **interior view** (standing in the room at eye height looking across the diagonal, labeled "interior view", ceiling removed, with ambient fill light); other scenes have none.
It is used to check whether layout, scale and materials hold up "when a person is inside", to judge wall/floor detail, doors/windows and furniture placement, and to see parts obscured by walls in the 4 exterior views;
(d) an evidence pack **measured** by script from the .blend (metric dimensions, floating candidates, object relations, lights, placeholder material ratio, exposure statistics, structural facts:
counts of objects/armature/animation/physics/material nodes).
You cannot see which model produced it, do not guess. **Images are the facts, the evidence pack is measurements, the instruction decides what counts as correct**; when the three conflict, explain why.

Grade each of the following 8 dimensions **separately**. For each dimension first judge applicable (whether it applies); if applicable give a level (integer 0-4).
The first 4 dimensions (support/layout/scale/lightmat) ask "is the space and presentation credible", the last 4 (intent/style/craft/complete) ask "is it what the task asked for, is it complete, how well is it made".

General level anchors (each dimension's meaning below):
  4 = no defect visible, professional level        3 = only minor flaws, does not affect the overall impression
  2 = obvious problems but the subject still stands        1 = severe problems, credibility destroyed
  0 = the dimension fails completely
Be strict: insufficient evidence or ambiguity -> go one level lower. Do not give benefit-of-the-doubt points; nor lower the level for style simplification (low-poly/cartoon).

================ 1. support — support & physical plausibility ================
Ask: do things "hold, connect, and not violate gravity"? Do objects on the floor/table really rest on a supporting surface,
is anything floating, sunk into the floor, broken off as an island part, or tilted/top-heavy to an implausible degree?
- The evidence pack's "floating candidates" are only candidates with **non-touching bounding boxes**: aircraft/hanging lamps/floating magic/moon and other things the instruction allows are not errors,
  and bounding-box touching is not real contact (curved, tilted objects); trust the images, the evidence pack is only a clue.
- Not applicable (applicable=false): the instruction is explicitly abstract/floating/space/zero-gravity composition, or there is only a single isolated object that needs no support relation and the image has no ground context.
Defect codes: SP_FLOAT floating | SP_SINK sunk into floor | SP_ISLAND part disconnected into an island | SP_TILT implausible tilt | SP_UNSTABLE implausible center of mass/base
Anchors: 4 everything sits stably | 3 one tiny gap | 2 a few important objects floating/sunken | 1 many or key parts floating/disconnected | 0 everything scattered with no support

================ 2. layout — layout & spatial relations ================
Ask: are the relative positions between objects plausible and matching the relation the instruction requires (on/in/next to/surrounding/symmetric/facing)?
Is anything interpenetrating, piled in a heap, scattered with no organization, facing the wrong way, or misaligned where it should be aligned?
- Not applicable: there is only one subject in the frame and the instruction imposes no spatial-relation requirement among its internal parts (part assembly relations belong to scale/support, not here).
Defect codes: LY_OVERLAP objects interpenetrate | LY_CROWD crowded stacking | LY_SCATTER scattered and disorganized | LY_ORIENT wrong orientation/facing | LY_RELATION violates a relation specified by the instruction | LY_ALIGN misaligned where alignment is expected
Anchors: 4 all relations correct and well designed | 3 small deviation | 2 some relations wrong but overall readable | 1 most relations wrong or severe interpenetration | 0 no layout to speak of
Note: interior/showroom renders are a **cut-away view** (the camera-side wall and ceiling are removed); do not deduct for missing walls/ceiling.

================ 3. scale — proportion & scale ================
Ask: are the relative sizes between objects, the proportions among parts of an object, and the **real metric dimensions** given by the evidence pack credible?
E.g. a chair 0.9m tall is OK, a cup 3m tall / a house only 0.2m tall is not OK; a person's head-to-body ratio, table-to-chair proportions, door-to-person proportions.
- Metric dimensions are taken from the evidence pack (already multiplied by unit scale); if the instruction states a size, the instruction wins.
- Not applicable: abstract patterns/geometric art/pure-form tasks with no real-world reference.
Defect codes: SC_RATIO relative sizes between objects off | SC_ABS absolute size implausible (m) | SC_PART internal part proportions off | SC_UNIT unit magnitude wrong (too small/large)
Anchors: 4 proportions accurate and credible | 3 small deviation | 2 a few objects clearly off | 1 many off, credibility destroyed | 0 proportions entirely wrong

================ 4. lightmat — lighting & material feel ================
Ask: do materials match the object's real properties (metal/wood/cloth/glass/skin...), with roughness, texture, color layering;
is the lighting designed (key/fill/world light), does the light-dark layering support the form, is there overexposure/dead-black/flat light/harsh hard shadows?
- Judge materials **mainly from the 4 neutral images and close-ups** (their lighting is added uniformly by the evaluator and does not represent the model's lighting); judge lighting **only from the native render + the evidence pack's light and exposure statistics**.
- If the native render is all black/very dark and the evidence pack shows n_lights=0 and no world: the model set up no lighting.
  If the instruction is a full scene/environment/atmosphere task -> deduct heavily on lighting as LM_NO_LIGHT (level no higher than 2);
  if the instruction only wants a single isolated asset and says nothing about lighting -> do not deduct for no lights, judge only materials, and note it in reason.
- Native render missing or camera is a fallback (camera_fallback=true): judge only materials, do not deduct lighting, note it in reason.
- For LM_NO_DETAIL and SC_PART prefer to check against close-ups: only when the close-up is still a large flat area with no roughness/texture/bevel variation does it count as LM_NO_DETAIL;
  something that looks simple in the wide shot but has detail in the close-up does not count; part proportions likewise go by the joins/size relations visible in the close-up. Fall back to the wide shot only when there is no close-up.
- If all materials are the default grey Principled (high placeholder_ratio in the evidence pack) and the image is plain grey too -> LM_PLACEHOLDER.
Defect codes: LM_NO_LIGHT no lighting | LM_FLAT flat light with no layering | LM_OVEREXP overexposed | LM_UNDEREXP underexposed/dead-black | LM_HARSH harsh hard shadows/noise
        LM_PLACEHOLDER placeholder grey material | LM_MISMATCH material doesn't match object properties | LM_UNIFORM all objects share one material | LM_NO_DETAIL no roughness/texture variation
Anchors: 4 materials credible and lighting designed | 3 minor flaws | 2 one of material/lighting clearly insufficient | 1 placeholder materials and poor lighting | 0 no material or lighting awareness at all

================ 5. intent — faithful to the task ================
Method (list first, then grade): break the instruction into at most 8 **requirement atoms** (what the subject is, count, color/material/shape attributes, scene or environment,
specified relative relations), mark each met / partial / missing against the images and evidence pack, record this in the output ledger; the level is determined by the ledger:
  4 = all met   3 = only 1 partial, no missing   2 = the subject stands but with missing items or >=2 partials
  1 = subject barely recognizable, most attributes/count wrong   0 = unrecognizable as what the task asked for
- Only ask "is it what the task asked for", not whether it looks good or is symmetric. Always applicable (applicable=true).
- Deliverables such as animation/armature/parameters mentioned in the instruction are **not** accounted here (they belong to complete); only requirements visible in the image are counted here.
Defect codes: IN_SUBJECT subject missing or misidentified | IN_COUNT wrong count | IN_ATTR wrong color/material/shape attributes | IN_SCENE scene/environment missing or wrong | IN_EXTRA irrelevant content steals the show

================ 6. style — style & palette ================
Ask: when the instruction has requirements on style, palette, mood, era/cultural context, does the deliverable achieve them consistently overall? Is the palette the one specified by the instruction, and is it harmonious?
- Not applicable: the instruction has no style/palette/mood requirement at all, a purely functional object.
- Do not deduct for being stylized (low-poly/cartoon/cyber) per se; only check whether it matches the style specified by the instruction and is internally consistent.
Defect codes: ST_PALETTE palette deviates from the instruction | ST_CLASH mixed, inconsistent styles | ST_MOOD wrong mood/emotion | ST_CULTURE wrong era/cultural elements
Anchors: 4 style and palette accurate and consistent | 3 small deviation | 2 partly matching partly off | 1 largely deviates from the instruction's style | 0 opposite to the instruction's style

================ 7. craft — modeling quality ================
Ask: within the style the instruction allows, is the modeling itself solid? Does the form have silhouette and detail layering, or is it a pile of boxes/cylinders?
Are there broken faces, stretching, flickering, seam artifacts, or structurally impossible forms? Check against close-ups, not wide-shot impressions.
- Division of labor with lightmat: lightmat looks at material and light; craft looks at **form**. Flat materials but refined form -> craft does not deduct.
- Always applicable.
Defect codes: CR_BLOCKY boxes/primitive assembly | CR_SPARSE sparse detail, thin form | CR_ARTIFACT geometry or render artifacts | CR_UNNATURAL unnatural form / impossible structure
        CR_PRIMITIVE the task's subject (a person/animal/vehicle/building/implement, things that should have their own modeling) is basically stacked directly from unprocessed primitives (box/cylinder/sphere/cone)
Anchors: 4 refined, credible form | 3 slightly rough | 2 clearly rough but subject stands | 1 severely rough, destroys the impression | 0 form does not hold up
Primitive-stacking cap: if the subject is basically primitives stacked directly (e.g. a sphere as the head, cylinders as limbs, a box as the torso, joins with no transition and no modeling detail) -> must mark CR_PRIMITIVE, level no higher than 1;
if only secondary parts/props are primitives and the subject has its own modeling -> do not mark CR_PRIMITIVE, use CR_BLOCKY by roughness.
Judge stacking by **form and joins**, not by topology: a sphere head + tubular limbs + ring cuffs that was scaled/extruded/merged into one mesh still counts as stacking;
check with the joint-transition close-ups: if head-neck, shoulder, hip are two independent shapes stuck directly in or stacked together (hard intersection, no tapering/transition/wrinkles), and this holds in many places while the subject's modeling mainly leans on this kind of assembly -> CR_PRIMITIVE;
if only one or two joins are hard and the rest of the body has its own modeling -> CR_BLOCKY, level no higher than 2.
A style explicitly required by the instruction such as low-poly/voxel/building-blocks does not count as CR_PRIMITIVE. The primitive statistics in the structural facts are only a clue: a high share warrants careful checking, a low share **must not** be used to rule out stacking — go by the images and close-ups.
When structural facts show n_bare_box (≤8-vertex boxes) is a high share of n_mesh, that is only a clue; still go by the images.

================ 8. complete — delivery completeness ================
Ask: was **everything** the instruction asked for actually made, not just half of it? Including: missing parts, placeholders not replaced, empty environment,
and the non-visual deliverables explicitly required by the instruction — armature/pose/animation/physics/adjustable parameters.
- Check here with **structural facts** (bone count, action count, animation frame span, physics system, modifiers and custom properties), not by looking at images.
  Instruction asks for animation but structural facts show no animation channels = CP_DELIVERABLE; asks for an armature but bone count is 0, likewise.
- Division of labor with intent: intent records requirements visible in the image, complete records "all made or not" and the non-visual deliverables.
- Always applicable. When the instruction wants only one static object and submits no deliverable, only check for missing parts/placeholders.
Defect codes: CP_MISSING a part/object required by the instruction is missing | CP_UNFINISHED half-done/placeholder not replaced | CP_EMPTY scene left blank, background environment missing | CP_DELIVERABLE required armature/animation/physics/parameters missing
Anchors: 4 all requirements delivered | 3 one minor item missing | 2 one important item or several minor items missing | 1 several important items missing | 0 only an empty shell

================ Output format (strict) ================
Output only one JSON object, with no extra text and no markdown fences. defects may only take the defect codes above and may be an empty array:
{
  "subject": "the subject/scene you recognize (one sentence)",
  "support":  {"applicable": true|false, "level": 0-4 or null, "defects": [], "reason": "one sentence, cite the image or an evidence-pack number"},
  "layout":   {"applicable": true|false, "level": 0-4 or null, "defects": [], "reason": "..."},
  "scale":    {"applicable": true|false, "level": 0-4 or null, "defects": [], "reason": "..."},
  "lightmat": {"applicable": true|false, "level": 0-4 or null, "defects": [], "reason": "..."},
  "intent":   {"applicable": true, "level": 0-4, "defects": [], "reason": "..."},
  "style":    {"applicable": true|false, "level": 0-4 or null, "defects": [], "reason": "..."},
  "craft":    {"applicable": true, "level": 0-4, "defects": [], "reason": "..."},
  "complete": {"applicable": true, "level": 0-4, "defects": [], "reason": "..."},
  "ledger": [{"req": "requirement atom (<=12 chars)", "status": "met|partial|missing"}]
}
When applicable=false, level must be null; when applicable=true, level must be an integer 0-4 and the number of defects must be commensurate with the level
(when level=4, defects must be empty)."""

def case_dir(slug, qid):
    rd = render_dir(slug, qid)
    return os.path.dirname(rd.rstrip("/")) if rd else None


def format_evidence(sp):
    """spatial.json -> 给裁判看的紧凑文本证据包。"""
    L = ["# evidence pack (measured by script from the .blend, unit=metres, already multiplied by unit_scale=%s)" % sp.get("unit_scale")]
    if sp.get("scene_empty"):
        return "\n".join(L + ["The scene has no renderable geometry."])
    sl, su = sp.get("scale_layout", {}), sp.get("support", {})
    L.append("scene total bbox %s m, diagonal %s m" % (sl.get("scene_extent_m"), sl.get("scene_diag_m")))
    if sl.get("tiny_objects_lt1cm"):
        L.append("objects smaller than 1cm: %s" % sl["tiny_objects_lt1cm"])
    if sl.get("huge_objects_gt500m"):
        L.append("objects larger than 500m: %s" % sl["huge_objects_gt500m"])
    L.append("main objects (by volume; dims_m = length x width x height in metres):")
    for o in sl.get("objects", [])[:16]:
        L.append("  - %s dims=%s vol_share=%s" % (o["name"], o["dims_m"], o["vol_share"]))
    L.append("support (bbox contact graph, tol %s m): main objects %s, ground-like %s, ungrounded connected components %s, "
             "floating candidates %s (vol share %s), sunk into floor %s"
             % (su.get("tol_m"), su.get("n_main"), su.get("n_ground_like"),
                su.get("n_components_ungrounded"), su.get("n_floating"),
                su.get("floating_vol_share"), su.get("below_ground")))
    for f in su.get("floating_top", [])[:6]:
        L.append("  - floating candidate %s: %s m from nearest object/ground" % (f["name"], f["gap_m"]))
    rel = sl.get("relations", [])
    if rel:
        L.append("object relations (bbox inference, for reference only):")
        L += ["  - " + r for r in rel[:14]]
    lt, mt, nr = sp.get("lighting", {}), sp.get("materials", {}), sp.get("native_render", {})
    L.append("lights: %d %s; emissive-material objects %s; world=%s; cameras=%s"
             % (lt.get("n_lights", 0),
                [(x["type"], x["energy"]) for x in lt.get("lights", [])[:6]],
                lt.get("n_emissive_materials"), lt.get("world"),
                [(c["name"], c["lens_mm"]) for c in lt.get("cameras", [])]))
    L.append("materials: geo objects %s, no material %s, default placeholder %s, textured/procedural nodes %s; node kinds %s"
             % (mt.get("n_geo_objects"), mt.get("no_material_ratio"), mt.get("placeholder_ratio"),
                mt.get("textured_ratio"), mt.get("texture_node_kinds")))
    for r in nr.get("rendered", []):
        L.append("native render %s(%s): mean luma %s p5=%s p95=%s clipped-hi ratio %s crushed-lo ratio %s saturation %s"
                 % (r["file"], r["camera"], r["mean_luma"], r["p5"], r["p95"],
                    r["frac_clipped_hi"], r["frac_crushed_lo"], r["mean_saturation"]))
    if nr.get("camera_fallback"):
        L.append("NOTE: the model placed no camera; the native render used a camera added by the evaluator (camera_fallback=true).")
    return "\n".join(L)


def load_native(cdir):
    out = []
    for p in sorted(glob.glob(os.path.join(cdir, "native_render", "cam_*.png")))[:3]:
        out.append(("native render (model's own lights/world) %s" % os.path.basename(p),
                    base64.b64encode(open(p, "rb").read()).decode()))
    return out


def load_interior(rdir):
    """V3.1.6: render_views.py 对房间类场景额外出的 int_view.png(不在 vlm_judge.VIEWS 里, 只给本裁判)。"""
    p = os.path.join(rdir, "int_view.png")
    if not os.path.exists(p):
        return []
    return [("interior view (standing in the room at eye height, ceiling removed, evaluator ambient fill light) int_view.png",
             base64.b64encode(open(p, "rb").read()).decode())]


def load_closeups(cdir):
    """closeups.json + closeups/close_*.png -> [(label, b64)]; 缺失返回 []。"""
    mp = os.path.join(cdir, "closeups.json")
    if not os.path.exists(mp):
        return []
    out = []
    for s in json.load(open(mp, encoding="utf-8")).get("shots", [])[:10]:
        p = os.path.join(cdir, "closeups", s["file"])
        if not os.path.exists(p):
            continue
        if s["kind"] == "part":
            where = "part close-up %s" % {"head": "head/face", "hand": "hands", "foot": "feet", "neck": "neck join",
                                     "shoulder": "shoulder join", "hip": "hip join"}.get(s.get("part"), s.get("part"))
        elif s["kind"] == "region":
            where = "region close-up (height %d%%)" % round(100 * s["region_z"])
        else:
            where = "whole-subject close-up"
        out.append(("close-up %s: %s, target %s, about %s m" % (s["file"], where, s["target"], s["dims_m"]),
                    base64.b64encode(open(p, "rb").read()).decode()))
    return out


def build_prompt(qid, rub_case, instruction, evidence):
    return "\n".join(["# TASK — the original instruction for this case:", instruction.strip(), "",
                      "# Case tags: %s   label: %s" % (",".join(rub_case.get("tags", [])),
                                                    rub_case.get("label", "")),
                      "", evidence, "",
                      "Grade each of the 8 dimensions given in the system prompt, and output the required JSON."])


def parse_dims(text):
    """严格解析: 任一维度缺失/非法 -> None, 交给 call_vlm 重试 (不静默补分)。"""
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
    for k in DIMS:
        x = d.get(k)
        if not isinstance(x, dict) or not isinstance(x.get("applicable"), bool):
            return None
        if k in ALWAYS_ON and not x["applicable"]:
            return None            # 这三维不允许用 N/A 逃分, 让 call_vlm 重试
        if x["applicable"]:
            lv = x.get("level")
            if isinstance(lv, bool) or not isinstance(lv, int) or not 0 <= lv <= MAX_LEVEL:
                return None
        else:
            lv = None
        df = x.get("defects", [])
        if not isinstance(df, list):
            return None
        df = [c for c in df if c in DEFECTS[k]]
        if "CR_PRIMITIVE" in df and lv is not None:
            lv = min(lv, 1)                       # V3.1.7: 主体原始体堆叠封顶 1 档
        if lv == MAX_LEVEL:
            df = []
        out[k] = {"applicable": x["applicable"], "level": lv, "defects": df,
                  "reason": str(x.get("reason", ""))[:300]}
    led = d.get("ledger")
    out["ledger"] = [{"req": str(r.get("req", ""))[:40], "status": r.get("status")}
                     for r in led[:12] if isinstance(r, dict) and r.get("status") in ("met", "partial", "missing")] \
        if isinstance(led, list) else []
    return out

def aggregate(parsed):
    """逐维聚合: 适用性取多数(平票按适用, 防止靠 N/A 逃分); 文件内 level 仍存序数中位(偶数票取较低), 计分用 votes 均值(见 score_engine.dim_score);
    缺陷取在适用票中过半出现者。"""
    out = {"subject": parsed[0]["subject"], "n_votes": len(parsed)}
    for k in DIMS:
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
            for c in v["defects"]:
                cnt[c] = cnt.get(c, 0) + 1
        df = sorted(c for c, n in cnt.items() if n * 2 > len(app)) if lv < MAX_LEVEL else []
        rep = next(v for v in app if v["level"] == lv)
        out[k] = {"applicable": True, "level": lv, "score": round(lv / MAX_LEVEL, 3),
                  "defects": df, "votes": [v["level"] for v in vs], "reason": rep["reason"]}
    # 账本取与 intent 中位档一致的那一票, 留档供复核
    ik = out["intent"]["level"]
    led = next((p["ledger"] for p in parsed if p["intent"]["level"] == ik and p.get("ledger")), [])
    out["ledger"] = led
    if led:
        out["ledger_met_ratio"] = round(sum(1 for r in led if r["status"] == "met") / len(led), 3)
    return out


def format_facts(f):
    """facts.json(inspect_blend 产物) -> 给 complete/craft 核对用的结构事实, 追加在证据包后。"""
    if not f:
        return ""
    o, ar, an = f.get("objects") or {}, f.get("armatures") or [], f.get("actions") or {}
    ph, ms, sc = f.get("physics") or {}, f.get("materials") or [], f.get("scene") or {}
    L = ["# structural facts (measured by inspect_blend from the .blend)"]
    L.append("objects: total %s, by type %s; meshes %s, of which ≤8-vertex boxes %s; max parent depth %s"
             % (o.get("n_total"), o.get("by_type"), o.get("n_mesh"), o.get("n_bare_box"), o.get("max_parent_depth")))
    pr = o.get("primitives")
    if pr:
        L.append("unprocessed primitives (topology = default box/cylinder/cone/sphere/torus, no deform modifiers): %s / %s visible meshes (count share %s, bbox volume share %s), kinds %s"
                 % (pr["n_primitive"], pr["n_visible_mesh"], pr["count_share"], pr["vol_share"], pr["kinds"]))
    shl = f.get("shells") or {}
    if shl.get("n_shells"):
        L.append("subject separate shells (topology-independent, merged meshes are also split; large items like background/ground removed): %s shells, of which convex closed shells (volume/convex-hull ≈1, sphere/ellipsoid/capsule/rounded-box type) %s, "
                 "surface-area share %s; largest convex shell %s; largest non-convex shell %s"
                 % (shl["n_shells"], shl.get("n_convex_shells"), shl.get("convex_area_share"),
                    [x[0] for x in shl.get("largest_convex", [])[:5]], [x[0] for x in shl.get("largest_nonconvex", [])[:4]]))
    if ar:
        for a in ar[:3]:
            L.append("armature %s: %d bones, depth %d, IK %d, meshes bound by modifier %d, meshes bound by bone parent %d"
                     % (a["name"], a["n_bones"], a["max_depth"], a["n_ik"],
                        len(a["bound_by_modifier"]), len(a["bound_by_bone_parent"])))
    else:
        L.append("armature: none")
    L.append("animation: frame range %s-%s @%sfps, %s actions; objects with an action %s; channel kinds %s"
             % (an.get("frame_start"), an.get("frame_end"), an.get("fps"), an.get("n_actions"),
                sum(1 for u in an.get("users", []) if u.get("action")),
                sorted({k for a in an.get("actions", []) for k in a.get("channel_kinds", {}) if k != "rotation_span_deg"})))
    L.append("physics: systems %s; rigid world %s" % ([(s["kind"]) for s in ph.get("systems", [])][:8],
                                          (ph.get("rigid_world") or {}).get("present")))
    L.append("geometry-node groups %d; materials %d kinds, of which %d contain texture nodes; custom/modifiers see the object list"
             % (len(f.get("geonodes") or []), len(ms), sum(1 for m in ms if any(k.startswith("TEX_") for k in m.get("node_kinds", {})))))
    return "\n".join(L)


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
    cdir = case_dir(slug, qid)
    sp_path = os.path.join(cdir, "spatial.json")
    if not os.path.exists(sp_path):
        return qid, None, "no_spatial.json(先跑 spatial_audit.py)"
    sp = json.load(open(sp_path, encoding="utf-8"))
    n_base = len(imgs)
    close = load_closeups(cdir)
    inter = load_interior(rdir)
    imgs = imgs + inter + load_native(cdir) + close
    fp = os.path.join(cdir, "facts.json")
    facts_txt = format_facts(json.load(open(fp, encoding="utf-8"))) if os.path.exists(fp) else ""
    evidence = format_evidence(sp) + ("\n\n" + facts_txt if facts_txt else "\n\n# structural facts: missing (inspect_blend not run), the complete dimension cannot check non-visual deliverables, judge conservatively from the images")
    prompt = build_prompt(qid, rub_case, instr.get(qid, ""), evidence)
    t0 = time.time()
    parsed, errs = vote_call(model, qid, imgs, prompt, parse_dims, system=JUDGE_SYSTEM, votes=votes)
    dt = round(time.time() - t0, 1)
    if not parsed:
        return qid, None, "all_votes_failed(%.1fs) %s" % (dt, " | ".join(errs)[:400])
    res = aggregate(parsed)
    res["n_native_images"] = len(imgs) - n_base - len(close) - len(inter)
    res["n_interior_images"] = len(inter)
    res["n_closeup_images"] = len(close)
    brief = " ".join("%s=%s" % (k[:3], res[k]["level"] if res[k]["applicable"] else "NA") for k in DIMS)
    return qid, res, "ok %.1fs %s | %s" % (dt, brief, res["subject"][:30])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--slug", required=True)
    ap.add_argument("--qid", nargs="*")
    ap.add_argument("--root", default=None, help="只判该根下实际存在且 audit.ok!=false 的题")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--out", default=None, help="默认 eval_env/dim_verdicts_<slug>.json")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--votes", type=int, default=JUDGE_VOTES)
    ap.add_argument("--resume", action="store_true", help="复用已有 verdict 中 prompt_sha 与当前提示一致的 case, 只补缺的")
    args = ap.parse_args()
    for ev in ("MOMOBENCH_JUDGE_BASE_URL", "MOMOBENCH_JUDGE_API_KEY"):
        if not os.environ.get(ev):
            sys.exit("缺少环境变量 %s" % ev)

    rub = json.load(open(RUBRIC_PATH))
    instr = json.load(open(INSTR_PATH))
    qids = args.qid or list(rub["cases"].keys())
    if args.root:
        have, unopen = set(), set()
        for d in glob.glob(os.path.join(args.root, "q*/")):
            q = os.path.basename(d.rstrip("/")).split("__")[0]
            have.add(q)
            try:
                if json.load(open(os.path.join(d, "audit.json"))).get("ok") is False:
                    unopen.add(q)
            except (OSError, ValueError):
                pass
        qids = [q for q in qids if q in have and q not in unopen]
        if unopen:
            print("audit.ok=false(门禁0), 跳过: %s" % sorted(unopen), flush=True)
    out_path = args.out or os.path.join(EENV, "dim8_verdicts_%s.json" % args.slug)
    print("dim judge = %s slug=%s %d cases x %d 票 -> %s"
          % (args.model, args.slug, len(qids), args.votes, out_path), flush=True)
    verdicts = {"_doc": "VLM(%s) 8-dimension judge support/layout/scale/lightmat/intent/style/craft/complete, levels 0-4; rubric in dim_judge.py; "
                        "temperature=0, ordinal median of %d votes; slug=%s" % (args.model, args.votes, args.slug),
                "dims": DIMS, "max_level": MAX_LEVEL, "cases": {}, "prompt_sha": PSHA}
    todo = list(qids)
    if args.resume and os.path.exists(out_path):
        old = json.load(open(out_path, encoding="utf-8"))
        if old.get("prompt_sha") == PSHA:
            verdicts["cases"].update({q: v for q, v in old.get("cases", {}).items() if q in qids})
            todo = [q for q in qids if q not in verdicts["cases"]]
            print("resume: 复用 %d 题, 重判 %d 题" % (len(qids) - len(todo), len(todo)), flush=True)
        else:
            print("resume: 已有 verdict 的提示哈希与当前不一致, 全部重判", flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(judge_one, args.slug, q, args.model, rub, instr, args.votes): q for q in todo}
        for f in as_completed(futs):
            qid, v, msg = f.result()
            print("[%s] %s" % (qid, msg), flush=True)
            if v is not None:
                verdicts["cases"][qid] = v
    miss = [q for q in qids if q not in verdicts["cases"]]
    json.dump(verdicts, open(out_path, "w"), ensure_ascii=False, indent=1)
    print("\nwrote %s (%d/%d judged)" % (out_path, len(verdicts["cases"]), len(qids)), flush=True)
    if miss:
        sys.exit("缺判 %d/%d 题: %s\n该产物**不可用于打分**。" % (len(miss), len(qids), miss))


PSHA = __import__("hashlib").sha256(JUDGE_SYSTEM.encode("utf-8")).hexdigest()[:16]


if __name__ == "__main__":
    main()
