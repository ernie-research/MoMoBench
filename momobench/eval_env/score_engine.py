#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""无GT profile 评分引擎: 读 audit/eval_summary/l2_score/rubric/image_verdicts, 按5.3权重出分。"""
import json, os, re, glob, sys, unicodedata
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from facts_checks import FACTS_CHECKERS
from aggregate_report import gate_faces, has_volume

ROOT = os.environ.get("SCORE_ROOT", "/opt/b3bench/sampled_cases")
ENV = "/opt/b3bench/eval_env"
# 每模型可覆盖 image_verdicts / clip_verdicts / 输出文件
IV_PATH = os.environ.get("SCORE_IV", os.path.join(ENV, "image_verdicts.json"))
CV_PATH = os.environ.get("SCORE_CV", os.path.join(ENV, "clip_verdicts.json"))
UV_PATH = os.environ.get("SCORE_UV", os.path.join(ENV, "usability_verdicts.json"))
OUT_PATH = os.environ.get("SCORE_OUT", os.path.join(ENV, "scores_all.json"))

# V3.1.9 custom-property 别名表 (has_custom_prop 稳健匹配; 仅7道含该检查的题用)
_ALIAS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "custom_prop_aliases.json")
try:
    PROP_ALIASES = json.load(open(_ALIAS_PATH, encoding="utf-8")).get("props", {})
except Exception:
    PROP_ALIASES = {}
# V3.1.9 语义兜底 (prop_sem_check.py; SCORE_PROPSEM 指向 prop_sem.json 时启用)
PROPSEM_PATH = os.environ.get("SCORE_PROPSEM")
PROPSEM = (json.load(open(PROPSEM_PATH, encoding="utf-8"))
           if PROPSEM_PATH and os.path.exists(PROPSEM_PATH) else None)

# 层权重 (无GT profile): L1=.12 L2=.26 L3=.37 L4=.25, 见下方 LW。
# 层内子项只按比例混合(lnum/lden 归一), 故这里的绝对值仅影响名义展示, 比例保持不变。
#
# 2026-10-13 权重重配（依据 40 行 (模型,题) 实测的「题内去均值」判别力与观感一致性）:
#   - L1_hygiene .04 → .02：题内标准差仅 0.035、均值 0.972，是个**近似常数**，
#     撬不动任何排名，占着权重纯浪费。保留小权重当信号，不当分数驱动。
#   - L2_selfcon .0625 → .025：题内去均值与观感的相关 r=**-0.09**，是**反向激励** ——
#     DINO 四视角互相似度在无特征/旋转对称几何上最大化，等于奖励"少建细节"。
#     不归零，因为它还能抓"相机没真绕圈""几何崩成一团"这类异常。
#   - L2_aes .0625 → .11、L3_image .15 → .185、L1_topo .07 → .09：这三项观感一致性
#     最高(r=1.00 / 0.92 / 0.43)，权重补给它们。视觉端(aes+image) 合计 .212 → .310。
#   - L3_script .20 → .165：仍是单项最重，但不再和 L4_dyn 组成 .367 的不可区分大块。
# 鲁棒性：±25% 权重扰动 400 次，榜单顺序 100% 不变；逐题冠军零翻转。备份 score_engine.py.bak_w
#
# 2026-10-15 引入 L2_integrity（形态完整度）并重配层权。动机是实测出来的一个硬伤:
#   44 条 image_check 里只有 9 条(20%)在问"形态完整/无破形", 其余全是"某部件存不存在",
#   且 10 道题里有 3 道一条都没有。于是"这东西做坏了没有"在分层分里的实权只有
#   0.00~0.098 —— 一辆车顶熔融、玻璃全缺的 SUV 照样拿 raw 0.680(L3_script 1.00、
#   L4_mat .92、L4_org/L4_dyn 1.00 全给满)。唯一看得见破形的信号是 usability 判官,
#   而它是个 ×0.25 的乘数, 于是整张榜单的区分度(raw 1.19倍 → total 1.73倍)全由那一次
#   三档投票产生, 11 个指标形同虚设。
#   改法: 图像判官额外输出连续的 integrity(0~1, 只评几何形体是否成立, 不含美观),
#   作为 L2 的一等子项给实权 .170(层内 42.5%, 折到总分 .145);
#   层权从对破形盲视的 L4(.25→.20)与 L3(.37→.34)各挪一点给 L2(.26→.34);
#   L3 层内把权重从 script(.165→.120)移给 image(.185→.230)。
#   折到总分: 盲视项(hygiene/closure/script/mat/org/dyn)合计 .472 → .365,
#   真看渲染图的项 .456 → .564。
#   配套: 可用性乘数 1/.6/.25 软化为 1/.85/.6(见 _USA_LEVELS) —— 破形已在分层分里
#   计价, 再乘 ×0.25 是重复计价, 且会继续支配榜单。
W = {"L1_hygiene": .02, "L1_closure": .04, "L1_topo": .09,
     "L2_sim": .115, "L2_selfcon": .025, "L2_aes": .090, "L2_integrity": .170,
     "L3_script": .120, "L3_image": .230,
     "L4_mat": .05, "L4_org": .0333, "L4_dyn": .1667}
LW = {"L1": .12, "L2": .34, "L3": .34, "L4": .20}

# 2026-10-20 新增第 6 层 L6「空间与呈现」(四个整体维度, 由 dim_judge.py + spatial_audit.py 供证据):
#   支撑与物理合理 / 布局与空间关系 / 比例与尺度 / 光照与材质质感。
# **可选接入**: 只有给了 SCORE_DV(dim_verdicts_<slug>.json)才启用, 且此时才用 LW_V2;
# 不给则与旧版逐位一致(旧榜单可复现)。新旧总分口径不同, 不可直接比较。
# 单独成层而不塞进 L1/L2: 这四项是 VLM 加实测证据判的, 不是纯几何; 塞进 L1 会让"几何层"一半权重
# 变成视觉判断。层内 N/A(如单体题无布局)按比例重归一, 四项全 N/A 则整层剔除并重归一层权。
W_V2 = {"L6_support": .25, "L6_layout": .25, "L6_scale": .20, "L6_lightmat": .30}
LW_V2 = {"L1": .10, "L2": .28, "L3": .28, "L4": .18, "L6": .16}
DV_KEY = {"L6_support": "support", "L6_layout": "layout",
          "L6_scale": "scale", "L6_lightmat": "lightmat"}
W.update(W_V2)
# 2026-10-20 八维版 (dim_judge 扩到 8 维, verdict 文件的 dims 含 intent 时自动启用; 4 维旧 verdict 仍走 W_V2/LW_V2):
# 后四维 intent 题意还原 / style 风格配色 / craft 造型做工 / complete 交付完整度。
# intent 与 L3_image、L2_sim 有部分重叠, 所以层权 L6 只升到 .20 而非更高; 层内 intent 给最高维权(.20)。
W_V3 = {"L6_support": .12, "L6_layout": .13, "L6_scale": .12, "L6_lightmat": .15,
        "L6_intent": .20, "L6_style": .08, "L6_craft": .10, "L6_complete": .10}
LW_V3 = {"L1": .09, "L2": .25, "L3": .27, "L4": .19, "L6": .20}
DV_KEY_V3 = dict(DV_KEY, L6_intent="intent", L6_style="style", L6_craft="craft", L6_complete="complete")
L6_ALL = set(W_V2) | set(W_V3)
for _k, _v in W_V3.items():
    W.setdefault(_k, _v)                      # 仅为让 active_w 过滤逻辑能认出新键; 八维实际权重用 W_V3
DV_PATH = os.environ.get("SCORE_DV")          # 未设 = 不接四维判官(旧口径)

# 2026-10-20 新增 L7 动画层 (anim_judge.py, 24 帧均匀采样): 只对"题面要求运动"的 case 计入。
# 可选接入: 设了 SCORE_AV(anim_verdicts_<slug>.json)才启用; 未要求运动的题该层 = N/A, 整层剔除并重归一层权
# (不是满分也不是零分)。要求运动但产物静止/单帧 -> 判官侧确定性给 0 档, 这里照实计入。
W_L7 = {"L7_motion": .30, "L7_smooth": .25, "L7_physical": .20, "L7_follow": .25}
LW_L7 = float(os.environ.get("SCORE_LW_L7", .25))   # 动画层层权; 11-17 由 .08 调到 .25 (校准集 Arena 一致率 83.7% -> 85.1%), 环境变量可覆盖
AV_KEY = {"L7_motion": "motion", "L7_smooth": "smooth", "L7_physical": "physical", "L7_follow": "follow"}
AV_PATH = os.environ.get("SCORE_AV")
# 2026-10-21 新增 L7_checks: rubric.anim_checks 逐条二值核对 (anim_check_judge.py), 题内按条目权重 a:<id> 加权平均。
# 可选接入: 设了 SCORE_ACV(anim_check_verdicts_<slug>.json)且同时设了 SCORE_AV 才启用; 没有 anim_checks 的题该项 N/A,
# 层内重归一, 所以旧题库/旧 rubric 的 L7 与不设 SCORE_ACV 时逐位相同。权重 .67 使该项约占 L7 层内 40% (四个整体维度合计 1.0)。
ACV_PATH = os.environ.get("SCORE_ACV")
if ACV_PATH:
    W_L7["L7_checks"] = float(os.environ.get("SCORE_W_L7_CHECKS", .67))
# 2026-11-10 V3.1.7 新增 L7_camera: 画面质量/运镜 (cam_judge.py, 只看模型交付的 mp4)。设了 SCORE_CAMV 且同时设了 SCORE_AV 才启用;
# 该题未要求运动 / 没有可用 mp4(已由视频一致性因子处罚) -> N/A, 层内重归一。权重 .25 与 follow 相同。
# 2026-11-17 V3.1.7 车轮规则判定 (mech_check.py): 设了 SCORE_MECH 时, L7_checks 里的车轮滚动条目改用实测值
# (VLM 抽检图分不出车轮转动/反转); 量不了的条目(值为 None)仍用 VLM。其余条目不变。
MECH_FLAWED = {"wrong_axis", "reversed", "mixed"}
MECH_PATH = os.environ.get("SCORE_MECH")
MECH = (json.load(open(MECH_PATH, encoding="utf-8")) if os.path.exists(MECH_PATH) else {}) if MECH_PATH else None
# 2026-11-17 V3.1.7 灯光条目判定 (light_check.py): 设了 SCORE_LIGHT 时, L7_checks 里讲灯光/发光/明暗的条目改用
# "模型自己的灯光重渲 24 帧 + .blend 实测灯光曲线" 的 VLM 判定 (原接触表是中性三点光, 看不出模型的灯光动画)。
# probe 失败的题 checks 为空, 这些条目仍用原 VLM。车轮实测优先于灯光判定。
LIGHT_PATH = os.environ.get("SCORE_LIGHT")
LIGHTV = (json.load(open(LIGHT_PATH, encoding="utf-8")) if os.path.exists(LIGHT_PATH) else {}) if LIGHT_PATH else None
CAMV_PATH = os.environ.get("SCORE_CAMV")
if CAMV_PATH:
    W_L7["L7_camera"] = float(os.environ.get("SCORE_W_L7_CAMERA", .25))
W_CRAFT = float(os.environ.get("SCORE_W_CRAFT", .25))

# 2026-10-20 新增: 检查项重要性权重 3/2/1 (annotate_weights.py 产出 rubric_weights.json)。
# 可选接入: 设了 SCORE_WEIGHTS 才对 L3_script / L3_image / L4_dyn 做加权平均, 不设则逐位等权(旧口径)。
WT_PATH = os.environ.get("SCORE_WEIGHTS")
WT = json.load(open(WT_PATH, encoding="utf-8")) if WT_PATH else None

# 2026-10-20 判官票聚合: 设 SCORE_VOTEMEAN=1 则八维/动画层的维度分 = 各适用票档位的算术平均 / 4,
# 不设则沿用 verdict 里存的中位档分(旧口径逐位不变)。实测 4 个模型的 319 个八维项里 27% 三票不一致,
# 但没有任何一项极差 >= 2 档, 中位与均值相差 < 0.5 档; 均值保留了"2/2/3 vs 2/2/2"的差别。
# 判官侧确定性 0 档(votes 为空)回落到存的 score。缺陷码仍按 verdict 里的过半规则, 不受影响。
VOTEMEAN = os.environ.get("SCORE_VOTEMEAN") == "1"
VOTE_MAX_LEVEL = 4

def dim_score(d):
    if not d.get("applicable"):
        return None
    if VOTEMEAN:
        vs = [v for v in (d.get("votes") or []) if isinstance(v, (int, float))]
        if vs:
            return round(sum(vs) / len(vs) / VOTE_MAX_LEVEL, 4)
    return d["score"]

# 2026-10-20 可编辑性实测 (SCORE_EDIT=1 启用; 不设则 L4_org 逐位保持旧口径 = 集合数 + 有无驱动/自定义属性):
# 旧 L4_org 只数集合个数和有没有驱动, 看不出资产是不是"能被别人接着改"。启用后用 inspect_blend.editability 实测:
#   组织 .20 集合分层且物体不堆在场景根; 命名 .25 物体/材质/骨骼不是 Cube.001 / Material.003 / Bone.002 这类默认名;
#   变换 .20 缩放已应用(无非 1 缩放/负缩放); 原点 .10 原点不远离几何; 清洁 .10 无孤儿数据(users=0);
#   参数化 .15 用了修改器/实例化(共享网格)/驱动/自定义属性之一(非破坏性、可调参)。缺 facts 回落到旧公式。
EDIT = os.environ.get("SCORE_EDIT") == "1"
EDIT_W = {"org": .20, "naming": .25, "xform": .20, "origin": .10, "clean": .10, "param": .15}

def edit_score(facts, scene, modsd):
    e = (facts or {}).get("editability")
    if not e or not e.get("n_objects"):
        return None, None
    no, nm = e["n_objects"], max(e.get("n_mesh", 0), 1)
    root_frac = min(1.0, e.get("objects_in_scene_root", 0) / no)
    parts = {"org": clamp(min(e.get("n_collections", 0), 4) / 4) * (0.5 + 0.5 * (1 - root_frac))}
    nfr = [1 - e.get("default_named_objects", 0) / no]
    if e.get("n_materials"):
        nfr.append(1 - e.get("default_named_materials", 0) / e["n_materials"])
    if e.get("n_bones"):
        nfr.append(1 - e.get("default_named_bones", 0) / e["n_bones"])
    parts["naming"] = clamp(sum(nfr) / len(nfr))
    parts["xform"] = clamp(1 - 0.7 * (e.get("unapplied_scale", 0) + e.get("negative_scale", 0)) / nm)
    parts["origin"] = clamp(1 - e.get("origin_off", 0) / nm)
    parts["clean"] = clamp(1 - sum(e.get("orphans", {}).values()) / 10)
    param = (modsd.get("driver_count", 0) > 0 or bool(modsd.get("custom_props")) or
             e.get("n_obj_with_modifiers", 0) > 0 or e.get("shared_mesh_datablocks", 0) > 0)
    parts["param"] = 1.0 if param else 0.3
    tot = sum(EDIT_W[k] * parts[k] for k in EDIT_W)
    return clamp(tot), {k: round(v, 3) for k, v in parts.items()}

def wmean(vals, keys, qid):
    """vals 与 keys 等长; 无权重表 -> 等权均值; 缺某项权重按 2 处理。空 -> None。"""
    if not vals:
        return None
    if WT is None:
        return sum(vals) / len(vals)
    w = [WT.get(qid, {}).get(k, 2) for k in keys]
    return sum(v * x for v, x in zip(vals, w)) / sum(w)

def clamp(x, lo=0.0, hi=1.0): return max(lo, min(hi, x))

def load_case_dirs():
    # SCORE_QID: 空格分隔的题号白名单(eval_pipeline --qid 子集评测时传入)。
    # 不传=全部。必须有这个白名单: 否则子集跑完只有子集的 verdict, 而这里仍扫出
    # 全部 10 个目录, 缺 verdict 严检会把 9 道没评的题当缺判, 整个打分被拦下。
    want = set((os.environ.get("SCORE_QID") or "").split())
    out = {}
    for d in sorted(glob.glob(os.path.join(ROOT, "q*/"))):
        qid = os.path.basename(d.rstrip("/")).split("__")[0]
        if want and qid not in want:
            continue
        out[qid] = d.rstrip("/")
    return out

NAMES2 = os.environ.get("SCORE_NAMES2") == "1"
# 2026-11-24 L4_mat 不再按"单个物体的材质槽数"计分 (SCORE_MAT2=1 启用; 不设则逐位保持旧口径)。
# 旧式 0.5·min(材质总数/10) + 0.5·min(单物体最多槽数/6): 一物体一材质的建法(GPT 系, 82% 的 trial 最多 1 槽)
# 后一半只拿 1/6, 同样 12 种材质分到 12 个物体上就比塞进一个物体 6 个槽低 .42。新式两半都与怎么分配无关:
# 0.5·min(实际挂在 mesh 上的材质数/20) + 0.5·min(这些材质里外观不同的种数/12)。分母 11-24 由 10/6 调严到 20/12
# (10/6 下 81% 的 trial 满分; 20/12 满分 39%, 4242 个 trial 中位数 used 17 / looks 15)。外观 = 基色(1/20 档)+金属度+粗糙度
# (1/4 档), 贴图/节点驱动的基色各算一种。没挂到物体上的材质、只改名不改外观的复制材质不再加分。
MAT2 = os.environ.get("SCORE_MAT2") == "1"


def mat_used_looks(mats):
    sm = mats.get("slot_map") or {}
    used = {n for v in sm.values() for n in v}
    det = {d.get("name"): d for d in mats.get("detail", [])}
    looks = set()
    for n in used:
        d = det.get(n)
        if d is None:
            continue
        c = d.get("color")
        if not isinstance(c, list) or any(isinstance(x, str) for x in c):
            looks.add(("tex", n))
            continue
        rough = d.get("roughness")
        looks.add((tuple(round(float(x) * 20) for x in c), round(float(d.get("metallic") or 0) * 4),
                   round(float(0.5 if rough is None else rough) * 4)))
    return len(used), len(looks)
# 2026-11-23 名字匹配修正 (SCORE_NAMES2=1 启用; 不设则逐位保持旧口径):
# 旧口径只看 mesh.per_obj(面数前 40 的 mesh), 几百个物体的场景里大量真部件、相机、灯、文字、曲线
# 都进不了匹配 (q00051 有 1469 个物体, 相机存在却判 camera_obj=0); 且 "Coupé" 匹配不上 coupe。
# 新口径: 全部未隐藏渲染的物体都参与, 名字和模式都去重音(NFKD)再小写。
#   出现类检查(names_match 等)用全部物体, 含 EMPTY/ARMATURE(常作部件分组名);
#   计数类检查(names_count_ge)不数 EMPTY/ARMATURE, 免得"分组空物体 + 子 mesh"同一部件数两次。
# 名单来源: audit.scene.obj_index(新 audit) -> 退回 facts.objects.list(上限 600) + scene 相机/灯。
NOCOUNT_TYPES = {"EMPTY", "ARMATURE"}
_COMB = re.compile(r"[\u0300-\u036f]")

def nrm(s):
    s = str(s)
    if NAMES2:
        s = _COMB.sub("", unicodedata.normalize("NFKD", s))
    return s.lower()

def names_sets(audit, facts=None):
    """返回 (obj_names, mat_names, obj_names_all) 均小写集合。obj名合并 per_obj+geonodes.obj+custom_props键。
    NAMES2 下 obj_names 另含全部可计数物体名, obj_names_all 再含 EMPTY/ARMATURE; 不开 NAMES2 时二者相同。"""
    obj, mat = set(), set()
    if not audit.get("ok"):
        return obj, mat, obj
    for o in audit.get("mesh", {}).get("per_obj", []):
        obj.add(nrm(o.get("name", "")))
    for g in audit.get("mods", {}).get("geonodes", []):
        obj.add(nrm(g.get("obj", "")))
    for k in audit.get("mods", {}).get("custom_props", {}):
        obj.add(nrm(k))
    for m in audit.get("materials", {}).get("names", []):
        mat.add(nrm(m))
    if not NAMES2:
        return obj, mat, obj
    sc = audit.get("scene", {})
    idx = sc.get("obj_index")
    if idx is None:
        idx = [[o.get("name", ""), o.get("type"), o.get("hide_render", False)]
               for o in ((facts or {}).get("objects") or {}).get("list", [])]
        idx += [[n, "CAMERA", False] for n in sc.get("cameras", [])]
        idx += [[n, "LIGHT", False] for n in sc.get("lights", [])]
    allo = set(obj)
    for name, typ, hr in idx:
        if hr:
            continue
        allo.add(nrm(name))
        if typ not in NOCOUNT_TYPES:
            obj.add(nrm(name))
    return obj, mat, allo

def any_match(pat, names, sem=None):
    rx = re.compile(nrm(pat) if NAMES2 else pat, re.I)
    if sem and sem.get(pat) and any(_SEMSUF.sub("", n) in sem[pat] for n in names):
        return True
    return any(rx.search(n) for n in names)

def count_match(pat, names, sem=None):
    rx = re.compile(nrm(pat) if NAMES2 else pat, re.I)
    ss = (sem or {}).get(pat) or set()
    return sum(1 for n in names if rx.search(n) or _SEMSUF.sub("", n) in ss)

def _prop_norm(s):
    return re.sub(r"[^a-z0-9]", "", str(s).lower())

def _prop_tokens(s):
    return [t for t in re.split(r"[^a-z0-9]+", str(s).lower()) if t]

def _prop_token_eq(a, b):
    if a == b:
        return True
    if len(a) >= 4 and len(b) >= 4 and (a.startswith(b) or b.startswith(a)):
        return True
    return False

def prop_present(req, found, aliases):
    """控制 req 是否以某种合理命名存在于 found(自定义属性名+几何节点输入名)。
    规则: 归一化等值, 或 req(或其别名)的全部 token 都能在某个 found 名里按 相等/前缀 找到。"""
    found_norms = [_prop_norm(x) for x in found]
    found_toks = [_prop_tokens(x) for x in found]
    for a in [req] + list(aliases.get(req, [])):
        an = _prop_norm(a)
        at = _prop_tokens(a)
        if not an:
            continue
        for fn, ft in zip(found_norms, found_toks):
            if an == fn:
                return True
            if at and all(any(_prop_token_eq(r, f) for f in ft) for r in at):
                return True
    return False

# 2026-11-25 名字语义兜底 (name_sem.py; SCORE_NAMESEM 指向 name_sem_<slug>.json 时启用):
# 正则没满足的名字条目由文本判官从场景名单里挑"名字本身就表示该部件"的物体/材质, 这里把它们(含 .001 副本)并入命中。
# 只加不减: 正则已命中的照旧, 判官给的名字只能来自场景名单。
_SEMSUF = re.compile(r"\.\d{3,}$")
NAMESEM_PATH = os.environ.get("SCORE_NAMESEM")
NAMESEM = (json.load(open(NAMESEM_PATH, encoding="utf-8")).get("cases", {})
           if NAMESEM_PATH and os.path.exists(NAMESEM_PATH) else None)

def namesem_sets(qid):
    c = (NAMESEM or {}).get(qid) or {}
    return ({p: {nrm(n) for n in v} for p, v in (c.get("obj") or {}).items()},
            {p: {nrm(n) for n in v} for p, v in (c.get("mat") or {}).items()})

# 2026-10-20 骨架绑定修正 (SCORE_RIGFIX=1 启用, V3 打分默认开; 不设则逐位保持旧口径):
# audit_blend.rig_stats 只把"挂 ARMATURE 修改器"的 mesh 算蒙皮; 骨骼父级(parent_type=BONE, 刚性手办常见做法)
# 的 mesh 随骨骼一起动, 却被数成 0 个蒙皮 -> rig_quality 吃 ×0.3 "摆设骨架"惩罚。
# 这里用 inspect_blend 的 facts.armatures 补数: 蒙皮数 = max(旧值, 修改器绑定 ∪ 骨骼父级绑定)。只上调不下调;
# 物体父级(只跟着骨架物体整体平移、不随骨骼动)不算, 否则往骨架下挂个静态 mesh 就能逃罚。
RIGFIX = os.environ.get("SCORE_RIGFIX") == "1"

def fix_rig(rig, facts):
    arms = {a.get("name"): a for a in (facts or {}).get("armatures") or []}
    det = []
    for d in rig.get("armature_detail", []):
        a = arms.get(d.get("name"))
        d = dict(d)
        if a is not None:
            bound = set(a.get("bound_by_modifier", [])) | set(a.get("bound_by_bone_parent", []))
            old = d.get("skinned_meshes", 0)
            d["skinned_meshes"] = max(old, len(bound))
            d["skinned_raised_from"] = old if d["skinned_meshes"] != old else None
        det.append(d)
    return dict(rig, armature_detail=det)

# 2026-10-20 骨架质量用上 inspect_blend 的实测事实 (SCORE_RIGQ=1 启用; 不设则 rig_quality 逐位不变):
#   - 权重覆盖: 修改器蒙皮的 mesh 平均顶点权重覆盖率 cov -> x(0.6+0.4*cov), 防"挂了修改器但权重是空的";
#   - 姿态形变实测: 转动最多 4 根可形变骨, 能带动被绑 mesh 的占比 m -> x(0.5+0.5*m), 直接验证"绑定有效";
#   - 命名: 非默认骨骼名占比 nd -> x(0.9+0.1*nd)。
# 三项都缺 facts 时因子为 1, 不惩罚(老产物没有这些分区)。
RIGQ = os.environ.get("SCORE_RIGQ") == "1"

def rig_facts_mult(facts):
    m, detail = 1.0, {}
    arms = (facts or {}).get("armatures") or []
    cov = [w.get("vert_coverage") or 0 for x in arms for w in (x.get("weights") or {}).values()]
    if cov:
        detail["weight_cov"] = round(sum(cov) / len(cov), 3)
        m *= 0.6 + 0.4 * detail["weight_cov"]
    rows = (facts or {}).get("rig_deform")
    if rows is not None:
        tested = sum(r.get("tested", 0) for r in rows); moved = sum(r.get("moved", 0) for r in rows)
        if tested:
            detail["deform_moved"] = "%d/%d" % (moved, tested)
            m *= 0.5 + 0.5 * moved / tested
    names = [n for x in arms for n in x.get("bone_names", [])]
    if names:
        nd = sum(1 for n in names if not re.match(r"^Bone(\.\d+)?$", n)) / len(names)
        detail["named_frac"] = round(nd, 3)
        m *= 0.9 + 0.1 * nd
    return round(m, 4), detail

def rig_quality(rig, need_eq=None, n=1):
    """骨架质量: 不只看'有没有', 还看骨骼数+是否蒙皮。
    need_eq 非空时要求骨架数恰好等于该值(单骨架约束)。"""
    na = rig.get("armatures", 0)
    if na < n:
        return 0.0
    det = rig.get("armature_detail", [])
    bones = max((d.get("bones", 0) for d in det), default=0)
    skinned = sum(d.get("skinned_meshes", 0) for d in det)
    q = clamp(bones / 15.0)                 # 人形骨架期望 ~15 骨
    if skinned < 1:
        q *= 0.3                            # 没蒙皮 ≈ 摆设骨架
    if rig.get("unskinned_children", 0) > 0:
        q *= 0.9                            # 有未蒙皮子物体, 轻罚
    if need_eq is not None and na != need_eq:
        q *= 0.6                            # 骨架数不符(如要求单骨架却多个)
    q *= rig.get("facts_mult", 1.0)
    return clamp(q)

# ===== 分级判定辅助(2026-10-14) =====
# 动机: VAR/PARAM 原 checker 停在"存在性"(有没有带 red/yellow 的材质名、有没有 custom
# property), 四家模型全拿 1.0; 在只剩单个能力标签的题上(q03579/q05610/q06996) L4_dyn
# 的 .1667 层内权重直接变成常数白送分。下面把"真做了"和"只改了名字"分开, 依赖
# audit_blend.py 新增的 materials.detail/slot_map 与 mods.prop_numeric/driver_detail/shape_keys。

def mat_variant_graded(args, mats):
    """VAR 分级 = 0.4 变体材质真的挂到对象槽位 + 0.6 变体之间外观真的不同。
    "变体材质名字在不在"由 L3_script 的 mat_names_match 负责, 本项不重复给命名计分,
    只把命名当准入门槛: 凑不出一对变体 → 0(没有变体可谈)。
    两种参数形态:
      patterns_all=[A,B] —— 两组命名变体(red vs yellow / dark vs silver), 比较组间颜色
      pattern=P, n=k     —— 同一部位 k 个变体(body_*), 比较彼此颜色
    返回 None 表示 audit 缺 detail/slot_map(老产物), 由 L4 层内重归一。
    """
    names = mats.get("names", []) or []
    detail = {d["name"]: d for d in (mats.get("detail") or [])}
    slot_map = mats.get("slot_map") or {}
    slot_used = set()
    for v in slot_map.values():
        slot_used.update(v)

    if "patterns_all" in args:
        groups = [[n for n in names if re.search(p, n, re.I)] for p in args["patterns_all"]]
        groups = [g for g in groups if g]
    else:
        hit = [n for n in names if re.search(args["pattern"], n, re.I)]
        if len(hit) < args["n"]:
            return 0.0
        groups = [[h] for h in hit]     # 不截断: 颜色差异取全部变体里的最大一对
    if len(groups) < 2:
        return 0.0                      # 只有一组/一个 → 不构成变体

    hits = [n for g in groups for n in g]
    # 挂槽位: 孤儿材质(没指派给任何对象)不算做了变体
    s_slot = (sum(1 for n in hits if n in slot_used) / len(hits)) if slot_map else None
    # 外观差异: 组间两两取最大通道差, >=0.15 记满
    s_col = None
    if detail:
        cols = []
        for g in groups:
            gc = [detail[n]["color"] for n in g
                  if isinstance(detail.get(n, {}).get("color"), list)]
            if gc:
                cols.append(gc)
        if len(cols) >= 2:
            best = 0.0
            for i in range(len(cols)):
                for j in range(i + 1, len(cols)):
                    for a in cols[i]:
                        for b in cols[j]:
                            best = max(best, max(abs(x - y) for x, y in zip(a, b)))
            s_col = clamp(best / 0.15)
        elif any(detail.get(n, {}).get("color") == "linked" for n in hits):
            s_col = 0.7      # 接了贴图/节点, 无法用单值比色, 不罚到底
        else:
            s_col = 0.0      # 只有一组取到颜色 → 谈不上"不同的变体"
    parts = [(0.4, s_slot), (0.6, s_col)]
    wsum = sum(w for w, v in parts if v is not None)
    if wsum == 0:
        return None
    return clamp(sum(w * v for w, v in parts if v is not None) / wsum)


def param_graded(mods):
    """PARAM 分级 = 0.5 旋钮数量够(数值属性+geonode输入+shape key, 期望>=3)
                  + 0.5 参数真的连到几何/外观(driver 引用了属性 / geonode 有暴露输入 / 有 shape key)。
    "有没有 geonodes"由 L3_script 的 geonodes_ge 负责, 本项不重复计分, 只当准入门槛:
    一个暴露机制都没有 → 0。原 param_exposed 就停在这个门槛上, 所以四家全 1.0。"""
    n_num = sum(len(v) for v in (mods.get("prop_numeric") or {}).values())
    real_gn = [g for g in (mods.get("geonodes") or [])
               if "smooth by angle" not in str(g.get("group", "")).lower()]
    n_gn_in = sum(len(g.get("inputs") or []) for g in real_gn)
    n_shp = sum(len(v) for v in (mods.get("shape_keys") or {}).values())
    ndrv = mods.get("driver_count", 0)

    if not (ndrv > 0 or mods.get("custom_props") or real_gn or n_shp):
        return 0.0
    s2 = clamp((n_num + n_gn_in + n_shp) / 3.0)
    # driver 变量引用 custom property 时 data_path 形如 ["ride_height"]
    linked = any('["' in v for d in (mods.get("driver_detail") or [])
                 for v in (d.get("vars") or []))
    s3 = 1.0 if (linked or n_gn_in > 0 or n_shp > 0) else (0.4 if ndrv > 0 else 0.0)
    return clamp(0.5 * s2 + 0.5 * s3)


def pose_actions_n(rig):
    """姿势动作数: 只认 fcurve 作用在 pose.bones 上、且骨骼真的离开静止姿态的 action。
    两道过滤各对应一种虚假计数:
      1) bpy.data.actions 里混着相机转台动作和材质/可见性动画, 直接数 action_count
         会把"给材质打关键帧"算成姿势(实测一家 31 个 action 里只有 2 个是真姿势);
      2) 有产物建了 3 个取名各异的 action, 102 条 pose.bones 通道全是静止值 ——
         是三个空壳而非三个姿势。pose_nonrest_count 把它们排除。
    老 audit 缺字段时逐级回退。"""
    for k in ("pose_nonrest_count", "pose_action_count"):
        n = rig.get(k)
        if n is not None:
            return n
    return rig.get("action_count", 0)


# ===== checkers: 返回 0~1, 或 None 表示该项数据缺失(触发重归一化) =====
def run_check(checker, args, ctx):
    if checker in FACTS_CHECKERS:                 # 基于 facts.json 的新检查器(旧 rubric 不引用, 旧分不变)
        return FACTS_CHECKERS[checker](ctx.get("facts") or {}, args) if ctx.get("facts") else None
    # alln 有意并入材质名: 部件常以多材质区域建在合并网格上(物体通用名 + helmet_red 之类材质),
    # 材质名仍是"该部件几何存在"的合法代理。2026-12-07 借道审计(dev/names_sep): 660 条受影响材质名
    # 全部已绑定到真实网格(unused 恒空), 拆成仅物体名会让 154 题 643 条合法部件判 0, 故不做拆分。
    au = ctx["audit"]; obj = ctx["obj"]; mat = ctx["mat"]; alln = ctx.get("obj_all", obj) | mat
    so, sm = ctx.get("sem_obj"), ctx.get("sem_mat")
    rig = au.get("rig", {}); phys = au.get("physics", {}); anim = au.get("anim", {})
    if RIGFIX and ctx.get("facts"):
        rig = fix_rig(rig, ctx["facts"])
        if RIGQ:
            fm, fd = rig_facts_mult(ctx["facts"])
            rig = dict(rig, facts_mult=fm, facts_mult_detail=fd)
    mods = au.get("mods", {}); scene = au.get("scene", {}); mats = au.get("materials", {})
    if checker == "names_match":
        pats = args["patterns_all"]
        recall = sum(1 for p in pats if any_match(p, alln, so)) / len(pats)
        return recall ** 1.6          # 缺件惩罚: 召回加陡, 缺一类明显扣分
    if checker == "names_count_ge":
        n = count_match(args["pattern"], obj, so)
        if NAMES2:
            # 11-25: 部件常按"分组空物体(Watchtower · East) + 子 mesh(按材质/零件命名)"组织, 只数 mesh 会把整组漏掉。
            # 取 mesh 计数与分组计数中较大的一个, 同一部件不会两边各数一次。
            n = max(n, count_match(args["pattern"], ctx.get("obj_all", obj) - obj, so))
        return clamp(n / args["n"]) ** 1.3
    if checker == "mats_ge":
        return clamp(mats.get("count", 0) / args["n"])
    if checker == "mat_slots_ge":
        return clamp(mats.get("max_slots", 0) / args["n"])
    if checker == "mat_names_match":
        pats = args["patterns_all"]
        recall = sum(1 for p in pats if any_match(p, mat, sm)) / len(pats)
        return recall ** 1.4
    if checker == "mat_names_count_ge":
        return clamp(count_match(args["pattern"], mat, sm) / args["n"])
    if checker == "armature_ge":
        return rig_quality(rig, need_eq=None, n=args["n"])
    if checker == "armature_eq":
        return rig_quality(rig, need_eq=args["n"], n=1)
    if checker == "action_ge":
        return clamp(rig.get("action_count", 0) / args["n"]) ** 1.3
    if checker == "has_custom_prop":
        cp = mods.get("custom_props", {})
        found = []
        for props in cp.values():
            found.extend(props)
        for g in mods.get("geonodes", []):          # 几何节点暴露的输入名也算“可调控制”
            found.extend(g.get("inputs") or [])
        sem = ctx.get("prop_sem") or {}
        want = args["props"]
        hit = sum(1 for p in want if prop_present(p, found, PROP_ALIASES) or sem.get(p))
        return hit / len(want)
    if checker == "has_text_obj":
        return 1.0 if any_match(r"text|card|placard|label|sign|plaque", alln) else 0.0
    if checker == "collections_ge":
        return clamp(len(scene.get("collections", [])) / args["n"])
    if checker == "has_lights_ge":
        return 1.0 if len(scene.get("lights", [])) >= args["n"] else 0.0
    if checker == "anim_ge":
        n = args["n"]
        keys = sum(d.get("keys", 0) for d in anim.get("detail", []))
        ao = anim.get("animated_objs", 0)
        cam = anim.get("camera_animated")
        acts = rig.get("action_count", 0)
        if keys >= 40 or (cam and ao > 0):
            return 1.0                      # 有实打实的关键帧动画
        if keys >= 10 or ao >= n or cam:
            return 0.5                      # 有动画迹象但偏弱
        if acts >= 1:
            return 0.3                      # 仅存在 action, 未必真动
        return 0.0
    if checker == "geonodes_ge":
        real = [g for g in mods.get("geonodes", []) if "smooth by angle" not in str(g.get("group", "")).lower()]
        return 1.0 if len(real) >= args["n"] else (0.4 if mods.get("modifier_types", {}).get("NODES", 0) > 0 else 0.0)
    if checker == "param_exposed":
        has = mods.get("driver_count", 0) > 0 or bool(mods.get("custom_props"))
        real = [g for g in mods.get("geonodes", []) if "smooth by angle" not in str(g.get("group", "")).lower()]
        return 1.0 if (has or real) else 0.0
    if checker == "wind_anim":
        ok = bool(phys.get("force_fields")) or anim.get("animated_objs", 0) > 0 or anim.get("camera_animated")
        return 1.0 if ok else 0.0
    if checker == "rb_world":
        return 1.0 if phys.get("has_rigidbody_world") else 0.0
    if checker == "rb_ge":
        return clamp(phys.get("rb_objects", 0) / args["n"])
    if checker == "rb_world_and_ge":
        return 1.0 if (phys.get("has_rigidbody_world") and phys.get("rb_objects", 0) >= args["n"]) else 0.0
    if checker == "rig_poses":
        ma = args["min_actions"]
        if rig.get("armatures", 0) < 1:
            return 0.0
        pose = clamp(pose_actions_n(rig) / ma)
        rq = rig_quality(rig, need_eq=None, n=1)
        # 姿势差异度: 复制同一个姿势 N 份不算 N 个姿势。用"最接近的一对姿势之间的最大通道
        # 位移"(pose_div_mag), >=0.1(约 5.7° 或 0.1 个单位)记满。不用"通道变动比例", 因为
        # 给全部骨头打帧的产物会被未变动的通道稀释, 等于惩罚打帧打得全。
        mag = rig.get("pose_div_mag")
        dv = 1.0 if mag is None else clamp(mag / 0.1)
        return clamp(pose * (0.4 + 0.6 * rq) * (0.5 + 0.5 * dv))
    if checker == "pose_action_ge":
        return clamp(pose_actions_n(rig) / args["n"]) ** 1.3
    if checker == "mat_variant_graded":
        return mat_variant_graded(args, mats)
    if checker == "param_graded":
        return param_graded(mods)
    if checker in ("mat_variant", "mat_variant_names"):
        if checker == "mat_variant":
            return 1.0 if count_match(args["pattern"], mat, sm) >= args["n"] else clamp(count_match(args["pattern"], mat, sm) / args["n"])
        pats = args["patterns_all"]
        return sum(1 for p in pats if any_match(p, mat, sm)) / len(pats)
    if checker == "scene_usable":
        rp = args["recall_patterns"]
        recall = (sum(1 for p in rp if any_match(p, alln, so)) / len(rp)) ** 1.6
        cam = len(scene.get("cameras", [])) > 0
        lit = len(scene.get("lights", [])) > 0
        return 0.5 * recall + 0.5 * (1.0 if (cam and lit) else 0.3)
    return None

def minmax_norm(v, lo, hi):
    if v is None or hi <= lo: return None
    return clamp((v - lo) / (hi - lo))

# 2026-11-17 V3.1.7 动画穿模 (anim_clip_check.py): 设了 SCORE_ACLIP 时, 穿模乘数取 静态穿模 与 动画穿模(采样帧上新增的穿插,
# VLM 看近景定级, 同一套档位) 中更重的一级。动画 probe 量不了 = n/a 不罚; 设了但该题缺判/判官失败 = 缺失(main 硬失败)。
ACLIP_PATH = os.environ.get("SCORE_ACLIP")
ACLIP = (json.load(open(ACLIP_PATH, encoding="utf-8")) if os.path.exists(ACLIP_PATH) else {}) if ACLIP_PATH else None
ACLIP_ORDER = ["none", "minor", "moderate", "severe"]
# 2026-11-23 V3.1.7 手部钻进钻出 (hand_check.py, 确定性): 设了 SCORE_HAND 时并入穿模乘数, 并替换 rubric 里 rule=hand_clip 的条目
HAND_PATH = os.environ.get("SCORE_HAND")
HAND = (json.load(open(HAND_PATH, encoding="utf-8")) if os.path.exists(HAND_PATH) else {}) if HAND_PATH else None
# 2026-11-24 V3.1.8-dev 成片局部变暗 (dip_check.py: 确定性候选 + VLM 确认): 设了 SCORE_DIP 时, glitch 把可用性降到至少 flawed。
# ok / n/a(probe 失败) 不动; 设了但该题缺判 / 判官全票失败 = 缺失(main 硬失败)。
# 2026-11-25 V3.1.8-dev 夹爪作业姿态 (grip_check.py, 确定性): 设了 SCORE_GRIP 时, oblique 把夹爪朝向条目判 0, 其余沿用 VLM
GRIP_PATH = os.environ.get("SCORE_GRIP")
GRIP = (json.load(open(GRIP_PATH, encoding="utf-8")) if os.path.exists(GRIP_PATH) else {}) if GRIP_PATH else None
# 2026-11-25 V3.1.8-dev 单层纸片件 (thin_check.py, 确定性): 设了 SCORE_THIN 时, paper 把部件厚度条目(图像端/动画端)判 0
THIN_PATH = os.environ.get("SCORE_THIN")
THIN = (json.load(open(THIN_PATH, encoding="utf-8")) if os.path.exists(THIN_PATH) else {}) if THIN_PATH else None
THIN_ZERO = {}
DIP_PATH = os.environ.get("SCORE_DIP")
DIP = (json.load(open(DIP_PATH, encoding="utf-8")) if os.path.exists(DIP_PATH) else {}) if DIP_PATH else None
# 2026-11-25 V3.1.8-dev 蒙皮/形态键撕扯 (skin_check.py, 确定性): strong -> 可用性至少 flawed; mild/none/n/a 不动
POSE_PATH = os.environ.get("SCORE_POSE")
POSE = (json.load(open(POSE_PATH, encoding="utf-8")) if os.path.exists(POSE_PATH) else {}) if POSE_PATH else None
# 2026-11-26 V3.1.8-dev 布件戳穿上方的顶 (cloth_check.py: 确定性候选 + VLM 定级): 设了 SCORE_CLOTH 时与静态/动画/手部穿模取更重的一级
CLOTH_PATH = os.environ.get("SCORE_CLOTH")
CLOTH = (json.load(open(CLOTH_PATH, encoding="utf-8")) if os.path.exists(CLOTH_PATH) else {}) if CLOTH_PATH else None
# 2026-11-26 V3.1.8-dev 动作完成度 (act_check.py: 稠密运动时间表 + VLM 逐动作 done/partial/absent): 独立乘法因子
ACT_PATH = os.environ.get("SCORE_ACT")
ACT = (json.load(open(ACT_PATH, encoding="utf-8")) if os.path.exists(ACT_PATH) else {}) if ACT_PATH else None
# 2026-11-26 V3.1.8-dev 成片高频闪烁 (flick_check.py: 逐帧扫交付 mp4 + VLM 区分缺陷/正常现象): 与 zfight 取较重的一个
FLICK_PATH = os.environ.get("SCORE_FLICK")
FLICK = (json.load(open(FLICK_PATH, encoding="utf-8")) if os.path.exists(FLICK_PATH) else {}) if FLICK_PATH else None
DETACH_PATH = os.environ.get("SCORE_DETACH")
DETACH = (json.load(open(DETACH_PATH, encoding="utf-8")) if os.path.exists(DETACH_PATH) else {}) if DETACH_PATH else None
SKIN_PATH = os.environ.get("SCORE_SKIN")
SKIN = (json.load(open(SKIN_PATH, encoding="utf-8")) if os.path.exists(SKIN_PATH) else {}) if SKIN_PATH else None


def compute_clip(qid, cdir, cv):
    """穿模惩罚因子: 几何端 clip.json 给候选穿插证据, 图像端 clip_verdicts 裁定严重度。
    factor 乘到总分(独立于分层, 不被稀释)。"""
    geo = {}
    cp = os.path.join(cdir, "clip.json") if cdir else None
    if cp and os.path.exists(cp):
        try:
            geo = json.load(open(cp))
        except Exception:
            geo = {}
    v = (cv.get("cases", {}) or {}).get(qid, {})
    if "error" in v:
        # 穿模判官未能裁定(VLM 全票失败/没图)。以前 v.get("sev","none") 会把它读成
        # none → factor 1.0, 等于把判官故障当"无穿模"白送。这里显式标成缺判,
        # 由 score_case 记入 missing, main 据此硬失败。
        return {"sev": None, "factor": None, "error": v["error"],
                "geo_pair": "", "note": "", "clip_geo": geo.get("clip_geo"),
                "clip_scene": geo.get("clip_scene"),
                "worst_pairs": geo.get("worst_pairs", [])[:5]}
    sev = v.get("sev", "none")
    factor = v.get("factor", cv.get("levels", {}).get(sev, 1.0))
    out = {"sev": sev, "factor": factor,
           "geo_pair": v.get("geo_pair", ""), "note": v.get("note", ""),
           "clip_geo": geo.get("clip_geo"), "clip_scene": geo.get("clip_scene"),
           "worst_pairs": geo.get("worst_pairs", [])[:5]}
    if ACLIP is None:
        return cloth_merge(qid, hand_merge(qid, out))
    a = (ACLIP.get("cases") or {}).get(qid)
    if a is None or "error" in a:
        out.update(factor=None, sev=None, error="anim_clip: %s" % ((a or {}).get("error") or "no verdict"))
        return out
    out["static_sev"] = sev
    out["anim"] = {k: a.get(k) for k in ("sev", "factor", "votes", "note", "pairs", "probe_error")}
    if a.get("sev") in ACLIP_ORDER and a.get("factor") is not None and \
            ACLIP_ORDER.index(a["sev"]) > ACLIP_ORDER.index(sev if sev in ACLIP_ORDER else "none"):
        out["sev"], out["factor"] = a["sev"], min(factor, a["factor"])
    return cloth_merge(qid, hand_merge(qid, out))


def hand_merge(qid, out):
    """手部钻进钻出 (hand_check.py) 与已有穿模取更重的一级; probe 失败(n/a)不罚。"""
    if HAND is None or out.get("factor") is None:
        return out
    h = (HAND.get("cases") or {}).get(qid) or {}
    out["hand"] = {k: h.get(k) for k in ("sev", "factor", "parts", "reason", "probe_error")}
    cur = out["sev"] if out.get("sev") in ACLIP_ORDER else "none"
    # minor(1-3 个手部件)只让 rule=hand_clip 的条目记 0, 不再乘穿模乘数(用户 11-23 定); moderate 起两样都扣
    if h.get("sev") in ACLIP_ORDER and ACLIP_ORDER.index(h["sev"]) < ACLIP_ORDER.index("moderate"):
        return out
    if h.get("sev") in ACLIP_ORDER and h.get("factor") is not None and ACLIP_ORDER.index(h["sev"]) > ACLIP_ORDER.index(cur):
        out["sev"], out["factor"] = h["sev"], min(out["factor"], h["factor"])
    return out


def cloth_merge(qid, out):
    """布件戳穿上方的顶 (cloth_check.py) 与已有穿模取更重的一级; probe 失败(n/a)不罚; 设了但缺判 = 缺失。"""
    if CLOTH is None or out.get("factor") is None:
        return out
    c = (CLOTH.get("cases") or {}).get(qid)
    if c is None or "error" in c:
        out.update(factor=None, sev=None, error="cloth: %s" % ((c or {}).get("error") or "no verdict"))
        return out
    out["cloth"] = {k: c.get(k) for k in ("sev", "factor", "votes", "reason", "n_flagged", "probe_error")}
    cur = out["sev"] if out.get("sev") in ACLIP_ORDER else "none"
    if c.get("sev") in ACLIP_ORDER and c.get("factor") is not None and ACLIP_ORDER.index(c["sev"]) > ACLIP_ORDER.index(cur):
        out["sev"], out["factor"] = c["sev"], min(out["factor"], c["factor"])
    return out


# 共面/重复面(z-fighting)惩罚(V3.1.4): 几何端 clip.json["zfight"] 的确定性定级, 独立乘法因子。
# 同朝向重合面在动画里随帧闪烁、静帧里也会出现斑纹; 现有 L1/L2 与穿模判官都不覆盖这类缺陷。
# 力度刻意比穿模轻(不经 VLM 复核, 只按几何覆盖率)。clip.json 里没有 zfight 字段(旧产物)= n/a, 不罚。
ZF_LEVELS = {"none": 1.0, "minor": 0.98, "moderate": 0.94, "severe": 0.88}

# 视频一致性(V3.1.6): video_check.py 判定交付的 mp4 是否为该 .blend 场景的这段动画, 独立乘法因子。
# consistent 1.0 / partial 0.95 / inconsistent 0.85(没有/打不开/<1秒/全程静止也按 inconsistent)。
# 未设 SCORE_VV(旧口径) = n/a, 不罚; 设了但该题缺判 = 缺失(main 硬失败, 不出分)。
VV_PATH = os.environ.get("SCORE_VV")
VV_LEVELS = {"consistent": 1.0, "partial": 0.95, "inconsistent": 0.85}

def compute_video(qid, vv, cdir=None):
    if vv is None:
        return {"sev": "n/a", "factor": 1.0}
    c = (vv.get("cases") or {}).get(qid) or {}
    sev = c.get("sev")
    if sev not in VV_LEVELS:
        return {"sev": None, "factor": None, "error": c.get("error", "no video verdict")}
    r = {"sev": sev, "factor": VV_LEVELS[sev], "chosen": c.get("chosen"), "reason": c.get("reason", "")}
    cov = video_cover(c, cdir) if SCORE_VCOVER else None
    if cov is not None:
        r["cover"] = cov
        if cov["ratio"] < VCOVER_MIN and sev == "consistent":
            r.update(sev="partial", factor=VV_LEVELS["partial"], by_cover=True,
                     reason="交付视频合计 %.1f 秒只覆盖动画实际运动区间 %d 帧的 %.0f%%, 题面要求的动作没有完整呈现"
                            % (cov["sec"], cov["span"], 100 * cov["ratio"]))
    return r


# 11-26: 视频覆盖率. 动画层 24 帧采样的相邻帧画面变化 > 最大值 15% 的首尾之间 = 实际运动区间;
# 能用(非 inconsistent)的 mp4 时长合计 x 场景 fps < 区间 50% -> 视频一致性封顶 partial (只看确定性数据, 不调判官)
SCORE_VCOVER = os.environ.get("SCORE_VCOVER") == "1"
VCOVER_MIN = 0.5


def video_cover(c, cdir):
    try:
        a = json.load(open(os.path.join(cdir, "anim.json")))
    except Exception:
        return None
    st, sf = (a.get("metrics") or {}).get("step_series") or [], a.get("sample_frames") or []
    if not a.get("objects_moving") or len(sf) < 2 or len(st) != len(sf) - 1 or max(st or [0]) <= 0:
        return None
    act = [i for i, x in enumerate(st) if x > 0.15 * max(st)]
    span = sf[act[-1] + 1] - sf[act[0]] + 1
    d = sum(v.get("duration") or 0 for v in c.get("videos") or [] if v.get("level") != "inconsistent")   # 分段交付(hop.mp4 + wave.mp4)合计
    if span <= 0 or d <= 0:
        return None
    return {"sec": round(d, 2), "span": span, "ratio": round(d * (a.get("fps") or 24) / span, 3)}

# 画质乘数(V3.1.7): video_quality.py 对交付 mp4 的确定性分辨率/渲染颗粒定级, 独立乘法因子。
# none 1.0 / mild 0.98 / severe 0.95; 没有可用 mp4 = n/a 1.0(已由视频一致性处罚)。
# 未设 SCORE_VQ(旧口径) = n/a, 不罚; 设了但该题缺判 = 缺失(main 硬失败, 不出分)。
VQ_PATH = os.environ.get("SCORE_VQ")
VQ_LEVELS = {"none": 1.0, "mild": 0.98, "severe": 0.95, "n/a": 1.0}

def compute_vquality(qid, vq):
    if vq is None:
        return {"sev": "n/a", "factor": 1.0, "note": "SCORE_VQ 未设"}
    c = (vq.get("cases") or {}).get(qid) or {}
    sev = c.get("sev")
    if sev not in VQ_LEVELS:
        return {"sev": None, "factor": None, "error": c.get("error", "no video-quality verdict")}
    return {"sev": sev, "factor": VQ_LEVELS[sev], "file": c.get("file"), "grain_sev": c.get("grain_sev"),
            "res_sev": c.get("res_sev"), "metrics": c.get("metrics"), "reason": c.get("reason", "")}
ANIM_MOVED = {"anim_ge", "wind_anim"}

def compute_zfight(cdir):
    zf = {}
    cp = os.path.join(cdir, "clip.json") if cdir else None
    if cp and os.path.exists(cp):
        try:
            zf = (json.load(open(cp)) or {}).get("zfight") or {}
        except Exception:
            zf = {}
    sev = zf.get("sev")
    if sev not in ZF_LEVELS:
        return {"sev": "n/a", "factor": 1.0, "cov": None}
    return {"sev": sev, "factor": ZF_LEVELS[sev], "cov": zf.get("cov"),
            "worst_pairs": zf.get("worst_pairs", [])[:3], "dup_objs": zf.get("dup_objs", [])[:3]}


# 可用性惩罚: 独立 VLM 判官(usability_judge.py)从"普通用户能否直接用"的角度给整件产物定级
# usable/flawed/broken, 映射乘法因子, 独立乘到总分。
# 动机: 分层几何平均里 L3_script(场景图部件存在性)/L4(材质/组织)对几何是否可用不敏感,
# 一个"干净但完全不像主体的畸形团块"或"碎裂多边形"仍能借这些层拿五六十分; 本因子专治这类。
# 与穿模惩罚同机制(不被分层稀释), 两者相乘: total = geo_mean × clip × usability。
#
# 2026-10-15: 因子从 1/.6/.25 软化为 1/.85/.6。原值下这个三档乘数支配了整张榜单
# (raw 区分度 1.19 倍, 乘完变 1.73 倍, 名次全由它定)。现在"破形"已由 L2_integrity
# 在分层分里按连续分计价, 本因子只保留"交付可用性"这层额外语义, 不再重复计价。
_USA_LEVELS = {"usable": 1.0, "flawed": 0.85, "broken": 0.6}

def compute_usability(qid, uv):
    """uv=None: 本次打分未接入可用性判官(SCORE_UV 未给, 如 eval_pipeline 第一趟打分,
    可用性判官还没跑) —— 显式记成 n/a 且不惩罚, 由后续带 SCORE_UV 的重打分覆盖。

    uv 给了但缺这题的 entry: **不再**默认 usable/1.0。那是白送一整档
    (flawed→usable 相当于 ×1.667), 判官掉一题就能把分抬上去, 且退出码照样 0。
    现在返回 factor=None 当缺判哨兵, 由 score_case 记入 missing, main 据此硬失败。"""
    if uv is None:
        return {"usability": "n/a", "factor": 1.0, "subject": "", "reason": "",
                "note": "本次打分未接入可用性判官(SCORE_UV 未设)"}
    v = (uv.get("cases", {}) or {}).get(qid)
    if not v or not v.get("usability"):
        return {"usability": None, "factor": None, "subject": "", "reason": "",
                "error": "usability verdict 缺失"}
    lv = v["usability"]
    # 因子一律由本文件的 _USA_LEVELS 定, **不读** verdict 里的 factor 字段。
    # 判官的职责只是定档(usable/flawed/broken), 档位→乘数是打分口径, 归打分器。
    # 2026-10-15 踩过: 软化 _USA_LEVELS 后重打分, 分毫未变 —— 因为这里优先用了
    # usability_judge 写进 verdict 的旧因子(1/.6/.25), 改口径等于没改。
    factor = _USA_LEVELS.get(lv)
    if factor is None:
        return {"usability": lv, "factor": None, "subject": "", "reason": "",
                "error": "未知可用性档位 %r(不在 _USA_LEVELS)" % lv}
    return {"usability": lv, "factor": factor,
            "subject": v.get("subject", ""), "reason": v.get("reason", "")}



# V3.1.7 骨骼几何的朝向/步态(gait.py, 经 anim_judge 写进 verdict 的 v317.gait): 只封 L7 维度时总分只动 ~0.006,
# 所以 strong 结论再乘总分。头反/倒着走(head 或 facing)×0.80, 步态怪(gait)×0.90, 取最重的一条。
# 189 校准 case 模拟: spearman 不变 0.983, item 84.9%→85.7%, 人工票 4 条改对 0 条改错。只对要求运动的题生效。
GAIT_MULT = (("head", float(os.environ.get("SCORE_GAIT_WEIRD", .80))),
             ("facing", float(os.environ.get("SCORE_GAIT_WEIRD", .80))),
             ("gait", float(os.environ.get("SCORE_GAIT_GAIT", .90))))


def compute_gait(av, qid):
    ac = (av or {}).get("cases", {}).get(qid) or {}
    g = (ac.get("v317") or {}).get("gait") or {}
    if not ac.get("required"):
        return {"factor": 1.0, "hits": []}
    hits = [k for k, _ in GAIT_MULT if g.get(k) == "strong"]
    f = min([m for k, m in GAIT_MULT if k in hits] or [1.0])
    return {"factor": f, "hits": hits}


def l1_hygiene(row):
    """网格卫生: 只罚真实几何破损。
    真非流形(>2面共边)/线框边/退化面/游离顶点, 各自用正确分母(边/面/点)。
    开放边界不计入 —— 它是建模形态(片状/未封口), 由 l1_closure 单独衡量。"""
    E = row.get("E") or 1
    F = row.get("F") or 1
    V = row.get("V") or 1
    tnm = (row.get("tnm") or 0) / max(E, 1)
    wire = (row.get("wire") or 0) / max(E, 1)
    deg = (row.get("deg") or 0) / max(F, 1)
    loose = (row.get("loose") or 0) / max(V, 1)
    return clamp(1.0 - clamp(20.0 * tnm) - clamp(10.0 * wire)
                 - clamp(3.0 * deg) - clamp(1.5 * loose))

def l1_closure(row):
    """封闭度: 开放边界占边数比。片状部件(玻璃/贴纸/叶片)属正常, 故 25% 以内不罚;
    超过后线性扣到 60% 归零 —— 只惩罚'整体就是一堆未封口碎面片'的情形。"""
    E = row.get("E") or 0
    if not E:
        return None
    bndr = (row.get("bnd") or 0) / max(E, 1)
    return clamp(1.0 - max(0.0, bndr - 0.25) / 0.35)

def l1_topo(row, struct_recall):
    """绝对拓扑/几何合理性(无GT): 部件召回 × 几何完整度(自一致+面数充分+非流形)。
    几何崩坏(各视角不一致/面数过少/非流形多)会压低, 避免'做了但糊'拿满分。

    2026-10-14 已知缺陷(待定口径, 勿当成已修): geom 的三项里有两项是别处已计分的
    信号 —— selfcon 就是 L2_selfcon 的同一个 DINO 测量值(且在这里的权重 0.045 还高于
    它自己的 0.025), (1-nmr) 与 l1_hygiene 第一项是同一个式子; face_ok 是本项独占的,
    但 35/40 都踩在 1.0 上, 几乎没有区分度。实测 corr(L1_topo, L3_script)=0.54、
    corr(L1_topo, L2_selfcon)=0.45, 用 struct_recall×(0.5+0.5selfcon) 近似本项的
    相关性是 0.973 —— 这个权重 0.09 的分项实质是「L3部件召回 × L2自一致」的乘积。
    试过用 audit 里的独立量替换 selfcon/nmr(连通分量数、零面物体率、小面数物体率、
    最大体量占比、占位块嫌疑度、未蒙皮子物体), 与 VLM 美学/总分的相关性全在 ±0.27
    以内、多数约 0; 换上去之后 corr(L2_selfcon) 降到 -0.10 但 corr(L3_script) 升到
    0.65 且 25/40 打满 —— 把一种重复换成了更重的另一种。详见记忆 blender_eval_env.md。"""
    F = row.get("F") or 0
    face_ok = 1.0 if 1500 <= F <= 300000 else (0.5 if F > 0 else 0.0)
    dino = row.get("dino")
    selfcon = clamp(((dino if dino is not None else 0.6) - 0.6) / 0.25)
    nmr = clamp(20.0 * (row.get("nmr") or 0.0))
    geom = 0.5 * selfcon + 0.3 * face_ok + 0.2 * clamp(1.0 - nmr)
    return clamp(struct_recall * geom)

def l6_profile(dv):
    """按 verdict 文件声明的 dims 选 L6 口径: 无 dv -> 旧 5.3 口径; 4 维 -> V2; 含 intent -> 八维 V3。
    返回 (v3, active_w, 层权, DV键表, L6键列表, 项权重表)。"""
    if dv is None:
        aw = {k: v for k, v in W.items() if k not in L6_ALL}
        return False, aw, LW, {}, [], W
    if "intent" in (dv.get("dims") or []):
        Wl = dict(W); Wl.update(W_V3)
        aw = {k: v for k, v in Wl.items() if k not in L6_ALL or k in W_V3}
        return True, aw, LW_V3, DV_KEY_V3, list(W_V3), Wl
    aw = {k: v for k, v in W.items() if k not in L6_ALL or k in W_V2}
    return False, aw, LW_V2, DV_KEY, list(W_V2), W


CAMV = None


def score_case(qid, cdir, rub, iv, row, cal, cv, uv, dv=None, av=None, acv=None):
    au_p = os.path.join(cdir, "audit.json")
    audit = json.load(open(au_p)) if os.path.exists(au_p) else {"ok": False}
    ctx = {"audit": audit}
    fp = os.path.join(cdir, "facts.json")
    if os.path.exists(fp):
        ctx["facts"] = json.load(open(fp, encoding="utf-8"))
    ctx["obj"], ctx["mat"], ctx["obj_all"] = names_sets(audit, ctx.get("facts"))
    if NAMESEM is not None:
        ctx["sem_obj"], ctx["sem_mat"] = namesem_sets(qid)
    if PROPSEM is not None:
        ctx["prop_sem"] = (PROPSEM.get("cases") or {}).get(qid)
    rc = rub["cases"][qid]
    tags = rc.get("tags", [])
    res = {"qid": qid, "label": rc.get("label"), "tags": tags, "parts": {}, "na": [],
           "missing": []}
    v3, active_w, lw, dvkey, l6keys, Wl = l6_profile(dv)
    if av is not None:
        active_w = dict(active_w, **W_L7)
        lw = dict(lw, L7=LW_L7)
        Wl = dict(Wl, **W_L7)

    # ---- L0 门禁 ----
    gate_openable = audit.get("ok", False) and row.get("gate", "").startswith("PASS")
    # 面数: 原始网格与求值后(几何节点/实例)取大; 有体积内容(体积对象或体积材质)时不卡面数 (11-12)
    valid_asset = (gate_faces(audit) > 50 or has_volume(audit)) and (audit.get("mesh", {}).get("nan_verts", 0) == 0)
    gate = 1 if (gate_openable and valid_asset) else 0
    res["gate"] = gate
    res["gate_detail"] = {"openable": gate_openable, "valid_asset": valid_asset,
                          "note": row.get("gate")}
    if gate == 0:
        res["parts"] = {k: None for k in active_w}
        res["total"] = 0.0
        res["clip"] = None
        res["usability"] = None
        res["L5"] = {"turns": row.get("turns"), "calls": row.get("calls"),
                     "out_tok": row.get("out_tok"), "hrs": row.get("hrs")}
        return res

    # ---- L3 脚本端 (先算, 结构召回喂给L1拓扑) ----
    sc = rc.get("script_checks", [])
    sc_vals, struct_vals, sc_keys = [], [], []
    sc_detail = []
    for c in sc:
        v = run_check(c["checker"], c.get("args", {}), ctx)
        if v is None: continue
        sc_vals.append(v)
        sc_keys.append("s:" + c["id"])
        sc_detail.append({"id": c["id"], "desc": c["desc"], "v": round(v, 3)})
        if c["checker"] in ("names_match", "names_count_ge"):
            struct_vals.append(v)
    l3_script = wmean(sc_vals, sc_keys, qid) if sc_vals else 0.0
    struct_recall = sum(struct_vals) / len(struct_vals) if struct_vals else l3_script

    # ---- L3 图像端 ----
    ic = rc.get("image_checks", [])
    iv_checks = iv.get(qid, {}).get("checks", {})
    # 门禁已通过却没有图像端 verdict = 判官缺判, 不是"真判0"。以前这里静默算 0 且
    # L2_aes 变 N/A(实测 -0.077), 退出码照样 0。记入 missing, 由 main 硬失败。
    if qid not in iv:
        res["missing"].append("image verdict 缺失(L3_image/L2_aes/L2_integrity 会被静默当 0/N-A)")
    elif iv[qid].get("integrity") is None:
        # 旧版 image_verdicts 没有 integrity 字段 → 这条 case 会悄悄退回旧口径
        # (L2 少掉 42.5% 的权重并把它摊给 sim/selfcon/aes)。必须硬失败, 不能混口径。
        res["missing"].append("image verdict 缺 integrity 字段(请用新版 vlm_judge 重判)")
    if THIN is not None:
        tc = (THIN.get("cases") or {}).get(qid) or {}
        THIN_ZERO[qid] = {k for k, v in (tc.get("checks") or {}).items() if v == 0}
        tz = [c["id"] for c in ic if c["id"] in THIN_ZERO[qid]]
        if tz:
            iv_checks = dict(iv_checks, **{k: False for k in tz})
            res["thin_rule"] = {"ids": tz, "rule": tc.get("rule"), "reason": tc.get("reason"), "sheets": tc.get("sheets")}
    ic_vals = [1.0 if iv_checks.get(c["id"]) else 0.0 for c in ic] if ic else []
    l3_image = wmean(ic_vals, ["i:" + c["id"] for c in ic], qid) if ic_vals else 0.0

    # ---- L1 ----
    res["parts"]["L1_hygiene"] = l1_hygiene(row)
    res["parts"]["L1_closure"] = l1_closure(row)
    res["parts"]["L1_topo"] = l1_topo(row, struct_recall)

    # ---- L2 ----
    res["parts"]["L2_sim"] = minmax_norm(row.get("sig"), cal["sig_lo"], cal["sig_hi"])
    res["parts"]["L2_selfcon"] = minmax_norm(row.get("dino"), cal["dino_lo"], cal["dino_hi"])
    res["parts"]["L2_aes"] = iv.get(qid, {}).get("aesthetic")
    # 形态完整度: 图像判官连续分, 只评几何形体是否成立(破面/熔融/缺件/漂浮/穿插/比例崩坏),
    # 与 L2_aes(好不好看)相互独立。旧产物没有这个字段 → None, 层内归一会自动剔掉,
    # 但这意味着那条 case 回退到旧口径, 故 main 会要求 image verdict 带 integrity。
    res["parts"]["L2_integrity"] = iv.get(qid, {}).get("integrity")

    # ---- L3 ----
    res["parts"]["L3_script"] = l3_script
    res["parts"]["L3_image"] = l3_image

    # ---- L4 常驻 ----
    mats = audit.get("materials", {})
    if MAT2:
        used, nlooks = mat_used_looks(mats)
        res["parts"]["L4_mat"] = clamp(0.5 * clamp(used / 20) + 0.5 * clamp(nlooks / 12))
    else:
        res["parts"]["L4_mat"] = clamp(0.5 * clamp(mats.get("count", 0) / 10) + 0.5 * clamp(mats.get("max_slots", 0) / 6))
    scene = audit.get("scene", {}); modsd = audit.get("mods", {})
    org = 0.5 * clamp(len(scene.get("collections", [])) / 4) + \
          0.5 * (1.0 if (modsd.get("driver_count", 0) > 0 or modsd.get("custom_props")) else 0.3)
    res["parts"]["L4_org"] = clamp(org)
    if EDIT:
        es, ed = edit_score((ctx.get("facts") if ctx else None), scene, modsd)
        if es is not None:
            res["parts"]["L4_org"] = round(es, 4); res["edit_detail"] = ed

    # ---- L4 动态 (按激活tag均分 0.20) ----
    dyn = rc.get("dynamic", [])
    dyn_detail = []
    dvals, dkeys = [], []
    for c in dyn:
        if c["checker"] in ANIM_MOVED:
            continue            # V3.1.4: ANIM/wind_anim 不再在 L4_dyn 计分, 只作动画层(L7)的激活前提, 避免与 L7 重复计算
        v = run_check(c["checker"], c.get("args", {}), ctx)
        if v is None: continue
        dvals.append(v)
        dkeys.append("d:" + c["id"])
        dyn_detail.append({"id": c["id"], "desc": c["desc"], "v": round(v, 3)})
    res["parts"]["L4_dyn"] = wmean(dvals, dkeys, qid) if dvals else None

    # ---- L6 空间与呈现 (四维判官; 不适用的维度=None -> 层内 N/A 重归一) ----
    dv_detail = None
    if dv is not None:
        dc = dv.get("cases", {}).get(qid)
        if dc is None:
            res["missing"].append("四维判官 verdict 缺失(L6 会被静默当 N/A, 等于白送)")
            for k in l6keys:
                res["parts"][k] = None
        else:
            dv_detail = {}
            for k, dk in dvkey.items():
                d = dc.get(dk)
                if d is None:
                    res["missing"].append("四维判官缺 %s 维度" % dk)
                    res["parts"][k] = None
                    continue
                res["parts"][k] = dim_score(d)
                dv_detail[dk] = {x: d.get(x) for x in ("applicable", "level", "defects", "votes", "reason")}
                dv_detail[dk]["score_used"] = res["parts"][k]

    # ---- L7 动画 (题面未要求运动 -> 全 None = 整层 N/A; 要求但判官缺 -> 硬失败) ----
    if av is not None:
        ac = av.get("cases", {}).get(qid)
        if ac is None:
            res["missing"].append("动画判官 verdict 缺失(L7 会被静默当 N/A, 等于白送)")
        for k, dk in AV_KEY.items():
            d = (ac or {}).get(dk) if (ac or {}).get("required") else None
            res["parts"][k] = dim_score(d) if d else None
        if acv is not None:
            # 逐条检查: 只对"该题要求运动 且 rubric 有 anim_checks"的题计入; 其余 N/A
            chk = rc.get("anim_checks") or []
            cc = acv.get("cases", {}).get(qid)
            res["parts"]["L7_checks"] = None
            if (ac or {}).get("required") and chk:
                if cc is None or not cc.get("required"):
                    res["missing"].append("动画逐条检查 verdict 缺失(L7_checks 会被静默当 N/A, 等于白送)")
                else:
                    lost = [c["id"] for c in chk if c["id"] not in cc.get("checks", {})]
                    if lost:
                        res["missing"].append("动画逐条检查缺 %s" % lost)
                    else:
                        rule = {}
                        if MECH is not None:
                            mc = (MECH.get("cases") or {}).get(qid)
                            if mc is None or mc.get("error"):
                                res["missing"].append("机制(车轮/旋转件)实测 verdict 缺失/失败: %s" % ((mc or {}).get("error") or "无")[:80])
                            else:
                                rule = {k: v for k, v in (mc.get("checks") or {}).items() if v is not None}
                                if mc.get("rule"):
                                    res["mech"] = {k: mc.get(k) for k in ("rule", "reason", "info")}
                        if GRIP is not None:
                            gc = (GRIP.get("cases") or {}).get(qid) or {}
                            gr = {k: v for k, v in (gc.get("checks") or {}).items() if v is not None and k not in rule}
                            if gr:
                                rule.update(gr)
                                res["grip_rule"] = {"ids": sorted(gr), "rule": gc.get("rule"), "reason": gc.get("reason"),
                                                    "info": gc.get("info")}
                        tz = {k: 0 for k in THIN_ZERO.get(qid, ()) if k not in rule}
                        if tz:
                            rule.update(tz)
                            res.setdefault("thin_rule", {"ids": [], "reason": ((THIN.get("cases") or {}).get(qid) or {}).get("reason")})
                            res["thin_rule"]["ids"] = sorted(set(res["thin_rule"]["ids"]) | set(tz))
                        if HAND is not None:
                            hc = (HAND.get("cases") or {}).get(qid) or {}
                            hr = {k: v for k, v in (hc.get("checks") or {}).items() if k not in rule}
                            if hr:
                                rule.update(hr)
                                res["hand_rule"] = {"ids": sorted(hr), "reason": hc.get("reason")}
                        light, lrs = {}, {}
                        if LIGHTV is not None:
                            lc = (LIGHTV.get("cases") or {}).get(qid)
                            if lc is None or lc.get("error"):
                                res["missing"].append("灯光条目 verdict 缺失/失败: %s" % ((lc or {}).get("error") or "无")[:80])
                            else:
                                light = {k: v for k, v in (lc.get("checks") or {}).items() if k not in rule}
                                lrs = lc.get("check_reasons") or {}
                        val = {c["id"]: rule.get(c["id"], light.get(c["id"], cc["checks"][c["id"]])) for c in chk}
                        src = {i: "rule" if i in rule else "light" if i in light else "vlm" for i in val}
                        cv_ = [float(val[c["id"]]) for c in chk]
                        res["parts"]["L7_checks"] = wmean(cv_, ["a:" + c["id"] for c in chk], qid)
                        res["L7_checks_detail"] = [
                            {"id": c["id"], "kind": c.get("kind"), "window": c.get("window"), "v": val[c["id"]],
                             "src": src[c["id"]],
                             "vlm_v": cc["checks"][c["id"]] if src[c["id"]] != "vlm" else None,
                             "votes": (cc.get("check_votes") or {}).get(c["id"]),
                             "reason": (res["hand_rule"]["reason"] if c["id"] in (res.get("hand_rule") or {}).get("ids", [])
                                        else res["grip_rule"]["reason"] if c["id"] in (res.get("grip_rule") or {}).get("ids", [])
                                        else res["mech"]["reason"]) if src[c["id"]] == "rule" else
                             lrs.get(c["id"]) if src[c["id"]] == "light" else
                             (cc.get("check_reasons") or {}).get(c["id"])} for c in chk]

    if av is not None and CAMV:
        cm = CAMV.get("cases", {}).get(qid)
        res["parts"]["L7_camera"] = None
        if (ac or {}).get("required"):
            if cm is None:
                res["missing"].append("画面质量/运镜 verdict 缺失(L7_camera 会被静默当 N/A, 等于白送)")
            elif cm.get("error"):
                res["missing"].append("画面质量/运镜判官失败: %s" % cm["error"][:80])
            elif cm.get("camera"):
                res["parts"]["L7_camera"] = dim_score(cm["camera"])
                cv_ = cm["camera"].get("craft_votes")
                if cv_ and res["parts"]["L7_camera"] is not None:
                    # 11-25 镜头设计(craft 0-2, cam_judge): 有目的的切镜/跟拍/推近是加分项(astra q06129/q01311 自己切机位)。
                    # 旧 verdict 没有 craft 时口径不变; 有 craft 时 L7_camera = .75×画面质量 + .25×镜头设计
                    res["parts"]["L7_camera"] = round((1 - W_CRAFT) * res["parts"]["L7_camera"]
                                                      + W_CRAFT * sum(cv_) / len(cv_) / 2, 4)
                res["L7_camera_detail"] = {x: cm["camera"].get(x) for x in ("level", "votes", "defects", "reason")}

    # ---- 层内加权算术(含N/A重归一) → 层间加权几何平均(软木桶) ----
    LAYER_MAP = {"L1": ["L1_hygiene", "L1_closure", "L1_topo"],
                 "L2": ["L2_sim", "L2_selfcon", "L2_aes", "L2_integrity"],
                 "L3": ["L3_script", "L3_image"],
                 "L4": ["L4_mat", "L4_org", "L4_dyn"]}
    if dv is not None:
        LAYER_MAP["L6"] = l6keys
    if av is not None:
        LAYER_MAP["L7"] = list(W_L7)
    # L1 三项里两项(hygiene/closure)判别力弱, 故层权 .15→.12, 让给视觉/语义层。

    layer_scores = {}
    for lk, keys in LAYER_MAP.items():
        lnum, lden = 0.0, 0.0
        for k in keys:
            v = res["parts"].get(k)
            if v is None:
                if k not in res["na"]:
                    res["na"].append(k)
                continue
            lnum += Wl[k] * v; lden += Wl[k]
        layer_scores[lk] = round(lnum / lden, 4) if lden > 0 else None
    # 层间几何平均: 任一层偏低会显著拉低总分(木桶效应); floor 0.05 防归零
    import math
    gnum, gden = 0.0, 0.0
    for lk, ls in layer_scores.items():
        if ls is None:
            continue
        gnum += lw[lk] * math.log(max(ls, 0.05)); gden += lw[lk]
    total = math.exp(gnum / gden) if gden > 0 else 0.0
    # ---- 穿模惩罚(独立乘法, 不被分层稀释) ----
    clip = compute_clip(qid, cdir, cv)
    # ---- 可用性惩罚(独立乘法, 不被分层稀释): usable1.0 / flawed0.6 / broken0.25 ----
    usa = compute_usability(qid, uv)
    # rubric 条目标了 "usability": "flawed"/"broken" 的, 最终判不通过就把可用性降到至少这一档
    # (q02762 赛道路面翘起/破碎 = 交付不可用, 用户 11-23 定归可用性扣分, 不另设乘数)
    _uo = list(_USA_LEVELS)
    for c in rc.get("anim_checks") or []:
        lv = c.get("usability")
        d = next((x for x in res.get("L7_checks_detail") or [] if x["id"] == c["id"]), None)
        if lv in _USA_LEVELS and d is not None and not d["v"] and usa.get("usability") in _uo \
                and _uo.index(lv) > _uo.index(usa["usability"]):
            usa.update(judge_usability=usa["usability"], by_check=c["id"], usability=lv, factor=_USA_LEVELS[lv],
                       reason="检查项 %s 不通过: %s" % (c["id"], (d.get("reason") or "")[:200]))
    # 11-25: 规则实测确认的明显物理错误(车轮翻滚/反转/一侧反转)是一眼可见的坏动画, 可用性至少降到 flawed
    if (res.get("mech") or {}).get("rule") in MECH_FLAWED and usa.get("usability") in _uo \
            and _uo.index("flawed") > _uo.index(usa["usability"]):
        usa.update(judge_usability=usa["usability"], by_mech=res["mech"]["rule"], usability="flawed",
                   factor=_USA_LEVELS["flawed"], reason="车轮实测: %s" % (res["mech"].get("reason") or ""))
    if DIP is not None:
        dv = (DIP.get("cases") or {}).get(qid)
        if not dv or dv.get("error"):
            res["missing"].append("dip 判定缺失/失败(%s)" % ((dv or {}).get("error") or "无该题"))
        else:
            res["dip"] = {k: dv.get(k) for k in ("verdict", "votes", "note", "file", "n_hits", "probe_error")}
            if dv.get("verdict") == "glitch" and usa.get("usability") in _uo and _uo.index("flawed") > _uo.index(usa["usability"]):
                usa.update(judge_usability=usa["usability"], by_dip=True, usability="flawed", factor=_USA_LEVELS["flawed"],
                           reason="成片局部突然变暗又恢复: %s" % (dv.get("note") or "")[:200])
    if SKIN is not None:
        sv = (SKIN.get("cases") or {}).get(qid)
        if not sv:
            res["missing"].append("skin 判定缺失(无该题)")
        else:
            res["skin"] = {k: sv.get(k) for k in ("level", "reason", "meshes", "probe_error", "note")}
            if sv.get("level") == "strong" and usa.get("usability") in _uo and _uo.index("flawed") > _uo.index(usa["usability"]):
                usa.update(judge_usability=usa["usability"], by_skin=True, usability="flawed", factor=_USA_LEVELS["flawed"],
                           reason="蒙皮撕扯: %s" % (sv.get("reason") or "")[:200])
    if DETACH is not None:
        tv = (DETACH.get("cases") or {}).get(qid)
        if not tv or tv.get("error"):
            res["missing"].append("detach 判定缺失/失败(%s)" % ((tv or {}).get("error") or "无该题"))
        else:
            res["detach"] = {k: tv.get(k) for k in ("level", "reason", "cands", "n_cands", "probe_error", "note")}
            if tv.get("level") == "detached" and usa.get("usability") in _uo and _uo.index("flawed") > _uo.index(usa["usability"]):
                usa.update(judge_usability=usa["usability"], by_detach=True, usability="flawed", factor=_USA_LEVELS["flawed"],
                           reason="部件没跟随身体: %s" % (tv.get("reason") or "")[:200])
    if POSE is not None:
        pv = (POSE.get("cases") or {}).get(qid)
        if not pv or pv.get("error"):
            res["missing"].append("pose 判定缺失/失败(%s)" % ((pv or {}).get("error") or "无该题"))
        else:
            res["pose"] = {k: pv.get(k) for k in ("verdict", "votes", "note", "reason", "cands", "probe_error", "rule")}
            if pv.get("verdict") == "fault" and usa.get("usability") in _uo and _uo.index("flawed") > _uo.index(usa["usability"]):
                usa.update(judge_usability=usa["usability"], by_pose=True, usability="flawed", factor=_USA_LEVELS["flawed"],
                           reason="人形姿态错误: %s" % (pv.get("reason") or pv.get("note") or "")[:200])
    actf = {"sev": "n/a", "factor": 1.0}
    if ACT is not None:
        ac = (ACT.get("cases") or {}).get(qid)
        if not ac or ac.get("error"):
            actf = {"sev": None, "factor": None, "error": (ac or {}).get("error") or "无该题"}
        else:
            actf = {k: ac.get(k) for k in ("sev", "factor", "votes", "note", "actions", "truncated", "end_speed_ratio", "probe_error")}
    res["act"] = actf
    zfi = compute_zfight(cdir)
    flk = {"sev": "n/a", "factor": 1.0}
    if FLICK is not None:
        fc = (FLICK.get("cases") or {}).get(qid)
        if not fc or fc.get("error"):
            flk = {"sev": None, "factor": None, "error": (fc or {}).get("error") or "无该题"}
        else:
            flk = {k: fc.get(k) for k in ("sev", "factor", "area", "span_s", "note", "strips", "probe_error")}
            if (flk.get("factor") or 1.0) < zfi["factor"]:
                zfi = dict(zfi, geo_sev=zfi["sev"], geo_factor=zfi["factor"], sev=flk["sev"], factor=flk["factor"], by_flick=True)
    res["flick"] = flk
    vid = compute_video(qid, json.load(open(VV_PATH, encoding="utf-8")) if VV_PATH and os.path.exists(VV_PATH) else ({} if VV_PATH else None), cdir)
    vqu = compute_vquality(qid, json.load(open(VQ_PATH, encoding="utf-8")) if VQ_PATH and os.path.exists(VQ_PATH) else ({} if VQ_PATH else None))
    for nm, d in (("clip", clip), ("usability", usa), ("video", vid), ("vquality", vqu), ("act", actf), ("flick", flk)):
        if d.get("factor") is None:
            res["missing"].append("%s 判定缺失/失败(%s)" % (nm, d.get("error", "")))
    gai = compute_gait(av, qid)
    total_raw = total
    # 缺判时 factor 取 1.0 只为让这条 case 仍能算完并打印; res["missing"] 非空时
    # main 会硬失败且不写产物, 所以这个数不会进任何榜单。
    total = total * (clip["factor"] or 1.0) * (usa["factor"] or 1.0) * zfi["factor"] * (vid["factor"] or 1.0) \
        * gai["factor"] * (vqu["factor"] or 1.0) * (actf["factor"] or 1.0)
    res["vquality"] = vqu
    res["gait"] = gai
    res["clip"] = clip
    res["zfight"] = zfi
    res["video"] = vid
    res["usability"] = usa
    res["layer_scores"] = layer_scores
    res["total_raw"] = round(total_raw, 4)
    res["total"] = round(total, 4)
    res["weight_used"] = round(gden, 3)
    res["detail"] = {"script": sc_detail, "image": {c["id"]: iv_checks.get(c["id"]) for c in ic},
                     "image_reasons": iv.get(qid, {}).get("check_reasons", {}),
                     "dynamic": dyn_detail, "image_note": iv.get(qid, {}).get("note"),
                     "aesthetic_reason": iv.get(qid, {}).get("aesthetic_reason", ""),
                     "integrity_reason": iv.get(qid, {}).get("integrity_reason", "")}
    if dv_detail is not None:
        res["detail"]["dims"] = dv_detail
    res["L5"] = {"turns": row.get("turns"), "calls": row.get("calls"),
                 "out_tok": row.get("out_tok"), "hrs": row.get("hrs")}
    for k in res["parts"]:
        if res["parts"][k] is not None:
            res["parts"][k] = round(res["parts"][k], 4)
    return res

def main():
    dirs = load_case_dirs()
    summ = {r["case"]: r for r in json.load(open(os.path.join(ROOT, "eval_summary.json")))}
    rub = json.load(open(os.environ.get("SCORE_RUBRIC", os.path.join(ENV, "rubric.json"))))
    iv = json.load(open(IV_PATH))
    cvp = CV_PATH
    cv = json.load(open(cvp)) if os.path.exists(cvp) else {"cases": {}, "levels": {}}
    # SCORE_UV 未给 → uv=None, 本次打分显式不接可用性判官(不惩罚, 且在产物里标 n/a);
    # 给了就必须每道门禁通过的题都有 entry, 否则硬失败(见 compute_usability)。
    uv = json.load(open(UV_PATH)) if os.path.exists(UV_PATH) else None
    # SCORE_DV 给了 -> 启用 L6 四维(此时每道门禁通过的题都必须有 entry, 否则硬失败); 不给 -> 旧口径。
    dv = json.load(open(DV_PATH)) if DV_PATH else None
    av = json.load(open(AV_PATH)) if AV_PATH else None
    if ACV_PATH and av is None:
        sys.exit("SCORE_ACV 需要同时设置 SCORE_AV (逐条检查只在动画层内计分)")
    acv = json.load(open(ACV_PATH)) if ACV_PATH else None
    global CAMV
    if CAMV_PATH and av is None:
        sys.exit("SCORE_CAMV 需要同时设置 SCORE_AV (画面质量/运镜只在动画层内计分)")
    CAMV = json.load(open(CAMV_PATH, encoding="utf-8")) if CAMV_PATH else None
    sigs = [r["sig"] for r in summ.values() if r.get("sig") is not None]
    dinos = [r["dino"] for r in summ.values() if r.get("dino") is not None]
    cal_path = os.environ.get("SCORE_CAL")
    if cal_path and os.path.exists(cal_path):
        cal = json.load(open(cal_path))          # 跨模型共享标定
    else:
        cal = {"sig_lo": min(sigs), "sig_hi": max(sigs), "dino_lo": min(dinos), "dino_hi": max(dinos)}
    results = []
    for qid in rub["cases"]:
        cdir = dirs.get(qid)
        if cdir is None:
            continue                      # 该题目录不在本次评测范围(--qid 子集), 跳过
        row = summ.get(qid, {})
        r = score_case(qid, cdir, rub, iv, row, cal, cv, uv, dv, av, acv)
        results.append(r)
    # 判官产物完整性严检: 任一门禁通过的 case 缺 verdict 就**不写任何产物**。
    # 以前缺判各自静默兜底(图像端当0 / 可用性当usable白送 / 穿模当none白送), 退出码 0,
    # 于是留下一份"看起来正常、实际有几题分数是编出来的" scores_all_*.json。
    broken = [(r["qid"], r["missing"]) for r in results if r.get("missing")]
    if broken:
        print("!! 判官产物不完整, 已中止打分(未写 %s, 未写逐题 score.json):" % OUT_PATH)
        for qid, ms in broken:
            print("   %s -> %s" % (qid, "; ".join(ms)))
        sys.exit(3)
    for r in results:
        # 新口径(带 L6)写 score_v2.json, 不覆盖旧 score.json; 旧口径照旧写 score.json。
        json.dump(r, open(os.path.join(dirs[r["qid"]], ("score_v3.json" if (av is not None or "intent" in (dv.get("dims") or [])) else "score_v2.json") if dv is not None else "score.json"), "w"),
                  ensure_ascii=False, indent=1)
    results.sort(key=lambda x: x["total"], reverse=True)
    _v3, _aw, _lw, _dk, _l6, _Wl = l6_profile(dv)
    if av is not None:
        _aw = dict(_aw, **W_L7); _lw = dict(_lw, L7=LW_L7)
    json.dump({"calibration": cal,
               "weights": _aw, "item_weights_file": WT_PATH,
               "layer_weights": _lw, "ranking": results},
              open(OUT_PATH, "w"), ensure_ascii=False, indent=1)
    print(f"{'rank':<5}{'qid':<9}{'total':<8}{'gate':<6}{'L1':<16}{'L2':<28}{'L3':<16}{'L4':<20}label")
    for i, r in enumerate(results, 1):
        p = r["parts"]
        def g(k): return "-" if p.get(k) is None else f"{p[k]:.2f}"
        l1 = f"{g('L1_hygiene')}/{g('L1_closure')}/{g('L1_topo')}"
        l2 = f"{g('L2_sim')}/{g('L2_selfcon')}/{g('L2_aes')}/{g('L2_integrity')}"
        l3 = f"{g('L3_script')}/{g('L3_image')}"
        l4 = f"{g('L4_mat')}/{g('L4_org')}/{g('L4_dyn')}"
        l6 = ("  L6=" + "/".join(g(k) for k in _l6)) if dv is not None else ""
        l6 += ("  L7=" + "/".join(g(k) for k in W_L7)) if av is not None else ""
        print(f"{i:<5}{r['qid']:<9}{r['total']:<8.3f}{r['gate']:<6}{l1:<16}{l2:<28}{l3:<16}{l4:<20}{r['label']}{l6}")

if __name__ == "__main__":
    main()
