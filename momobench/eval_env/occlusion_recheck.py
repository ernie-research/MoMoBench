"""遮挡复核(V3.1.4): 图像端判 0、但脚本检查证明部件"在且有体量"的条目, 用隔离特写再核一次, 而不是直接记 0。

触发条件(全部满足才复核):
  1) 该 image_check 在 4 视角总览里被判 0;
  2) 它与某个脚本检查(names_match / names_count_ge)能按关键词对上, 且 occlusion_views.py 为该检查渲出了特写
     (即名字命中的可见网格合计 >= 12 面、包围盒对角线 >= 场景 1.5%);
  3) 该条目不是否定式("无破损/无穿模/无开衩")——隔离特写看不出整体有没有破损。
判官只看该部件的隔离特写, 核对"部件在不在、形态和颜色对不对", 位置/穿戴/数量等关系类要求一律视为特写无法证实 -> 仍判 0。
复核判 1 才改写原条目; 三票多数。原判与复核结果都写进 verdict["occlusion_recheck"] 留档, 理由前加"[遮挡复核]"。
"""
import os, re, json, base64, sys

EENV = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, EENV)
import vlm_judge

NEG_RX = re.compile(r"\b(no|not|without|free of|clean|absent|missing|never|none|featureless|intact|unbroken)\b", re.I)
STOP = set("""the and with that this are has have for from into onto its their per all any each one two three four
present exist exists exist object objects named name count number least more than visible clear clearly shape form
looks look like type kind part parts scene model body main whole surface mesh design style color colour material""".split())

SYSTEM = """You are a strict 3D part verifier. In the overview image a certain part is occluded by other parts, so it cannot be judged. You are now given an isolated close-up containing only that part
(all other geometry hidden, 3 angles); verify whether the items listed below hold.

Rules:
- Verify only "the part itself": whether it is present, whether it is the thing the instruction describes, whether its form holds (not a molten blob / empty shell / placeholder box), whether the color/material matches.
- If an item involves position, wearing, relation to other parts, overall count distribution, or scene environment, the isolated close-up cannot confirm it — judge 0.
- Insufficient evidence, strained guesswork, just a stand-in plane/box — judge 0. Judging 1 requires it to hold clearly and unambiguously in the close-up.
Output only one JSON, no other text: {"checks": {"<id>": 1 or 0, ...}, "reasons": {"<id>": "one-sentence reason"}}"""


def _stem(w):
    return re.sub(r"(es|s)$", "", w) if len(w) > 3 else w


def tokens(text):
    return {_stem(w) for w in re.findall(r"[a-z]{3,}", (text or "").lower())} - STOP


def link_groups(check, rub_case, index):
    """image_check -> 有特写的脚本检查组(id+desc+pattern 与 image_check 的 id+desc 有共同关键词)。"""
    t = tokens(check.get("id", "").replace("_", " ") + " " + check.get("desc", ""))
    have = {g["gid"]: g for g in index}
    out = []
    for sc in rub_case.get("script_checks", []):
        g = have.get(sc.get("id"))
        if not g:
            continue
        a = sc.get("args", {})
        pats = a.get("patterns_all") or [a.get("pattern", "")]
        st = tokens(sc.get("id", "").replace("_", " ") + " " + sc.get("desc", "") + " " + " ".join(re.sub(r"[|()]", " ", p) for p in pats))
        if t & st:
            out.append(g)
    return out


def build_user(qid, instruction, items):
    L = ["# TASK (original instruction)", (instruction or "").strip(), "", "# items to verify (id fixed)"]
    for c, gs in items:
        L.append("- id=%s : %s   [close-up object: %s]" % (c["id"], c.get("desc", ""),
                 "; ".join("%s (%d objects, e.g. %s)" % (g["gid"], g["n_objs"], ",".join(g["names"][:3])) for g in gs)))
    L += ["", "The isolated close-ups of these parts are attached. Output the JSON according to the system instructions."]
    return "\n".join(L)


def recheck(qid, cdir, model, rub_case, instruction, verdict, votes):
    """原地改写 verdict["checks"]; 返回人类可读的一行摘要(无事发生返回 "")。"""
    ip = os.path.join(cdir, "occl", "index.json")
    if not os.path.exists(ip):
        return ""
    try:
        index = json.load(open(ip, encoding="utf-8"))
    except Exception:
        return ""
    if not index:
        return ""
    cmap = {c["id"]: c for c in rub_case.get("image_checks", [])}
    items = []
    for cid, v in verdict["checks"].items():
        c = cmap.get(cid)
        if v != 0 or not c or NEG_RX.search(c.get("desc", "")):
            continue
        gs = link_groups(c, rub_case, index)
        if gs:
            items.append((c, gs))
    if not items:
        return ""
    imgs, seen = [], set()
    for _, gs in items:
        for g in gs:
            for f in g["files"]:
                if f in seen:
                    continue
                seen.add(f)
                imgs.append(("%s·%s" % (g["gid"], f), base64.b64encode(open(os.path.join(cdir, "occl", f), "rb").read()).decode()))
    ids = [c["id"] for c, _ in items]

    def parse(t):
        m = re.search(r"\{.*\}", t or "", re.S)
        if not m:
            return None
        try:
            d = json.loads(m.group(0))
        except Exception:
            return None
        ch = d.get("checks") or {}
        if any(i not in ch for i in ids):
            return None
        return {"checks": {i: 1 if ch[i] in (1, True, "1") else 0 for i in ids},
                "reasons": {i: str((d.get("reasons") or {}).get(i, ""))[:200] for i in ids}}

    parsed, errs = vlm_judge.vote_call(model, qid, imgs, build_user(qid, instruction, items), parse, system=SYSTEM, votes=votes)
    if not parsed:
        # 复核本身失败: 保持原判(不放水也不因此惩罚), 留档说明
        verdict["occlusion_recheck"] = {"error": " | ".join(errs)[:300], "candidates": ids}
        return "occl recheck failed(kept) %s" % ids
    log, flipped = {}, []
    n = len(parsed)
    for i in ids:
        vs = [p["checks"][i] for p in parsed]
        to = 1 if sum(vs) * 2 > n else 0
        why = next((p["reasons"][i] for p, x in zip(parsed, vs) if x == to and p["reasons"][i]), "")
        log[i] = {"from": 0, "to": to, "votes": vs, "reason": why,
                  "groups": [g["gid"] for g in next(gs for c, gs in items if c["id"] == i)]}
        if to == 1:
            verdict["checks"][i] = 1
            verdict["check_reasons"][i] = "[occlusion recheck] " + why
            flipped.append(i)
    verdict["occlusion_recheck"] = log
    return "occl recheck %d items, flipped %s" % (len(ids), flipped)
