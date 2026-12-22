#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""自定义属性语义兜底 (V3.1.9, 2026-12-07): has_custom_prop 的确定性归一化/token/别名匹配仍没命中的
要求控制, 交给文本判官在“交付里实际暴露的控制名”清单中找等价控制。

动机: 题面用自然语言描述要暴露的控制 (如 "balance between blue and crimson"), rubric 写成精确 id
(core_balance); 模型用 blue_vs_crimson / display_on / Ember Density 等合理但非“蛇形同义”的名字时, 纯名字匹配会漏。
确定性匹配 (score_engine.prop_present + custom_prop_aliases.json) 已覆盖大多数; 本脚本只处理残余项,
判官只能从给定控制名清单里选, 名单外一律丢弃; 3 票过半才算命中。正则/别名已满足的条目不问, 不会被改低。
产物: eval_env/prop_sem_<slug>.json {"cases": {qid: {req: "<matched control name>"}}}
score_engine 在 SCORE_PROPSEM 指向该文件时, 对 has_custom_prop 的残余要求取 max(确定性, 语义)。
用法: python3 prop_sem_check.py --slug harbor --root <root> --qid q09281 [--model M] [--votes 3]
"""
import os, sys, json, re, time, glob, uuid, argparse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vlm_judge import EENV, RUBRIC_PATH, DEFAULT_MODEL, call_vlm, JUDGE_VOTES
from score_engine import prop_present, PROP_ALIASES

MAX_CTRL = 400


def controls(cdir):
    """交付里实际暴露的控制名: 自定义属性键 + 几何节点输入名 (与 score_engine 同口径)。"""
    au = json.load(open(os.path.join(cdir, "audit.json")))
    out, seen = [], set()
    for props in (au.get("mods", {}).get("custom_props", {}) or {}).values():
        for p in props or []:
            if p and p not in seen:
                seen.add(p); out.append(p)
    for g in au.get("mods", {}).get("geonodes", []) or []:
        for p in (g.get("inputs") or []):
            if p and p not in seen:
                seen.add(p); out.append(p)
    return out


def pending(rub_case, ctrl):
    """确定性匹配没命中的 (req, desc) 列表; 无候选控制名时不发问。"""
    out, seen = [], set()
    if not ctrl:
        return out
    for c in rub_case.get("script_checks", []):
        if c.get("checker") != "has_custom_prop":
            continue
        a = c.get("args", {})
        desc = c.get("desc", "")
        for p in a.get("props", []):
            if p in seen:
                continue
            seen.add(p)
            if not prop_present(p, ctrl, PROP_ALIASES):
                out.append({"req": p, "desc": desc})
    return out


SYSTEM = """You audit a Blender scene's *exposed controls*. A benchmark task requires certain adjustable
controls (custom properties or geometry-node input sockets) so a user can tune the scene. Each rubric check names
one required control by an identifier and a prose description of the effect it should control.

For each requirement, decide whether one of the controls the delivered file actually exposes (given as a name list)
IS that control's equivalent — i.e. turning it would plausibly change exactly the described effect. Rules:
- Pick only from the given control list, copy the name exactly. Return null when none fits.
- A control that only touches a *related* aspect does not count (a "noise_scale" is not "dust_density";
  a "flame_brightness" is not "flame_length"; an "exhaust_brightness" is not "tower_light").
- Synonyms and inverse-wording of the same knob DO count when it is clearly the same control
  (e.g. "blue_vs_crimson" for a blue/crimson balance; "display_on" for a display on/off control).
- Never invent a name that is not in the list.
Output only JSON: {"items": {"<key>": "<control name>" | null, ...}} with every key present."""


def build_prompt(pend, ctrl):
    L = ["# Requirements"]
    for i, it in enumerate(pend):
        L.append("- key=k%d  required id: %s\n    %s" % (i, it["req"], it["desc"]))
    L += ["", "# Exposed controls (pick from these only)"]
    L += ["- " + c for c in ctrl[:MAX_CTRL]]
    return "\n".join(L)


def make_parse(pend, ctrl):
    keys = ["k%d" % i for i in range(len(pend))]
    cn = {c.strip().lower(): c for c in ctrl}

    def parse(text):
        if not text:
            return None
        m = re.search(r"\{.*\}", text, re.S)
        if not m:
            return None
        try:
            d = json.loads(m.group(0)).get("items")
        except (ValueError, AttributeError):
            return None
        if not isinstance(d, dict) or any(k not in d for k in keys):
            return None
        out = {}
        for k in keys:
            v = d[k]
            if isinstance(v, str):
                v = cn.get(v.strip().lower())   # 只认名单里真实存在的名字
            else:
                v = None
            out[k] = v
        return out
    return parse


def judge_one(qid, cdir, rub_case, model, votes):
    ctrl = controls(cdir)
    pend = pending(rub_case, ctrl)
    if not pend:
        return {"n_pending": 0}, "ok no_pending"
    prompt = build_prompt(pend, ctrl)
    parse = make_parse(pend, ctrl)
    from concurrent.futures import ThreadPoolExecutor

    def vote(_v):
        box = []
        txt = call_vlm(model, qid, [], prompt, str(uuid.uuid4()), retries=1, system=SYSTEM,
                       validate=parse, max_tokens=8000, errbox=box)
        return parse(txt) if txt else None

    with ThreadPoolExecutor(votes) as ex:
        got = [p for p in ex.map(vote, range(votes)) if p is not None]
    if not got:
        return None, "all_votes_failed"
    matched = {}
    for i, it in enumerate(pend):
        k = "k%d" % i
        names = [g[k] for g in got if g.get(k)]
        if names and 2 * len(names) > len(got):
            # 多数票里最常见的那个名字
            matched[it["req"]] = max(set(names), key=names.count)
    return {"n_pending": len(pend), "n_votes": len(got), "matched": matched}, \
           "ok %d/%d pending matched (%d votes)" % (len(matched), len(pend), len(got))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--slug", required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--qid", nargs="*")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--votes", type=int, default=JUDGE_VOTES)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    rub = json.load(open(RUBRIC_PATH))
    qids = a.qid or [os.path.basename(d.rstrip("/")).split("__")[0]
                     for d in glob.glob(os.path.join(a.root, "q*/"))]
    out_path = a.out or os.path.join(EENV, "prop_sem_%s.json" % a.slug)
    res = {"_doc": "custom-property semantic fallback (prop_sem_check.py), %s, majority of %d votes" % (a.model, a.votes), "cases": {}}
    miss = []
    for q in qids:
        cdir = (glob.glob(os.path.join(a.root, q + "*/")) or [os.path.join(a.root, q)])[0]
        rc = rub["cases"].get(q)
        if rc is None or not os.path.exists(os.path.join(cdir, "audit.json")):
            print("[%s] skip (no rubric/audit)" % q, flush=True)
            continue
        if json.load(open(os.path.join(cdir, "audit.json"))).get("ok") is False:
            print("[%s] skip (audit.ok=false)" % q, flush=True)
            continue
        t0 = time.time()
        v, msg = judge_one(q, cdir, rc, a.model, a.votes)
        print("[%s] %s %.1fs" % (q, msg, time.time() - t0), flush=True)
        if v is None:
            miss.append(q)
        elif v.get("matched"):
            res["cases"][q] = v["matched"]
    json.dump(res, open(out_path, "w"), ensure_ascii=False, indent=1)
    print("wrote", out_path, flush=True)
    if miss:
        # 缺判只退回纯确定性口径(偏低, 不偏高), 但按惯例硬失败, 免得悄悄少一层修正
        sys.exit("prop_sem 缺判 %s" % miss)


if __name__ == "__main__":
    main()
