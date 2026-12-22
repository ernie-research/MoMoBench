#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""名字语义匹配 (2026-11-25, V3.1.8-dev): 给 L3_script / L1_topo 的"按名字找部件"检查补一个语义兜底。

动机: names_match / names_count_ge 等检查用关键词正则匹配物体名, 只认英文常用词。模型用专业术语、
日文罗马字、英式拼写或描述性长名时一律判没有: astra q01311 的门叫 "Left leaf · hinoki & bronze"、
斗拱叫 "Tokyō · stepped arms", q07185 的车轮叫 "700C tyre"; 名字起得越专业越吃亏。
做法: 只把正则没找到(或数量不够)的条目交给文本判官, 连同场景全部物体名/材质名, 问"哪些名字本身就表示这个部件";
判官只能从给定名单里选, 名单外的名字丢弃; 3 票, 一个名字得到过半票才算。正则已经满足的条目不问, 也不会被改低。
产物: eval_env/name_sem_<slug>.json {"cases": {qid: {"obj": {pattern: [基名]}, "mat": {...}, "items": [...]}}}
score_engine 在 SCORE_NAMESEM 指向该文件时, 把这些名字(连同 .001 等同名副本)并入正则命中。
用法: python3 name_sem.py --slug harbor --root <root> --qid q01311
"""
import os, sys, json, re, time, glob, uuid, argparse, unicodedata

from vlm_judge import EENV, RUBRIC_PATH, DEFAULT_MODEL, call_vlm, JUDGE_VOTES

PRESENCE = {"names_match": ("obj", "patterns_all"), "scene_usable": ("obj", "recall_patterns"),
            "mat_names_match": ("mat", "patterns_all"), "mat_variant_names": ("mat", "patterns_all")}
COUNT = {"names_count_ge": "obj", "mat_names_count_ge": "mat", "mat_variant": "mat"}
NOCOUNT_TYPES = {"EMPTY", "ARMATURE"}
MAX_NAMES = 700
_COMB = re.compile(r"[\u0300-\u036f]")
_SUF = re.compile(r"\.\d{3,}$")


def nrm(s):
    return _COMB.sub("", unicodedata.normalize("NFKD", str(s))).lower()


def base(n):
    return _SUF.sub("", n)


def universe(cdir):
    """(物体 {基名: [类型, 个数]}, 材质 [名]) —— 口径与 score_engine.names_sets(NAMES2) 一致或更宽。"""
    au = json.load(open(os.path.join(cdir, "audit.json")))
    try:
        facts = json.load(open(os.path.join(cdir, "facts.json")))
    except (OSError, ValueError):
        facts = {}
    sc = au.get("scene", {})
    idx = sc.get("obj_index")
    if idx is None:
        idx = [[o.get("name", ""), o.get("type"), o.get("hide_render", False)]
               for o in ((facts.get("objects") or {}).get("list") or [])]
        idx += [[o.get("name", ""), "MESH", False] for o in au.get("mesh", {}).get("per_obj", [])]
        idx += [[n, "CAMERA", False] for n in sc.get("cameras", [])]
        idx += [[n, "LIGHT", False] for n in sc.get("lights", [])]
    objs, seen = {}, set()
    for name, typ, hr in idx:
        if hr or not name or name in seen:
            continue
        seen.add(name)
        b = base(name)
        e = objs.setdefault(b, [typ, 0])
        e[1] += 1
    mats = sorted({m for m in au.get("materials", {}).get("names", []) if m})
    return objs, mats


def pending_items(rub_case, objs, mats):
    """正则没满足的条目: [(kind, pattern, desc, need)], need = 出现类 1, 计数类 n。"""
    on = {b: nrm(b) for b in objs}
    out, seen = [], set()
    for c in rub_case.get("script_checks", []):
        ck, a = c.get("checker"), c.get("args", {})
        pats = []
        if ck in PRESENCE:
            kind, key = PRESENCE[ck]
            pats = [(p, 1) for p in a.get(key, [])]
        elif ck in COUNT and a.get("pattern"):
            kind = COUNT[ck]
            pats = [(a["pattern"], int(a.get("n", 1)))]
        for p, need in pats:
            rx = re.compile(nrm(p), re.I)
            if kind == "obj" and need == 1:
                have = sum(objs[b][1] for b in objs if rx.search(on[b]))
            elif kind == "obj":     # 与 score_engine 同口径: mesh 计数与分组(EMPTY/ARMATURE)计数取大
                have = max(sum(objs[b][1] for b in objs if rx.search(on[b]) and (objs[b][0] in NOCOUNT_TYPES) == g)
                           for g in (False, True))
            else:
                have = sum(1 for m in mats if rx.search(nrm(m)))
            if have >= need or (kind, p) in seen:
                continue
            seen.add((kind, p))
            out.append((kind, p, c.get("desc", ""), need))
    return out
SYSTEM = """You audit a Blender scene's object and material names. A grading script looks for parts by
English keyword regexes; the modeller may have used other words for the same thing (technical terms, romanized
Japanese/Chinese, British spelling, abbreviations, descriptive names). For each item you get the check text and
the keyword regex (a hint for the intended meaning, not a list to match literally).

For each item, list the names from the given name list that themselves denote that part/material, i.e. a person
reading only that name would say "this object is the <item>". Rules:
- Pick only from the given list, copy names exactly. Return [] when nothing fits.
- The name must denote the thing itself. A name that only mentions a related word does not count
  ("Door frame light" is not a door; "Wheel arch" is not a wheel; "Rider camera" is not a rider).
- An assembly/group name counts only if the item asks for that assembly (a "bicycle" item may take
  "Bike frame"; a "wheel" item may not take "Bicycle").
- For count items, list every name that is one such object; copies are counted for you (x N).
- Materials: the material name must say what the material is (wood, canvas, gold...).
Output only JSON: {"items": {"<key>": ["name", ...], ...}} with every key present."""


def build_prompt(items, objs, mats):
    L = ["# Items"]
    for i, (kind, p, desc, need) in enumerate(items):
        L.append("- key=k%d  [%s]  %s   (keyword regex: %s%s)"
                 % (i, "object" if kind == "obj" else "material", desc, p,
                    "" if need == 1 else ", need at least %d objects" % need))
    if any(k == "obj" for k, *_ in items):
        names = sorted(objs, key=lambda b: (-objs[b][1], b))[:MAX_NAMES]
        L += ["", "# Object names (TYPE, xN copies)"]
        L += ["%s  (%s%s)" % (b, objs[b][0], "" if objs[b][1] == 1 else ", x%d" % objs[b][1]) for b in sorted(names)]
    if any(k == "mat" for k, *_ in items):
        L += ["", "# Material names"] + mats[:MAX_NAMES]
    return "\n".join(L)


def make_parse(items, objs, mats):
    keys = ["k%d" % i for i in range(len(items))]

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
        if not isinstance(d, dict) or any(k not in d or not isinstance(d[k], list) for k in keys):
            return None
        out = {}
        for k, (kind, *_r) in zip(keys, items):
            pool = objs if kind == "obj" else set(mats)
            out[k] = sorted({base(str(n).strip()) if kind == "obj" else str(n).strip() for n in d[k]}
                            & set(pool))       # 名单外的名字(判官编的)直接丢
        return out
    return parse


def _vote_split(qid, items, objs, mats, model):
    """整单那一票失败时的兜底: 每个条目单独问一次(名单不变), 拼成一票。11-28: 名单长(160+ 法文名)时 deepseek 一次判
    10 个条目会把 thinking 吃满上限(网关 ~31k token)一字不答, 同一题 4 轮 x 3 票全失败 -> 整题 unscored;
    拆成单条目后每次 thinking 1k-20k, 都能答。答案口径不变(仍只能从名单里选)。"""
    from concurrent.futures import ThreadPoolExecutor

    def one(i):
        box = []
        pr, pa = build_prompt([items[i]], objs, mats), make_parse([items[i]], objs, mats)
        txt = call_vlm(model, qid, [], pr, str(uuid.uuid4()), retries=2, system=SYSTEM, validate=pa,
                       max_tokens=32000, errbox=box)
        p = pa(txt) if txt else None
        return (p or {}).get("k0"), (box[0] if box else "parse None")
    with ThreadPoolExecutor(min(8, len(items))) as ex:
        res = list(ex.map(one, range(len(items))))
    bad = [i for i, (r, _) in enumerate(res) if r is None]
    if bad:
        return None, "split k%s %s" % (bad, res[bad[0]][1])
    return {"k%d" % i: r for i, (r, _) in enumerate(res)}, ""


def judge_one(qid, cdir, rub_case, model, votes):
    objs, mats = universe(cdir)
    items = pending_items(rub_case, objs, mats)
    res = {"obj": {}, "mat": {}, "items": [], "n_names": len(objs), "n_mats": len(mats)}
    if not items:
        return res, "ok no_pending"
    prompt = build_prompt(items, objs, mats)
    parse = make_parse(items, objs, mats)
    from concurrent.futures import ThreadPoolExecutor

    def vote(v):
        box = []
        # 整单先试 2 次(原来 5 次, 每次跑满 thinking 上限 ~6 分钟, 3 票串行就超 1 小时的步骤上限)
        txt = call_vlm(model, qid, [], prompt, str(uuid.uuid4()), retries=1, system=SYSTEM, validate=parse,
                       max_tokens=8000, errbox=box)
        p = parse(txt) if txt else None
        if p is not None:
            return p, "", False
        p, e = _vote_split(qid, items, objs, mats, model)
        return p, "vote%d %s %s" % (v, box[0] if box else "parse None", e), p is not None
    with ThreadPoolExecutor(votes) as ex:
        out = list(ex.map(vote, range(votes)))
    got = [p for p, _, _ in out if p is not None]
    errs = [e for p, e, _ in out if p is None]
    res["n_split_votes"] = sum(1 for *_, sp in out if sp)
    if not got:
        return None, "all_votes_failed " + " | ".join(errs)[:300]
    for i, (kind, p, desc, need) in enumerate(items):
        k = "k%d" % i
        cnt = {}
        for g in got:
            for n in g[k]:
                cnt[n] = cnt.get(n, 0) + 1
        keep = sorted(n for n, c in cnt.items() if 2 * c > len(got))
        if keep:
            res[kind].setdefault(p, [])
            res[kind][p] = sorted(set(res[kind][p]) | set(keep))
        res["items"].append({"kind": kind, "pattern": p, "desc": desc, "need": need, "names": keep,
                             "votes": [g[k] for g in got]})
    res["n_votes"] = len(got)
    hit = sum(1 for it in res["items"] if it["names"])
    return res, "ok %d/%d items got names (%d votes, %d split)" % (hit, len(items), len(got), res["n_split_votes"])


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
    qids = a.qid or [os.path.basename(d.rstrip("/")).split("__")[0] for d in glob.glob(os.path.join(a.root, "q*/"))]
    out_path = a.out or os.path.join(EENV, "name_sem_%s.json" % a.slug)
    res = {"_doc": "name semantic match (name_sem.py), %s, majority of %d votes" % (a.model, a.votes), "cases": {}}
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
        else:
            res["cases"][q] = v
    json.dump(res, open(out_path, "w"), ensure_ascii=False, indent=1)
    print("wrote", out_path, flush=True)
    if miss:
        # 缺判只会让名字检查退回纯正则口径(偏低, 不偏高), 但仍按惯例硬失败, 免得悄悄少一层修正
        sys.exit("name_sem 缺判 %s" % miss)


if __name__ == "__main__":
    main()