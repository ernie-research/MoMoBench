#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""单层纸片件规则 (V3.1.8-dev, 11-25): 题面要求结实/敦实/玩具感(sturdy/chunky/blocky/toy)且 rubric 里有"部件有厚度"条目时,
实测这些部件里有 >=2 个零厚度单层面片, 把厚度条目判 0. VLM 在远景抽检格里看不出单层面片(opus q06129 帐篷门帘 3/3 判过).
thin_probe.py 在 Blender 里量每个网格: 有开放边、没有 Solidify、局部壁厚中位数 = 0 (沿 ±法线打不到本物体的另一层) = 单层面片.
只算"条目描述 + 题面里带 sturdy 等词的那句话"点名的部件(名字分词后命中这些名词), 去掉贴地面片(车辙/贴花/地面)、
绳索/烟火/相机灯光、天生就薄的东西(标签/玻璃/水面尾迹/叶片/苔藓)、贴在别的物体表面上的面片(over>=0.5)、边界封在别的物体上的面(sealed>=0.8)、不是平板的单层壳(第三边>第二边 10%), 和最长边不到场景第 90 分位部件 10% 的小碎片.
  paper : 点名部件里单层面片 >= 2 个 -> 厚度条目 0
  其余  -> 沿用 VLM
用法: thin_check.py --slug S --root ROOT --qid Q [--instructions instructions.json]   写 <EENV>/thin_verdicts_<slug>.json
"""
import argparse, json, os, re, subprocess, sys

EENV = os.path.dirname(os.path.abspath(__file__))
BLENDER = os.environ.get("BLENDER_BIN", "/opt/blender/blender")
STY = re.compile(r"\b(sturdy|chunky|blocky|toy|toys|wooden-toy|toy-like|thick-walled)\b", re.I)
THK_ID = re.compile(r"thick|solid", re.I)
SKIP = re.compile(r"ground|floor|terrain|decal|sky|water|grass|backdrop|cyc|shadow|catcher|road|dirt|soil|gravel|track|rut|"
                  r"impression|puddle|flag|pennant|banner|streamer|bunting|rope|string|guy.?line|cable|wire|smoke|fire|flame|particle|spark|camera|\bcam\b|light|"
                  r"label|sticker|decal|slip|card|glass|window|windscreen|windshield|wake|ripple|wave|splash|foam|river|lake|stream|sail|"
                  r"moss|lea[fv]|frond|fern|foliage|petal|vine|contact", re.I)
OVER = 0.5      # 抽样面一半以上贴在别的物体表面 = 标签/贴花/包边, 不算部件本身
SEALED = 0.8    # 开放边界八成以上贴着别的物体 = 多件拼成的封闭体上的一块面
PLANAR = 0.1    # 第三边 / 第二边 <= 0.1 = 平板状的单层面片; 拱形/A 字形的单层壳从外面看仍是实体, 不算
STOP = set("""keep with that this they them their there have from into onto than then rather like read reads show shows
showing visible least view views large small rigid piece pieces part parts block blocks solid flat cutout cutouts side
face faces depth thick thickness sturdy chunky blocky simple clean clear form forms should must each every other some
also only more less make made model models modeled scene camp toy toys wooden well set kit low poly colors color
modest muted body bodies edge edges look looks real reads""".split())
MIN_SHEETS = 2


def toks(s):
    s = re.sub(r"([a-z])([A-Z])", r"\1 \2", s)
    out = set()
    for w in re.findall(r"[A-Za-z]+", s):
        w = w.lower()
        if len(w) < 3 or w in STOP:
            continue
        for suf in ("ies", "es", "s"):
            if w.endswith(suf) and len(w) - len(suf) >= 3:
                w = w[: -len(suf)] + ("y" if suf == "ies" else "")
                break
        out.add(w)
    return out


def thk_checks(rc):
    return [c for c in (rc.get("image_checks") or []) + (rc.get("anim_checks") or [])
            if c.get("kind") != "timing" and THK_ID.search(c["id"])]


def scope(chk, prompt):
    S = set()
    for c in chk:
        S |= toks(c.get("desc", ""))
    for sent in re.split(r"(?<=[.;!?])\s+", prompt):
        if STY.search(sent):
            S |= toks(sent)
    return S


def sheets(p, S):
    o = p["objs"]
    if not o:
        return []
    ex = sorted(r["ext"][0] for r in o)
    big = ex[int(len(ex) * .9)]
    res = []
    for r in o:
        if not r["n_open"] or r["solid"] or r["t_med"] > 0 or SKIP.search(r["name"]) or r.get("over", 0) >= OVER \
                or r.get("sealed", 0) >= SEALED or r["ext"][2] > PLANAR * max(r["ext"][1], 1e-9):
            continue
        if r["ext"][0] < 0.1 * big or (r["flat"] and r["z_rel"] < 0.05):
            continue
        if toks(r["name"]) & S:
            res.append(r["name"])
    return res


def check(qid, cdir, rc, prompt):
    if not STY.search(prompt):
        return {"checks": {}, "note": "the instruction has no solid / toy-like requirement"}
    chk = thk_checks(rc)
    if not chk:
        return {"checks": {}, "note": "this task has no part-thickness item"}
    blend = os.path.join(cdir, "model_orig.blend")
    if not os.path.isfile(blend):
        blend = os.path.join(cdir, "model.blend")
    out = os.path.join(cdir, "thin.json")
    r = subprocess.run([BLENDER, "--background", blend, "--python", os.path.join(EENV, "thin_probe.py"), "--", out],
                       capture_output=True, text=True, timeout=1800)
    if r.returncode != 0 or not os.path.isfile(out):
        return {"error": "thin_probe rc=%s: %s" % (r.returncode, (r.stdout + r.stderr)[-300:])}
    S = scope(chk, prompt)
    sh = sheets(json.load(open(out)), S)
    if len(sh) >= MIN_SHEETS:
        return {"rule": "paper", "sheets": sh[:20], "n_sheets": len(sh),
                "reason": "measured: %d part(s) the instruction asks to be solid are zero-thickness single-sided sheets (no Solidify, the back face cannot be reached from the other side), e.g. %s"
                          % (len(sh), ", ".join(sh[:5])), "checks": {c["id"]: 0 for c in chk}}
    return {"rule": "solid", "sheets": sh, "reason": "the named parts are not sheets of single-sided faces; this item falls back to the VLM",
            "checks": {c["id"]: None for c in chk}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--slug", required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--qid", required=True)
    ap.add_argument("--rubric", default=os.path.join(EENV, "rubric.json"))
    ap.add_argument("--instructions", default=os.path.join(EENV, "instructions.json"), help="{qid: 英文题面}")
    ap.add_argument("--out")
    a = ap.parse_args()
    cdir = os.path.join(a.root, a.qid)
    try:
        prompt = json.load(open(a.instructions, encoding="utf-8")).get(a.qid, "")
        rc = json.load(open(a.rubric, encoding="utf-8")).get("cases", {}).get(a.qid, {})
        res = check(a.qid, cdir, rc, prompt)
    except Exception as e:  # noqa: BLE001
        res = {"error": repr(e)[:300]}
    out = a.out or os.path.join(EENV, "thin_verdicts_%s.json" % a.slug)
    json.dump({"_doc": __doc__.strip().splitlines()[0], "cases": {a.qid: res}},
              open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("thin_check %s: %s" % (a.qid, res.get("error") or res.get("rule") or res.get("note")))
    sys.exit(3 if res.get("error") else 0)


if __name__ == "__main__":
    main()
