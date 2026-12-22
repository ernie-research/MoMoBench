#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""rubric.json 与题面的对齐校验器。

动机(2026-10-14): 横评时发现 q03579 被标了题面根本没提的 ANIM 要求, 四个模型在
L3_script 和 L4_dyn 上被双重扣 0 分(每家白扣 5~9 分); q06996 的 ANIM 标签来自把
"frame"(自行车车架)误读成关键帧, 同一组 pose action 被计了三遍。这类"评分口径与题面
不符"属于 benchmark 硬伤——外部只要抽查一题就能质疑整套打分。本校验器把这些在入库时
就拦住, 是题库从 10 题扩到数百题的前提。

规则(ERROR 会非零退出, WARN 只提示):
  E1 每个 tag 必须有 tag_evidence[tag], 且是该题 instructions.json 原文的精确子串
  E2 每条 check(script/image/dynamic) 必须有 evidence, 且是题面精确子串
  E3 tag 与 dynamic 项必须一一对应(STATIC 例外, 它不对应任何 dynamic checker)
  E4 script_checks 不得与 dynamic 出现 checker+args 完全同款的项(同证据跨层计两次)
  E5 dynamic 内部不得有两项读同一 audit 字段(层内重复计分)
  E6 checker 名必须是 score_engine.run_check 实际支持的
  E7 image_checks 由 VLM 判定, 不得带 checker/args
  W1 tag 的 evidence 必须命中该能力的语义关键词(防"随便引一句话充数")
  W2 desc 说"双/两/N 个"但 patterns_all 只给了 1 个 pattern(desc 与 checker 不符)
  W3 desc 里的数字与 args.n 不一致
用法: python3 check_rubric_alignment.py [rubric.json]
"""
import json, os, re, sys

ENV = os.path.dirname(os.path.abspath(__file__))

# tag -> 语义关键词(evidence 里至少命中一个)。STATIC 是"无动态要求"的缺省标签, 不设关键词。
TAG_KEYWORDS = {
    "ANIM": r"animat|turntable|keyframe|key frame|spin|loop|motion|playback|timeline|frame range|rotates",
    "RIGGED": r"\brig\b|rigged|armature|bone|skin|pose",
    "RIGGED_HINGE": r"hinge|pivot|swing|opened and closed",
    "PHYSICS": r"physic|rigid body|rigid-body|collision|gravity|simulat|cloth|soft body",
    "PARAM": r"parametric|driver|custom propert|adjustab|adjusted|slider|geometry node|procedural|configurable|shape key",
    "SCENE": r"scene|environment|background|backdrop|studio|floor|room|surround|diorama",
    "VAR": r"variant|version|swap|switchab|switching|alternat|interchange",
    "STATIC": None,
}

# dynamic 层内重复判定用: checker -> 它读的主 audit 字段
CHECKER_FIELD = {
    "action_ge": "rig.action_count", "rig_poses": "rig.pose_action_count",
    "pose_action_ge": "rig.pose_action_count", "anim_ge": "rig.action_count+anim",
    "armature_ge": "rig.armatures", "armature_eq": "rig.armatures",
    "mat_variant": "materials.names", "mat_variant_names": "materials.names",
    "mat_variant_graded": "materials.names+detail+slot_map",
    "mat_names_match": "materials.names", "mat_names_count_ge": "materials.names",
    "mats_ge": "materials.count", "mat_slots_ge": "materials.max_slots",
    "rb_world": "physics", "rb_ge": "physics", "rb_world_and_ge": "physics",
    "has_custom_prop": "mods.custom_props", "param_exposed": "mods.driver+custom_props",
    "param_graded": "mods.driver+custom_props",
    "geonodes_ge": "mods.geonodes", "wind_anim": "physics.force_fields+anim",
    "collections_ge": "scene.collections", "has_lights_ge": "scene.lights",
    "scene_usable": "scene+names", "names_match": "names", "names_count_ge": "names",
    "has_text_obj": "names",
}


def known_checkers():
    """从 score_engine.py 抽 run_check 实际支持的 checker 名, 避免与打分口径漂移。"""
    src = open(os.path.join(ENV, "score_engine.py")).read()
    body = src.split("def run_check(")[1].split("\ndef ")[0]
    names = set(re.findall(r'checker == "([a-z_]+)"', body))
    for grp in re.findall(r'checker in \(([^)]*)\)', body):
        names |= set(re.findall(r'"([a-z_]+)"', grp))
    return names


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ENV, "rubric.json")
    rub = json.load(open(path))
    ins = json.load(open(os.path.join(ENV, "instructions.json")))
    ok_checkers = known_checkers()
    err, warn = [], []

    for qid, c in sorted(rub["cases"].items()):
        text = ins.get(qid)
        if not text:
            err.append("%s 题面缺失(instructions.json)" % qid); continue
        te = c.get("tag_evidence") or {}

        # E1 / W1
        for t in c.get("tags", []):
            q = te.get(t)
            if not q:
                err.append("[E1] %s tag %s 缺 tag_evidence" % (qid, t)); continue
            if q not in text:
                err.append("[E1] %s tag %s 的 evidence 不是题面原文子串" % (qid, t)); continue
            kw = TAG_KEYWORDS.get(t, "")
            if kw and not re.search(kw, q, re.I):
                warn.append("[W1] %s tag %s 的 evidence 未命中该能力关键词, 疑似凑数: %r"
                            % (qid, t, q[:70]))
        for t in te:
            if t not in c.get("tags", []):
                warn.append("[W1] %s tag_evidence 多出 %s(不在 tags 里)" % (qid, t))

        # E3 tag <-> dynamic 一一对应
        dyn_ids = [d["id"] for d in c.get("dynamic", [])]
        want = [t for t in c.get("tags", []) if TAG_KEYWORDS.get(t) is not None]
        for t in want:
            if t not in dyn_ids:
                err.append("[E3] %s tag %s 没有对应的 dynamic 项" % (qid, t))
        for d in dyn_ids:
            if d not in c.get("tags", []):
                err.append("[E3] %s dynamic.%s 不在 tags 里" % (qid, d))

        # E2 / E6 / E7 / W2 / W3
        for key in ("script_checks", "image_checks", "dynamic"):
            for s in c.get(key, []):
                tag = "%s %s.%s" % (qid, key, s["id"])
                q = s.get("evidence")
                if not q:
                    err.append("[E2] %s 缺 evidence" % tag)
                elif q not in text:
                    err.append("[E2] %s 的 evidence 不是题面原文子串" % tag)
                if key == "image_checks":
                    if s.get("checker") or s.get("args"):
                        err.append("[E7] %s 是 VLM 判定项, 不应带 checker/args" % tag)
                    continue
                ck = s.get("checker")
                if ck not in ok_checkers:
                    err.append("[E6] %s checker=%r 不在 score_engine.run_check 支持列表" % (tag, ck))
                args = s.get("args", {})
                desc = s.get("desc", "")
                pats = args.get("patterns_all")
                if pats is not None and len(pats) == 1 and re.search(r"双|两|[2-9]\s*(个|类|种)", desc):
                    warn.append("[W2] %s desc 说多项但 patterns_all 只有 1 个: %s" % (tag, desc))
                if "n" in args:
                    nums = set(int(x) for x in re.findall(r"\d+", desc))
                    if nums and args["n"] not in nums:
                        warn.append("[W3] %s desc 数字 %s 与 args.n=%s 不一致"
                                    % (tag, sorted(nums), args["n"]))

        # E4 跨层同款
        dyn_sig = {(d.get("checker"), json.dumps(d.get("args", {}), sort_keys=True)): d["id"]
                   for d in c.get("dynamic", [])}
        for s in c.get("script_checks", []):
            sig = (s.get("checker"), json.dumps(s.get("args", {}), sort_keys=True))
            if sig in dyn_sig:
                err.append("[E4] %s script_checks.%s 与 dynamic.%s 完全同款, 同证据跨层计两次"
                           % (qid, s["id"], dyn_sig[sig]))

        # E5 dynamic 层内同字段
        seen = {}
        for d in c.get("dynamic", []):
            seen.setdefault(CHECKER_FIELD.get(d.get("checker"), d.get("checker")), []).append(d["id"])
        for f, ids in seen.items():
            if len(ids) > 1:
                err.append("[E5] %s dynamic 内 %s 被 %s 重复读取" % (qid, f, ids))

    for w in warn:
        print(w)
    for e in err:
        print(e)
    print("-- %d cases | %d ERROR | %d WARN" % (len(rub["cases"]), len(err), len(warn)))
    return 1 if err else 0


if __name__ == "__main__":
    sys.exit(main())
