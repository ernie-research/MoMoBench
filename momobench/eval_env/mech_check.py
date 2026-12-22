#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""车轮规则判定 (V3.1.7): rubric.anim_checks 里的车轮转动/滚动条目不再信 VLM, 改用实测.
VLM 看 24 格 384px 抽检图分不出车轮转没转(相邻格转角混叠), 也看不出反转; 这里在 Blender 里逐帧取
求值后顶点, 量车轮相对车身的自转, 和车身行驶距离/半径比较, 并核对转向与行驶方向一致.
  pass       : 有轮子按行驶距离滚动 (实际转角 / (行程/半径) 在 0.5-2, 方向一致 >= 70%)      -> 1
  pass_spin  : 轮子在转, 车身没走                                                        -> 1
  mixed      : 有的轮子方向对, 有的转速对但反转 (车在走)                                   -> 0
  rim_static : 轮胎滚对了, 但同轴的轮毂/辐条件(中心在轮半径 0.6 倍内)转角不到轮胎一半       -> 0
  reversed / rate_off / no_spin / static : 车在走但轮子反转 / 转速对不上 / 不转; 或都不动   -> 0
  wrong_axis : 车在走, 没有轮子滚对, 且有薄圆盘车轮绕错轴转了 >= 1 圈(转轴与轮面法线夹角 >= 70°)   -> 0
  no_part    : 场景里找不到名字是轮子的圆盘件, 量不了                                     -> 该条仍用 VLM
转向(steer)、车身侧倾等条目不在这里判, 仍归 VLM.

对称旋转件 (2026-12-08, 用户认可): 风扇/螺旋桨/旋翼/涡轮/风车这类绕自身轴对称旋转的部件, anim_checks 里的
"转了/绕自身轴转" 条目同样不信 VLM (24 格抽检图相邻格转角混叠, 快速风扇/螺旋桨肉眼与像素都判反). 复用 mech_probe
逐帧 Kabsch 量自转: 有部件持续单向转了明显角度 -> spin_pass(1); 基本没动 -> spin_static(0); 小幅/来回摆动量不清 -> 留 VLM.
只判 subject/path/presence 这类"是否在转/是否绕自轴转"的条目; 起动时序、加速/减速、停在某帧等仍归 VLM.
一条 anim_check 不是车轮条目就是旋转件条目, 二者不会重复; 纯旋转件题的 rule 不进 MECH_FLAWED, 不额外压可用性.
用法: mech_check.py --slug S --root ROOT --qid Q   写 <EENV>/mech_verdicts_<slug>.json
"""
import argparse, json, math, os, re, subprocess, sys

EENV = os.path.dirname(os.path.abspath(__file__))
BLENDER = os.environ.get("BLENDER_BIN", "/opt/blender/blender")
RULE_V = {"pass": 1, "pass_spin": 1, "wrong_axis": 0, "reversed": 0, "mixed": 0, "rim_static": 0, "rate_off": 0, "no_spin": 0, "static": 0}
OTHER = re.compile(r"spinner|fan|propeller|prop_|rotor|pulley|ferris|turbine|crank|pedal|\bgears?\b|cog|mesh", re.I)
# mech_probe 按 hub/rim 把 Fan_Hub、STEER_Wheel 也归成 wheel; 判车轮时去掉
NOT_WHEEL = re.compile(r"(?<![a-z])fan|propeller|pulley|impeller|blower|steer|flywheel", re.I)
# 轮毂/辐条/轮罩这类看得见的件: 轮胎在滚时它们也得跟着转; 转向节、刹车、轮拱等本来就不转, 不算
RIM = re.compile(r"rim|hub|spoke|wheel_?cover|wheel_?cap", re.I)
NOT_RIM = re.compile(r"carrier|knuckle|upright|brake|caliper|bearing|arch|well|fender|guard|head_?light|lamp|light", re.I)
# 对称旋转件条目: item id 要点名 风扇/螺旋桨/旋翼/涡轮/风车 (不含 'blade', 免得误中推土铲/剑/锯/草叶), 且文字说的是"在转/绕自轴转".
# 起动时序/加速减速/停住等 timing/state 条目仍归 VLM, 这里只判 subject/path/presence 的"是否在转".
SPIN_PART = re.compile(r"fan|propell|prop(?![a-z])|rotor|turbine|windmill|impeller", re.I)
SPIN_MOTION = re.compile(r"rotat|spin|turn|revolv|whirl|angle|orientation", re.I)
SPIN_V = {"spin_pass": 1, "spin_static": 0}
SPIN_REASON = {
    "spin_pass": "measured: the fan/propeller/rotor part keeps rotating one way (net self-rotation %.0f°, path %.0f° about a stable axis)",
    "spin_static": "measured: the fan/propeller/rotor part barely moves (self-rotation only path %.0f°, net %.0f°)",
    "ambiguous": "the rotary part moved too little / oscillated to call; this item falls back to the VLM",
    "no_part": "no identifiable rotating fan/propeller/rotor part in the scene; this item falls back to the VLM"}


def rim_static(ok, parts):
    """滚对了的轮胎里, 有看得见的轮毂/辐条件留在原地: 中心落在该轮半径 0.6 倍内, 尺寸在轮径 0.3-1.2 倍,
    累计自转不到该轮的一半, 且宿主不是在转的轮件 (probe 的转角相对宿主量, 偏心辐条的宿主常是轮胎). 返回 [(轮, 不转的件)]; 量不到中心(老 probe 输出)时返回 []."""
    bad, by = [], {p["name"]: p for p in parts}
    for t in ok:
        if "center" not in t:
            return []
        r = t["ext"][0] / 2
        for a in parts:
            if a is t or a["role"] != "wheel" or "center" not in a or not RIM.search(a["name"]) \
                    or NOT_RIM.search(a["name"]) or NOT_WHEEL.search(a["name"]) or a["ext"][0] > 2.4 * r \
                    or a["ext"][0] < 0.6 * r:
                continue          # 小于轮径 0.3 倍的中心盖多是回转体, 转不转看不出来
            h = by.get(a.get("host"))
            if h is not None and h["role"] == "wheel" and h["spin_abs"] >= 0.5 * t["spin_abs"]:
                continue          # 宿主是在转的轮件(辐条挂在轮胎上): 转角是相对它量的, 为 0 说明跟着转
            if math.dist(a["center"], t["center"]) < 0.6 * r and a["spin_abs"] < 0.5 * t["spin_abs"]:
                bad.append((t["name"], a["name"]))
    return bad


def is_wheel_check(c):
    """车轮自转/滚动条目: id 里点名车轮, 文字说的是转/滚. 转向、悬挂、位姿变化、摩天轮等不算 ('not sliding' 这类否定短语先去掉)."""
    if c.get("kind") == "timing" or not re.search(r"wheel|tire|tyre", c["id"], re.I):
        return False
    t = re.sub(r"\b(not|rather than|instead of|no)\b[^.,;]*", "", c["id"] + " " + c.get("desc", ""), flags=re.I)
    if OTHER.search(t) or re.search(r"steer|straight ahead|one side|suspension|compress|bounce|ferris|cabin|gondola", t, re.I):
        return False
    return bool(re.search(r"spin|roll|rotat", t, re.I))


def wheel_verdict(parts):
    W = [p for p in parts if p["role"] == "wheel" and p["shape"] == "disc" and not NOT_WHEEL.search(p["name"])]
    if not W:
        return "no_part", {}
    for p in W:      # 用无符号转角比行程: 开出去再倒回来的车, 有符号转角接近 0
        tr = p["host_travel"] * math.sqrt(sum(x * x for x in p["ext"]))
        p["roll_abs"] = round(math.radians(p["spin_abs"]) / (tr / (p["ext"][0] / 2)), 2) if tr > 0 else None
    spin = [p for p in W if p["cls"] == "spin"]
    best = max(W, key=lambda p: (p["cls"] == "spin", p["ext"][0]))
    info = {k: best.get(k) for k in ("name", "cls", "spin_abs", "roll_abs", "roll_dir_agree", "axis_vs_normal",
                                      "host", "host_travel")}
    info["n_wheel"], info["n_spin"] = len(W), len(spin)
    ok = [p for p in spin if p["roll_abs"] is not None and 0.5 <= p["roll_abs"] <= 2
          and (p.get("roll_dir_agree") or 0) >= 0.7
          and ((p.get("axis_vs_normal") or 0) < 20 or p["ext"][2] > 0.5 * p["ext"][0])]
    moves = max(p["host_travel"] for p in W) > 1
    rev = [p for p in spin if p["roll_abs"] is not None and 0.5 <= p["roll_abs"] <= 2
           and (p.get("roll_dir_agree") or 0) < 0.3]
    info["n_ok"], info["n_rev"] = len(ok), len(rev)
    # 11-25 grok q07185: 轮子绕竖直/前后轴翻滚(axis_vs_normal 89.5°, 累计 1580°), 以前因 cls=free 落到 no_spin/static。
    # 只在车在走、且没有一个轮子滚对时判(不改 pass/pass_spin; 万向脚轮本来就绕竖直轴转, 名字排除)
    wrong = [p for p in W if p["cls"] in ("spin", "free") and p["spin_abs"] >= 360 and (p.get("axis_vs_normal") or 0) >= 70
             and p["ext"][2] < 0.5 * p["ext"][0] and not re.search(r"caster|castor", p["name"], re.I)]
    # 没找到宿主的自由轮(整车在世界里走, 车架与轮不接触, grok q07185): 用它在世界系的质心位移(自身尺寸倍数)代替宿主行程
    if wrong and not ok and (moves or any(p.get("host") is None and (p.get("centroid_drift") or 0) > 1 for p in wrong)):
        info["wrong_axis"] = [(p["name"], p["axis_vs_normal"], p["spin_abs"]) for p in wrong][:6]
        return "wrong_axis", info
    if ok and rev and moves:      # 一侧对一侧反 (常见于镜像复制的右侧轮), 不算过
        return "mixed", info
    rs = rim_static(ok, parts)
    if rs:                        # 只有光面轮胎在转, 轮毂/辐条不动, 看上去轮子没转
        info["rim_static"] = rs[:6]
        return "rim_static", info
    if ok:
        return "pass", info
    if spin and not moves:
        return "pass_spin", info
    if spin:
        rate = [p for p in spin if p["roll_abs"] is not None and 0.5 <= p["roll_abs"] <= 2]
        return ("reversed" if rate and all((p.get("roll_dir_agree") or 0) < 0.3 for p in rate) else "rate_off"), info
    return ("no_spin" if moves else "static"), info


REASON = {"pass": "measured: wheels roll as the body drives, rotation speed and direction agree", "pass_spin": "measured: wheels spin (body not driving)",
          "wrong_axis": "measured: wheels turn about the wrong axis (axis not perpendicular to the wheel face; like a coin tumbling or flat-spinning), not rolling",
          "reversed": "measured: wheels rotate backwards (rotation speed matches the travel, but the spin direction is opposite the driving direction)",
          "mixed": "measured: some wheels rotate correctly, the others match speed but turn the opposite way",
          "rim_static": "measured: the tyre rolls, but the visible hub/spoke on the same wheel does not follow",
          "rate_off":"measured: wheels spin, but the rotation angle does not match the travel distance / radius (slipping or wrong speed)",
          "no_spin": "measured: the body drives but the wheels do not spin relative to the body", "static": "measured: neither wheels nor body move",
          "no_part": "no identifiable wheel disc in the scene; this item falls back to the VLM"}


def is_spinner_check(c):
    """对称旋转件"是否在转/绕自轴转"条目: item id 点名 fan/propeller/rotor/turbine/windmill/impeller, 描述说的是转;
    只收 subject/path/presence (起动时序/加减速/停住等 timing/state 仍归 VLM). 车轮条目优先, 不重复。"""
    if is_wheel_check(c) or not SPIN_PART.search(c.get("id", "")):
        return False
    if c.get("kind") not in (None, "subject", "path", "presence"):
        return False
    t = re.sub(r"\b(not|rather than|instead of|no)\b[^.,;]*", "", c.get("desc_en") or c.get("desc") or c["id"], flags=re.I)
    return bool(SPIN_MOTION.search(t))


def spinner_verdict(parts):
    """对称旋转件: 取刚体的 spinner 部件, 看累计自转. net = |有符号净转角| (持续单向转 -> 随路径累积, 多圈也不混叠),
    path = 累计绝对转角, turn = 单帧最大相对转角.
      net >= 45          -> spin_pass (确实在转)
      path <= 15 且 turn <= 8 -> spin_static (基本没动)
      其余 (小幅/来回摆动量不清) -> ambiguous (留 VLM)
    """
    S = [p for p in parts if p.get("role") == "spinner" and (p.get("rigid_rms") or 0) <= 0.08
         and p.get("spin_abs") is not None]
    if not S:
        return "no_part", {}
    net = max(abs(p.get("spin_signed") or 0) for p in S)
    path = max(p.get("spin_abs") or 0 for p in S)
    turn = max(p.get("max_angle") or 0 for p in S)
    axes = [p.get("axis_dev") for p in S if p.get("axis_dev") is not None]
    info = {"n_parts": len(S), "net": round(net, 1), "path": round(path, 1), "turn": round(turn, 1),
            "axis_dev": (min(axes) if axes else None), "parts": [p["name"] for p in S][:8]}
    if net >= 45:
        return "spin_pass", info
    if path <= 15 and turn <= 8:
        return "spin_static", info
    return "ambiguous", info


def check(qid, cdir, rubric):
    chk = rubric.get("cases", {}).get(qid, {}).get("anim_checks") or []
    wchk = [c for c in chk if is_wheel_check(c)]
    schk = [c for c in chk if is_spinner_check(c)]
    if not wchk and not schk:
        return {"checks": {}, "note": "this task has no wheel-roll / rotary-part item"}
    blend = os.path.join(cdir, "model_orig.blend")
    if not os.path.isfile(blend):
        blend = os.path.join(cdir, "model.blend")
    out = os.path.join(cdir, "mech.json")
    r = subprocess.run([BLENDER, "--background", blend, "--python", os.path.join(EENV, "mech_probe.py"), "--", out],
                       capture_output=True, text=True, timeout=1800)
    if r.returncode != 0 or not os.path.isfile(out):
        return {"error": "mech_probe rc=%s: %s" % (r.returncode, (r.stdout + r.stderr)[-300:])}
    probe = json.load(open(out))
    parts = probe["parts"]
    checks, res = {}, {"probe_seconds": probe.get("seconds")}
    if wchk:
        wrule, winfo = wheel_verdict(parts)
        checks.update({c["id"]: RULE_V.get(wrule) for c in wchk})
        res.update(rule=wrule, reason=REASON[wrule], info=winfo)
    if schk:
        srule, sinfo = spinner_verdict(parts)
        checks.update({c["id"]: SPIN_V.get(srule) for c in schk})   # None(no_part/ambiguous) -> 该条沿用 VLM
        res["spinner"] = {"rule": srule, "reason": SPIN_REASON[srule], "info": sinfo}
        if not wchk:                        # 纯旋转件题: 顶层 rule 用旋转件口径 (不在 MECH_FLAWED, 不压可用性)
            res.update(rule=srule, reason=SPIN_REASON[srule], info=sinfo)
    res["checks"] = checks
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--slug", required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--qid", required=True)
    ap.add_argument("--rubric", default=os.path.join(EENV, "rubric.json"))
    ap.add_argument("--out")
    a = ap.parse_args()
    try:
        res = check(a.qid, os.path.join(a.root, a.qid), json.load(open(a.rubric, encoding="utf-8")))
    except Exception as e:  # noqa: BLE001
        res = {"error": repr(e)[:300]}
    out = a.out or os.path.join(EENV, "mech_verdicts_%s.json" % a.slug)
    json.dump({"_doc": __doc__.strip().splitlines()[0], "levels": RULE_V, "cases": {a.qid: res}},
              open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("mech_check %s: %s" % (a.qid, res.get("error") or res.get("rule") or res.get("note")))
    sys.exit(3 if res.get("error") else 0)


if __name__ == "__main__":
    main()
