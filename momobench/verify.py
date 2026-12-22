#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""MoMoBench Harbor verifier driver (stdlib only).

Stages one agent deliverable as the single case of the frozen MoMoBench evaluator
(eval_env, V3.1 switches) and turns its total score into /logs/verifier/reward.txt.

  deliverable : <submission>/final.blend (fallback: newest *.blend under <submission>)
  reward      : scores_v31_harbor.json ranking[0].total, in [0, 1]
  missing .blend / unopenable deliverable -> reward 0 (the agent failed the task)
  anything the *verifier* cannot do (no judge key, no rubric, judge down, step crash)
      -> NO reward.txt, detail.json explains (unscored, never a fake 0)
reward.txt is the very last thing written.
"""
import argparse, glob, hashlib, json, os, shutil, subprocess, sys, time

B3 = os.environ.get("B3_HOME", "/opt/b3bench")
EENV = os.path.join(B3, "eval_env")
SLUG = "harbor"
ROOT = os.path.join(B3, "model_runs", SLUG)
BLENDER = os.environ.get("BLENDER_BIN", "/opt/blender/blender")
SAMPLES = "32"
STEPS = []          # [{name, rc, seconds}]
OUT = None


def log(msg):
    print("[b3_verify] " + msg, flush=True)


def write_detail(**kw):
    kw["steps"] = STEPS
    with open(os.path.join(OUT, "detail.json"), "w", encoding="utf-8") as f:
        json.dump(kw, f, ensure_ascii=False, indent=1)


def finish_unscored(reason, **kw):
    log("UNSCORED: " + reason)
    write_detail(status="unscored", reason=reason, **kw)
    sys.exit(3)


def finish_scored(reward, **kw):
    write_detail(status="scored", reward=reward, **kw)
    tmp = os.path.join(OUT, ".reward.tmp")
    with open(tmp, "w") as f:
        f.write("%.4f\n" % reward)
    os.replace(tmp, os.path.join(OUT, "reward.txt"))      # last step
    log("reward = %.4f" % reward)
    sys.exit(0)


def find_blend(sub):
    p = os.path.join(sub, "final.blend")
    if os.path.isfile(p) and os.path.getsize(p) > 0:
        return p
    hits = [h for h in glob.glob(os.path.join(sub, "**", "*.blend"), recursive=True) if os.path.getsize(h) > 0]
    return max(hits, key=os.path.getmtime) if hits else None


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def run(name, cmd, timeout, env=None, check=True):
    """Run one pipeline step; stdout+stderr go to <OUT>/logs/<name>.log."""
    os.makedirs(os.path.join(OUT, "logs"), exist_ok=True)
    t0 = time.time()
    e = dict(os.environ, **(env or {}))
    with open(os.path.join(OUT, "logs", name + ".log"), "wb") as lf:
        for attempt in range(5):   # 11-27: a crash by signal (Blender segfault, kimi q05060) is retried, at most 5 runs
            try:
                rc = subprocess.run(cmd, cwd=EENV, env=e, stdout=lf, stderr=subprocess.STDOUT, timeout=timeout).returncode
            except subprocess.TimeoutExpired:
                rc = 124
            if not (rc < 0 or rc in (134, 139)):
                break
            lf.write(("\n[b3_verify] %s crashed rc=%s, retry %d\n" % (name, rc, attempt + 1)).encode()); lf.flush()
    STEPS.append({"name": name, "rc": rc, "seconds": round(time.time() - t0, 1)})
    log("%s rc=%s %.0fs" % (name, rc, time.time() - t0))
    if check and rc != 0:
        finish_unscored("step_failed:" + name, tail=tail_of(name))
    return rc


def tail_of(name, n=1500):
    try:
        with open(os.path.join(OUT, "logs", name + ".log"), "rb") as f:
            return f.read()[-n:].decode("utf-8", "ignore")
    except OSError:
        return ""


def stage(ds, blend, task):
    """Lay the single case out exactly like model_runs/<slug>/<qid>/model.blend and install its slim data files."""
    qid = task["task_id"]
    shutil.rmtree(ROOT, ignore_errors=True)
    cdir = os.path.join(ROOT, qid)
    os.makedirs(cdir)
    shutil.copyfile(blend, os.path.join(cdir, "model.blend"))
    shutil.copyfile(blend, os.path.join(cdir, "model_orig.blend"))   # untouched original: the animation stage reads this one
    # judged on the ENGLISH query regardless of the language the agent was given
    with open(os.path.join(ds, "query_en.txt"), encoding="utf-8") as f:
        json.dump({qid: f.read().strip()}, open(os.path.join(EENV, "instructions.json"), "w", encoding="utf-8"),
                  ensure_ascii=False, indent=1)
    shutil.copyfile(os.path.join(ds, "rubric.json"), os.path.join(EENV, "rubric.json"))
    wp = os.path.join(ds, "rubric_weights.json")
    json.dump(json.load(open(wp)) if os.path.exists(wp) else {"_meta": {"note": "no weights file: all items default to 2"}},
              open(os.path.join(EENV, "rubric_weights.json"), "w"), ensure_ascii=False, indent=1)
    # V3.1.9: the evaluator-side rubric_patch is merged into each task's rubric.json, nothing is overlaid here
    return cdir


def pipeline(cdir, model, submission):
    py = sys.executable
    votes = os.environ.get("MOMOBENCH_VOTES") or os.environ.get("B3_VOTES", "5")
    workers = os.environ.get("MOMOBENCH_WORKERS") or os.environ.get("B3_WORKERS", "4")
    # 0) final-state copy (V3.1.4): all static stages judge the scene at its final animation frame.
    #    model_orig.blend stays untouched for the animation stage; if this step fails model.blend stays the original.
    tmp = os.path.join(cdir, "model_final.blend")
    rc = run("0_finalize_state", [BLENDER, "--background", os.path.join(cdir, "model_orig.blend"), "--python",
                                  os.path.join(EENV, "finalize_state.py"), "--", tmp,
                                  os.path.join(cdir, "final_state.json")], 900, check=False)
    if rc == 0 and os.path.isfile(tmp) and os.path.getsize(tmp) > 0:
        os.replace(tmp, os.path.join(cdir, "model.blend"))
    # 1) build(skipped)/audit/render_views/clip/L2/VLM image judge/penetration judge/aggregate
    run("1_eval_pipeline", [py, "eval_pipeline.py", "--root", ROOT, "--slug", SLUG, "--cal", "frozen", "--model", model,
                            "--votes", votes, "--workers", workers, "--phase1-workers", "1", "--skip-build",
                            "--no-auto-check"], 4 * 3600)
    # Sequential assets need animation evidence before the single usability vote.
    sys.path.insert(0, EENV)   # 12-08: usability_judge is imported in-process; cwd is /workspace on RLE, so EENV must be on sys.path
    from usability_judge import SEQUENCE_QIDS
    sequence_usability = os.path.basename(cdir) in SEQUENCE_QIDS
    usability_cmd = [py, "usability_judge.py", "--slug", SLUG, "--root", ROOT, "--model", model,
                     "--votes", votes, "--workers", workers]
    if not sequence_usability:
        run("2_usability", usability_cmd, 2 * 3600)
    # 3) spatial audit / deep facts / close-ups (skipped when the audit says the file is unusable, as run_dims.sh does)
    ok = None
    try:
        ok = json.load(open(os.path.join(cdir, "audit.json"))).get("ok")
    except Exception:
        pass
    blend = os.path.join(cdir, "model.blend")
    if ok is not False:
        for name, script in (("3a_spatial", "spatial_audit.py"), ("3b_inspect", "inspect_blend.py"),
                             ("3c_closeups", "render_closeups.py")):
            cmd = [BLENDER, "--background", blend, "--python", os.path.join(EENV, script), "--", cdir]
            if script != "inspect_blend.py":
                cmd.append(SAMPLES)
            run(name, cmd, 3600, check=False)
    # 4) eight-dim judge, 5) 24-frame animation render + judge, 6) V3.1 scoring
    run("4_dim_judge", [py, "dim_judge.py", "--slug", SLUG, "--root", ROOT, "--model", model,
                        "--votes", votes, "--workers", workers], 4 * 3600)
    # 11-28: 4 h -> 8 h. Heavy scenes (ernie q02453: 3.4 h of 5_anim in V3.1.7, V3.1.8 adds the detail pass) hit 4 h every time
    run("5_anim", ["bash", "run_anim.sh", SLUG, "all"], 8 * 3600,
        env={"JUDGE": model, "MOMOBENCH_VOTES": votes, "MOMOBENCH_WORKERS": workers, "ANIM_ALL": "1", "PY": "python3", "ANIM_JOBS": "1"})
    if sequence_usability:
        run("5a_sequence_usability", usability_cmd, 2 * 3600)
    # 5b) video consistency (V3.1.6): is the delivered mp4 this scene's animation? (needs 5_anim's contact sheets)
    run("5b_video", [py, "video_check.py", "--slug", SLUG, "--root", ROOT, "--qid", os.path.basename(cdir),
                     "--submission", submission, "--model", model, "--votes", votes], 2 * 3600)
    # 5c) L7 画面质量/运镜 (V3.1.7): judge the delivered mp4's framing / exposure / camera work
    run("5c_camera", [py, "cam_judge.py", "--slug", SLUG, "--root", ROOT, "--qid", os.path.basename(cdir),
                      "--submission", submission, "--model", model, "--votes", votes], 3600)
    # 5d) 画质乘数 (V3.1.7): deterministic resolution / render-grain tier of the same mp4 cam_judge picked
    run("5d_vquality", [py, "video_quality.py", "--slug", SLUG, "--root", ROOT, "--qid", os.path.basename(cdir),
                        "--submission", submission], 900)
    # 5e) 车轮规则判定 (V3.1.7): 实测车轮滚动, 替换 anim_checks 里车轮条目的 VLM 判定 (无车轮条目的题不开 Blender)
    run("5e_mech", [py, "mech_check.py", "--slug", SLUG, "--root", ROOT, "--qid", os.path.basename(cdir)], 2400)
    # 5e2) 夹爪作业姿态 (2026-11-25): 实测夹爪开合时斜着戳向作业面 -> 夹爪朝向条目判 0 (确定性; 无夹爪朝向条目的题不开 Blender)
    run("5e2_grip", [py, "grip_check.py", "--slug", SLUG, "--root", ROOT, "--qid", os.path.basename(cdir)], 2400)
    # 5e3) 单层纸片件 (2026-11-25): 题面要结实/玩具感且有部件厚度条目时, 实测零厚度单层面片 >= 2 个 -> 厚度条目判 0 (确定性)
    run("5e3_thin", [py, "thin_check.py", "--slug", SLUG, "--root", ROOT, "--qid", os.path.basename(cdir)], 1800)
    # 5f) 动画穿模 (V3.1.7): 采样帧上查运动物体新增的穿插, 近景交 VLM 定级, 并入穿模乘数 (取静态/动画更重的一级)
    run("5f_anim_clip", [py, "anim_clip_check.py", "--slug", SLUG, "--root", ROOT, "--qid", os.path.basename(cdir),
                         "--model", model, "--votes", votes], 5400)
    # 5g) 灯光条目 (V3.1.7): 用模型自己的灯光重渲 24 帧 + .blend 实测灯光曲线, VLM 只重判灯光/发光/明暗条目
    run("5g_light", [py, "light_check.py", "--slug", SLUG, "--root", ROOT, "--qid", os.path.basename(cdir),
                     "--model", model, "--votes", votes], 5400)
    # 5h) 手部钻进钻出 (2026-11-23): 逐帧实测手/手指整块埋进别的件又露出来, 并入穿模乘数并替换 rule=hand_clip 条目 (确定性, 不调 VLM)
    run("5h_hand", [py, "hand_check.py", "--slug", SLUG, "--root", ROOT, "--qid", os.path.basename(cdir)], 2400)
    # 5i) 成片局部变暗 (2026-11-24): 交付 mp4 里某块突然黑一下又恢复; 确定性候选, 有候选才交 VLM 确认, glitch -> 可用性 flawed
    run("5i_dip", [py, "dip_check.py", "--slug", SLUG, "--qid", os.path.basename(cdir), "--submission", submission,
                   "--model", model, "--votes", votes], 3600)
    # 5j) 名字语义兜底 (2026-11-25): 正则没找到的名字条目交文本判官从场景名单里挑同义名 (只有待定条目才调判官)
    run("5j_namesem", [py, "name_sem.py", "--slug", SLUG, "--root", ROOT, "--qid", os.path.basename(cdir),
                       "--model", model, "--votes", votes], 2 * 3600)   # 12-08: 3600 -> 7200 (B3_VOTES=5 sequential votes + deepseek runaway thinking)
    # 5k) 蒙皮/形态键撕扯 (2026-11-25): 逐采样帧比骨骼静息 vs 姿态的边长, 坏边拉长 >= 50 倍且 >= 2 帧 -> 可用性 flawed (确定性)
    run("5k_skin", [py, "skin_check.py", "--slug", SLUG, "--root", ROOT, "--qid", os.path.basename(cdir)], 2000)
    # 5k2) 部件没跟随身体 (2026-11-26): 贴在蒙皮网格上、无绑定无动画的刚体件按最近骨骼预测位置, 掉队候选才渲图交 VLM, defect -> 可用性 flawed
    run("5k2_detach", [py, "detach_check.py", "--slug", SLUG, "--root", ROOT, "--qid", os.path.basename(cdir),
                       "--model", model, "--votes", votes], 5400)
    # 5l) 人形姿态错误 (2026-11-26): 骨骼实测肘膝反折/扭头/挥手掌心反向候选, 有候选才渲近景交 VLM 确认, fault -> 可用性 flawed
    run("5l_pose", [py, "pose_check.py", "--slug", SLUG, "--root", ROOT, "--qid", os.path.basename(cdir),
                    "--model", model, "--votes", votes], 5400)
    # 5m) 布件戳穿上方的顶 (2026-11-26): 门帘/篷布/旗面从屋顶或横梁里戳出, 有候选才渲近景交 VLM 定级, 并入穿模乘数
    run("5m_cloth", [py, "cloth_check.py", "--slug", SLUG, "--root", ROOT, "--qid", os.path.basename(cdir),
                     "--model", model, "--votes", votes], 5400)
    # 5n) 动作完成度 (2026-11-26): 稠密运动时间表 + 动画接触表交 VLM, 逐动作 done/partial/absent, partial/截断 -> 独立乘数
    run("5n_act", [py, "act_check.py", "--slug", SLUG, "--root", ROOT, "--qid", os.path.basename(cdir),
                   "--model", model, "--votes", votes], 5400)
    # 5o) 成片高频闪烁 (2026-11-26): 逐帧扫交付 mp4 找持续来回跳的区域, VLM 区分 z-fighting/阴影痤疮 与正常现象, 与 zfight 取重
    run("5o_flick", [py, "flick_check.py", "--slug", SLUG, "--root", ROOT, "--qid", os.path.basename(cdir),
                     "--submission", submission, "--model", model, "--votes", votes], 5400)
    # 5p) 自定义属性语义兜底 (V3.1.9): has_custom_prop 确定性归一化/别名仍没命中的要求控制, 交文本判官从暴露的控制名里挑等价项
    #     (仅 7 道含 has_custom_prop 的题真正发问; 其余题 pending 为空, 不调判官)
    run("5p_propsem", [py, "prop_sem_check.py", "--slug", SLUG, "--root", ROOT, "--qid", os.path.basename(cdir),
                       "--model", model, "--votes", votes], 3600)
    run("6_score_v31", ["bash", "score_v31.sh", SLUG], 1800, env={"PY": "python3"})


def keep_artifacts(cdir):
    dst = os.path.join(OUT, "case")
    shutil.rmtree(dst, ignore_errors=True)
    skip = shutil.ignore_patterns("*.blend", "*.blend1", "f[0-9][0-9]_*.png")
    shutil.copytree(cdir, dst, ignore=skip)
    for f in glob.glob(os.path.join(EENV, "*_%s*.json" % SLUG)):
        shutil.copy(f, os.path.join(OUT, "case", os.path.basename(f)))


def main():
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--submission", required=True)
    ap.add_argument("--output", required=True)
    a = ap.parse_args()
    OUT = a.output
    os.makedirs(OUT, exist_ok=True)
    task = json.load(open(os.path.join(a.dataset, "task.json"), encoding="utf-8"))
    qid = task["task_id"]
    blend = find_blend(a.submission)
    if not blend:
        # the agent delivered nothing: that IS a score (0), not a verifier failure
        finish_scored(0.0, task_id=qid, reason="no_deliverable",
                      note="no non-empty .blend under %s" % a.submission)
    model = os.environ.get("MOMOBENCH_JUDGE_MODEL") or os.environ.get("B3_JUDGE_MODEL") or os.environ.get("JUDGE_MODEL") or "deepseek-v4.1-flash-1017"
    for ev in ("MOMOBENCH_JUDGE_BASE_URL", "MOMOBENCH_JUDGE_API_KEY"):
        if not os.environ.get(ev):
            finish_unscored("verifier_misconfigured: missing env " + ev, task_id=qid)
    if not os.path.exists(os.path.join(a.dataset, "rubric.json")):
        finish_unscored("no_rubric_for_task (rubric not generated for this qid yet)", task_id=qid)
    cdir = stage(a.dataset, blend, task)
    log("task=%s deliverable=%s judge=%s" % (qid, blend, model))
    pipeline(cdir, model, a.submission)
    sp = os.path.join(EENV, "scores_v31_%s.json" % SLUG)
    try:
        rows = json.load(open(sp))["ranking"]
        row = next(r for r in rows if r["qid"] == qid)
        reward = float(row["total"])
    except Exception as e:
        finish_unscored("cannot_read_score: %r" % (e,), task_id=qid)
    keep_artifacts(cdir)
    keys = ("qid", "label", "gate", "gate_detail", "layer_scores", "total_raw", "total", "usability",
            "clip", "zfight", "video", "vquality", "mech", "grip_rule", "thin_rule", "hand_rule", "dip", "skin", "pose", "edit_detail", "na", "missing")
    finish_scored(max(0.0, min(1.0, reward)), task_id=qid, judge_model=model, deliverable_sha256=sha256(blend),
                  eval_version="V3.1.9",
                  score={k: row.get(k) for k in keys})


if __name__ == "__main__":
    main()
