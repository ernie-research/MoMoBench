#!/usr/bin/env python3
"""视频一致性检查(V3.1.6): 模型交付的 .mp4 是不是「这个 .blend 场景的这段动画」。
题面都要求交 mp4, 但其余各层只评 .blend; mp4 可能是标题卡、静态图、别的场景, 或与场景对不上。
做法: 每个 mp4(按内容去重, 最多 3 个)均匀抽 12 帧拼成接触表; 参照 = 动画层从 .blend 用模型相机渲出的
24 帧接触表(anim/sheet_*.png) + 评测四视角(eval_render/)。VLM 判官(3 票, temperature 0)定三档,
多个视频取最好的一档。确定性规则: 没有 mp4 / 打不开 / 时长 < 1 秒 / 画面全程不动 -> 不一致档(不调用判官)。
档位 -> 乘法因子(与穿模、可用性、共面并列): consistent 1.0 / partial 0.95 / inconsistent 0.85。
用法: video_check.py --slug S --root ROOT --qid Q --submission DIR [--model M] [--votes 3] [--out FILE]"""
import os, sys, json, glob, hashlib, subprocess, tempfile, argparse, base64, io, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vlm_judge import EENV, DEFAULT_MODEL, vote_call, JUDGE_VOTES   # noqa: E402

LEVELS = {"consistent": 1.0, "partial": 0.95, "inconsistent": 0.85}
ORDER = ["inconsistent", "partial", "consistent"]
N_FRAMES = 12
SUB_ROOT = "/workspace/exports"

SYSTEM = (
    "You are the video-consistency judge of a 3D animation evaluation. The model under test built a scene (.blend) in Blender and rendered an mp4 from this scene as the instruction requires."
    "You must judge: is this mp4 the animation of this .blend scene?\n"
    "The reference images given to you are all rendered by the evaluator directly from the .blend: four static views (uniform lighting, neutral background) and an animation contact sheet (using the model's own in-scene camera,"
    "uniformly sampled over the timeline, ordered left-to-right then top-to-bottom in time). The images to judge are 12 frames uniformly sampled from the mp4.\n"
    "None of the following differences **counts as inconsistent**: different camera/shot/scene framing, different lighting/background/color grading, different render engine and quality, different resolution and aspect ratio,"
    "different duration and speed, the video only captures a portion of the animation, overlaid subtitles or titles (as long as the scene dominates the image).\n"
    "Three tiers:\n"
    "- consistent: the video shows the same scene (subject form, parts, material colors, layout match), and the same motion as the .blend animation is visible"
    "(if the .blend itself has no animation, it suffices that the scene in the video matches the reference).\n"
    "- partial: it is the same scene but the motion doesn't match (e.g. the .blend is moving while the video is basically static, or the motion in the video isn't in the .blend),"
    "or most of the video is a title card/text/black screen with only a brief scene image, or the scene matches only partly (subject clearly altered/missing large chunk).\n"
    "- inconsistent: the video is not this scene (another object/scene/generic footage), or the whole thing is a title card, text, chart, solid color, or a single static image.\n"
    "Judge only from the images; when evidence is insufficient take the lower tier. Reason briefly first, and output only JSON on the last line:"
    '{"level":"consistent|partial|inconsistent","reason":"one or two sentences naming what does/does not match"}'
)


def probe(p):
    try:
        r = subprocess.run(["ffprobe", "-v", "error", "-print_format", "json", "-show_streams", "-show_format", p],
                           capture_output=True, text=True, timeout=60)
        j = json.loads(r.stdout or "{}")
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "why": "ffprobe failed %r" % (e,)}
    vs = [s for s in j.get("streams", []) if s.get("codec_type") == "video"]
    if not vs:
        return {"ok": False, "why": "no video stream (file corrupted or not a video)"}
    try:
        dur = float(j.get("format", {}).get("duration") or vs[0].get("duration") or 0)
    except ValueError:
        dur = 0.0
    info = {"ok": True, "duration": round(dur, 2), "w": vs[0].get("width"), "h": vs[0].get("height"),
            "fps": vs[0].get("avg_frame_rate"), "codec": vs[0].get("codec_name")}
    if dur < 1.0:
        info.update(ok=False, why="duration %.2f s < 1 s" % dur)
    return info


def frames(p, dur, td):
    from PIL import Image
    out = []
    for i in range(N_FRAMES):
        t = dur * (i + 0.5) / N_FRAMES
        fp = os.path.join(td, "v%02d.png" % i)
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", "%.3f" % t, "-i", p, "-frames:v", "1",
                        "-vf", "scale=360:-2", fp], capture_output=True, timeout=120)
        if os.path.exists(fp):
            out.append((t, Image.open(fp).convert("RGB")))
    return out


def is_static(fr):
    import numpy as np
    g = [np.asarray(im.convert("L").resize((64, 64)), dtype=np.float32) for _, im in fr]
    # 只认"真的一动不动": 平均差 < 0.05 且没有任何像素变化超过 8 级(编码噪声)。
    # 轻微运动(纸片被风吹, 平均差 ~0.6 但局部 59 级)要交给判官, 不能在这里判掉。
    return len(g) >= 2 and max(float(np.abs(x - g[0]).mean()) for x in g[1:]) < 0.05 \
        and max(float(np.abs(x - g[0]).max()) for x in g[1:]) <= 8


def sheet(fr):
    from PIL import Image, ImageDraw
    w = 360
    h = max(im.size[1] for _, im in fr)
    S = Image.new("RGB", (w * 4, h * 3), (20, 20, 20))
    for k, (t, im) in enumerate(fr):
        x, y = (k % 4) * w, (k // 4) * h
        S.paste(im, (x, y))
        ImageDraw.Draw(S).text((x + 6, y + 6), "%.1fs" % t, fill=(255, 230, 0))
    return S


def b64(im, maxw=1440):
    if im.size[0] > maxw:
        im = im.resize((maxw, int(im.size[1] * maxw / im.size[0])))
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return base64.b64encode(buf.getvalue()).decode()


def find_videos(sub):
    """交付目录里的 mp4: 软链接按交付目录解析(常见指向 /workspace/exports/...); 按内容去重, 大的优先, 最多 3 个。"""
    seen, out = set(), []
    for p in sorted(glob.glob(os.path.join(sub, "**", "*"), recursive=True)):
        if not p.lower().endswith((".mp4", ".m4v", ".mov")):
            continue
        q = p
        if os.path.islink(p):
            t = os.readlink(p)
            if t.startswith(SUB_ROOT + "/"):
                t = os.path.join(sub, t[len(SUB_ROOT) + 1:])
            q = t if os.path.isabs(t) else os.path.join(os.path.dirname(p), t)
        if not os.path.isfile(q) or os.path.getsize(q) == 0:
            continue
        h = hashlib.sha256(open(q, "rb").read()).hexdigest()
        if h in seen:
            continue
        seen.add(h)
        out.append((os.path.relpath(p, sub), q))
    out.sort(key=lambda x: -os.path.getsize(x[1]))
    return out[:3]


def refs(cdir):
    from PIL import Image
    imgs = []
    vs = [os.path.join(cdir, "eval_render", "view_%03d.png" % a) for a in (45, 135, 225, 315)]
    vs = [v for v in vs if os.path.exists(v)]
    if vs:   # 四视角拼成 2x2 一张, 省 token
        S = Image.new("RGB", (1024, 1024), (40, 40, 40))
        for k, v in enumerate(vs):
            S.paste(Image.open(v).convert("RGB").resize((512, 512)), ((k % 2) * 512, (k // 2) * 512))
        imgs.append(("reference · .blend four static views (2x2)", b64(S, 1024)))
    for i, s in enumerate(sorted(glob.glob(os.path.join(cdir, "anim", "sheet_*.png")))):
        imgs.append(("reference · .blend animation contact sheet %d (model camera, left-to-right then top-to-bottom in time)" % (i + 1), b64(Image.open(s).convert("RGB"))))
    return imgs


def parse(txt):
    import re
    m = re.findall(r"\{[^{}]*\"level\"[^{}]*\}", txt or "")
    if not m:
        return None
    try:
        j = json.loads(m[-1])
    except Exception:
        return None
    return j if j.get("level") in LEVELS else None


def judge_video(qid, model, votes, cdir, anim_meta, name, path):
    info = probe(path)
    v = {"file": name, **{k: info.get(k) for k in ("duration", "w", "h", "fps", "codec")}}
    if not info["ok"]:
        return dict(v, level="inconsistent", reason="video unusable: " + info["why"], deterministic=True)
    with tempfile.TemporaryDirectory() as td:
        fr = frames(path, info["duration"], td)
        if len(fr) < 3:
            return dict(v, level="inconsistent", reason="video does not decode to frames", deterministic=True)
        if is_static(fr):
            return dict(v, level="inconsistent", reason="video image is static throughout (static image/title card)", deterministic=True)
        imgs = refs(cdir) + [("to judge · %d frames uniformly sampled from mp4 (%s, %.1f s)" % (len(fr), name, info["duration"]), b64(sheet(fr)))]
    note = ". The .blend has no animation itself (single-frame scene); just judge whether the video image is this scene." if anim_meta.get("static_scene") else ""
    parsed, errs = vote_call(model, qid, imgs, "Judge whether this mp4 is consistent with this .blend scene/animation." + note, parse,
                             system=SYSTEM, votes=votes)
    if not parsed:
        return dict(v, level=None, error="all_votes_failed " + " | ".join(errs)[:300])
    lv = sorted((p["level"] for p in parsed), key=ORDER.index)
    med = lv[len(lv) // 2]
    rep = next(p for p in parsed if p["level"] == med)
    return dict(v, level=med, votes=[p["level"] for p in parsed], reason=rep.get("reason", ""))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--slug", required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--qid", required=True)
    ap.add_argument("--submission", required=True)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--votes", type=int, default=JUDGE_VOTES)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    cdir = os.path.join(a.root, a.qid)
    mp = os.path.join(cdir, "anim.json")
    meta = json.load(open(mp)) if os.path.exists(mp) else {}
    vids = find_videos(a.submission)
    t0 = time.time()
    if not vids:
        res = {"sev": "inconsistent", "factor": LEVELS["inconsistent"], "videos": [],
               "reason": "no usable mp4 in the delivery directory", "deterministic": True}
    else:
        js = [judge_video(a.qid, a.model, a.votes, cdir, meta, n, p) for n, p in vids]
        ok = [j for j in js if j.get("level")]
        if not ok:
            res = {"sev": None, "factor": None, "videos": js, "error": "all judges failed"}
        else:
            best = max(ok, key=lambda j: ORDER.index(j["level"]))
            res = {"sev": best["level"], "factor": LEVELS[best["level"]], "videos": js,
                   "chosen": best["file"], "reason": best.get("reason", "")}
    res["seconds"] = round(time.time() - t0, 1)
    out = a.out or os.path.join(EENV, "video_verdicts_%s.json" % a.slug)
    doc = {"_doc": "video consistency: is the mp4 the animation of this .blend scene; three tiers consistent 1.0 / partial 0.95 / inconsistent 0.85, "
                   "multiple videos take the best tier; none/unopenable/<1s/static throughout = inconsistent; rubric in video_check.py",
           "levels": LEVELS, "cases": {a.qid: res}}
    json.dump(doc, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("video %s -> %s factor=%s %s (%.0fs)" % (a.qid, res.get("sev"), res.get("factor"),
                                                   res.get("chosen", ""), res["seconds"]), flush=True)
    sys.exit(0 if res.get("factor") is not None else 3)


if __name__ == "__main__":
    main()
