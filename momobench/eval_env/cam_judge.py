#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""L7 画面质量/运镜(V3.1.7): 评模型自己交付的 mp4 好不好看, 与 video_check(是不是这个场景)互补。
其它 L7 维度看评测方从 .blend 重渲的帧(统一打光), 看不到模型自己的灯光、相机与成片质量; 本维度只看成片。
做法: 选 video_check 判定的那段 mp4(没有就取最大的), 均匀抽 24 帧拼两张 4×3 接触表; 另用 8 fps、128 px 灰度全片解码,
算确定性指标: 曝光(过暗/过曝像素占比)、空白帧、相邻帧突变(跳切)、全局平移的来回翻转(抖动)。
VLM 判官 3 票给 camera 档位 0-4 + 封闭缺陷码, 计分取票均值 / 4。没有可用 mp4 -> N/A(已由视频一致性因子处罚, 不重复扣)。
用法: cam_judge.py --slug S --root ROOT --qid Q --submission DIR [--model M] [--votes 3] [--out FILE]"""
import os, sys, json, re, time, subprocess, tempfile, argparse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vlm_judge import EENV, DEFAULT_MODEL, INSTR_PATH, vote_call, JUDGE_VOTES   # noqa: E402
from video_check import probe, find_videos, b64                               # noqa: E402

MAX_LEVEL = 4
N_SAMPLE = 24
DENSE_FPS, DENSE_W = 8, 128
FAST_PAN = 0.2      # 画宽/秒 (全片中位数): 5 秒内整幅画面换掉一遍。实测 68 段成片: gpt-5.6-sol.cc q04618 0.32, 其余 <= 0.062
DEFECTS = ["CM_FRAMING", "CM_LOST", "CM_EXPOSURE", "CM_SHAKE", "CM_JUMP", "CM_CLIP", "CM_MOVE", "CM_QUALITY"]

SYSTEM = """You are the cinematography reviewer of a finished 3D animation clip. The model under test built a scene in Blender from a text instruction, set up its own camera and lights, and rendered this mp4.
You judge only this clip's **image quality and camera work**, not the quality of the modeling, nor whether the motion matches the instruction (other reviewers handle that).
You receive: the instruction, 24 frames uniformly sampled from the mp4 (two 4×3 contact sheets, row-major, the time in seconds at the top-left of each cell), and deterministic metrics computed from decoding the whole clip.

One dimension camera, 0-4 (integer):
 4 = subject always clear, composition proper (not cropped, not too small, not stuck in a corner); exposure normal, light and dark distinguishable; camera work steady and purposeful;
     the camera moves named by the instruction (orbit/tracking/push-pull/close-up, etc.) are achieved; image clean
 3 = overall good, one minor flaw: momentary poor composition, slight under/over-exposure, one or two unnecessary jumps, slight noise
 2 = one obvious problem: subject too small or partly out of frame for a long time, clearly too dark/overexposed, obvious shake or multiple sudden changes, a required camera move missing, obvious noise/low resolution
 1 = several obvious problems, the subject is unclear most of the time
 0 = the subject is basically invisible: dark/overexposed/blank throughout, or the subject is not in frame
Defect codes (at least one when level <4):
 CM_FRAMING poor composition (subject cropped/too small/in a corner/occluded by foreground) | CM_LOST subject out of frame or blocked for a long time | CM_EXPOSURE too dark/overexposed/color-cast until unreadable
 CM_SHAKE camera shake or turning too fast (metric fast_pan=true: whole-clip median pan >= 0.2 frame-widths/second) | CM_JUMP unexpected camera jump/cut/frozen frame | CM_CLIP camera enters an object or the near-clip plane cuts geometry
 CM_MOVE a camera move required by the instruction is missing or wrong | CM_QUALITY poor quality (severe noise, low resolution, compression blocks, grey/pink untextured models, incomplete render)
Judging principles:
- When the instruction requires no camera move, a fixed camera with clear composition can get 4; do not deduct just because "the camera didn't move".
- Intentional edits (instruction wants multiple cameras/shot breakdown) do not count as CM_JUMP. A brief title card at the start/end does not deduct; only when it takes most of the duration does it count as a problem.
- fast_pan=true means the camera scans/turns fast for the whole clip and the viewer can't see the subject clearly — mark at least CM_SHAKE, camera no higher than 2.
- Metrics are clues: a high dark/bright pixel share in exposure must be confirmed against the image; the time points listed in cuts must be checked for a real jump in the corresponding cell; a high flip ratio in shake is a shake clue.
- Rely only on the image and metrics; if you can't see it, treat it as not achieved.
Another dimension craft (shot design/narrative, 0-2, scored separately from camera; high craft does not loosen camera):
 2 = clear shot design in service of the action: multiple cameras switched purposefully (wide to establish -> close-up for key action), tracking the subject,
     or pushing in at key moments, with cut points matching the action's rhythm
 1 = some design: camera work/cuts purposeful but incomplete, or a single camera whose framing and movement are clearly designed (e.g. slow push, orbit showing the whole action)
 0 = default framing: a single fixed camera or a casual camera, no discernible shot design
craft only asks "does it use the camera to make this action clear"; it is still judged when the instruction requires no camera move; chaotic/purposeless cuts do not count as design.
Output only one JSON, no other text:
{"camera": {"level": 0-4, "defects": [..], "craft": 0-2, "reason": "one or two sentences, cite a specific time point"}}"""
PSHA = __import__("hashlib").sha256(SYSTEM.encode("utf-8")).hexdigest()[:16]


def dense_metrics(path, dur):
    """8 fps, 宽 128 灰度全片解码 -> 曝光 / 空白 / 突变 / 抖动指标。"""
    import numpy as np
    h = 72
    cmd = ["ffmpeg", "-v", "error", "-i", path, "-vf", "fps=%d,scale=%d:%d" % (DENSE_FPS, DENSE_W, h),
           "-f", "rawvideo", "-pix_fmt", "gray", "-"]
    try:
        raw = subprocess.run(cmd, capture_output=True, timeout=600).stdout
    except Exception as e:  # noqa: BLE001
        return {"error": repr(e)[:120]}
    n = len(raw) // (DENSE_W * h)
    if n < 4:
        return {"error": "decoded %d frames" % n}
    G = np.frombuffer(raw[:n * DENSE_W * h], np.uint8).reshape(n, h, DENSE_W).astype(np.float32) / 255.0
    t = lambda i: round(i / DENSE_FPS, 2)   # noqa: E731
    dark = (G < 0.04).mean((1, 2))
    bright = (G > 0.96).mean((1, 2))
    blank = [t(i) for i in range(n) if G[i].std() < 0.015]
    d = np.abs(np.diff(G, axis=0)).mean((1, 2))
    med = float(np.median(d))
    cuts = [t(i + 1) for i in np.where(d > max(6 * med, 0.06))[0]][:12]
    # 全局平移: 相邻帧相位相关峰值位置(整像素); 抖动 = 位移方向逐帧翻转(两步都 > 1.5 px, 即 >1.2% 画宽/0.125 s)的比例。
    # ±1 px 是整像素量化与主体起伏的噪声(实测平稳跟拍片段 ±1 px 来回占 60%), 不计。
    win = np.outer(np.hanning(h), np.hanning(DENSE_W)).astype(np.float32)
    F = np.fft.rfft2((G - G.mean((1, 2), keepdims=True)) * win)
    shifts = []
    for i in range(n - 1):
        R = F[i + 1] * np.conj(F[i])
        r = np.fft.irfft2(R / (np.abs(R) + 1e-6), s=(h, DENSE_W))
        y, x = np.unravel_index(int(np.argmax(r)), r.shape)
        shifts.append((x if x <= DENSE_W // 2 else x - DENSE_W, y if y <= h // 2 else y - h))
    S = np.array(shifts, np.float32)
    mag = np.linalg.norm(S, axis=1)
    sig = (mag[:-1] > 1.5) & (mag[1:] > 1.5)
    rev = sig & ((S[:-1] * S[1:]).sum(1) < 0)
    shake = round(float(rev.sum() / sig.sum()), 3) if sig.sum() >= 6 else 0.0
    return {"n_frames": n, "fps": DENSE_FPS, "duration": dur,
            "dark_share_median": round(float(np.median(dark)), 3), "bright_share_median": round(float(np.median(bright)), 3),
            "luma_median": round(float(np.median(G.mean((1, 2)))), 3), "blank_seconds": blank[:20], "n_blank": len(blank),
            "cuts": cuts, "median_step": round(med, 4), "pan_steps_over_1.5px": int((mag > 1.5).sum()),
            "shake_reversal_ratio": shake,
            # 11-25: 画面整体平移速度(画宽/秒)。gpt-5.6-sol.cc q04618 5 秒绕场一圈, 判官写"运镜平稳", 人看是镜头转得太猛
            "pan_speed_median": round(float(np.median(mag)) / DENSE_W * DENSE_FPS, 3),
            "fast_pan": bool(float(np.median(mag)) / DENSE_W * DENSE_FPS >= FAST_PAN)}


def sample_sheets(path, dur, td):
    """均匀抽 N_SAMPLE 帧, 每 12 帧一张 4×3 接触表, 左上角写时间。"""
    from PIL import Image, ImageDraw
    fr = []
    for i in range(N_SAMPLE):
        t = dur * (i + 0.5) / N_SAMPLE
        fp = os.path.join(td, "c%02d.png" % i)
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", "%.3f" % t, "-i", path, "-frames:v", "1",
                        "-vf", "scale=360:-2", fp], capture_output=True, timeout=120)
        if os.path.exists(fp):
            fr.append((t, Image.open(fp).convert("RGB")))
    sheets = []
    for s in range(0, len(fr), 12):
        part = fr[s:s + 12]
        w, h = 360, max(im.size[1] for _, im in part)
        S = Image.new("RGB", (w * 4, h * 3), (20, 20, 20))
        for k, (t, im) in enumerate(part):
            x, y = (k % 4) * w, (k // 4) * h
            S.paste(im, (x, y))
            ImageDraw.Draw(S).rectangle([x, y, x + 2, y + h], fill=(255, 255, 255))
            ImageDraw.Draw(S).text((x + 6, y + 6), "%.1fs" % t, fill=(255, 230, 0))
        sheets.append(("mp4 sample frames %d/%d (%.1fs..%.1fs)" % (s // 12 + 1, (len(fr) + 11) // 12, part[0][0], part[-1][0]),
                       b64(S, 1440)))
    return sheets, len(fr)


def parse(text):
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m:
        return None
    try:
        d = json.loads(m.group(0)).get("camera")
    except Exception:
        return None
    if not isinstance(d, dict):
        return None
    lv = d.get("level")
    if isinstance(lv, bool) or not isinstance(lv, int) or not 0 <= lv <= MAX_LEVEL:
        return None
    df = [c for c in (d.get("defects") or []) if c in DEFECTS] if lv < MAX_LEVEL else []
    cr = d.get("craft")
    if isinstance(cr, bool) or not isinstance(cr, int) or not 0 <= cr <= 2:
        return None
    return {"level": lv, "defects": df, "craft": cr, "reason": str(d.get("reason", ""))[:300]}


def aggregate(parsed):
    lv = sorted(p["level"] for p in parsed)[(len(parsed) - 1) // 2]
    cnt = {}
    for p in parsed:
        for c in set(p["defects"]):
            cnt[c] = cnt.get(c, 0) + 1
    rep = next(p for p in parsed if p["level"] == lv)
    return {"applicable": True, "level": lv, "score": round(lv / MAX_LEVEL, 4), "votes": [p["level"] for p in parsed],
            "craft_votes": [p["craft"] for p in parsed],
            "defects": sorted(c for c, n in cnt.items() if n * 2 > len(parsed)) if lv < MAX_LEVEL else [],
            "reason": rep["reason"]}


def pick_video(slug, qid, sub):
    vids = find_videos(sub)
    try:
        vv = json.load(open(os.path.join(EENV, "video_verdicts_%s.json" % slug), encoding="utf-8"))
        ch = ((vv.get("cases") or {}).get(qid) or {}).get("chosen")
    except Exception:  # noqa: BLE001
        ch = None
    for n, p in vids:
        if n == ch:
            return n, p
    return vids[0] if vids else (None, None)


def judge(slug, qid, sub, model, votes):
    name, path = pick_video(slug, qid, sub)
    if not path:
        return {"required": True, "camera": None, "reason": "no mp4 in the delivery directory (penalized by the video-consistency factor, this dimension is N/A)"}
    info = probe(path)
    if not info["ok"]:
        return {"required": True, "camera": None, "file": name, "reason": "video unusable: " + info["why"]}
    dm = dense_metrics(path, info["duration"])
    with tempfile.TemporaryDirectory() as td:
        imgs, nf = sample_sheets(path, info["duration"], td)
    if nf < 6:
        return {"required": True, "camera": None, "file": name, "reason": "video does not decode enough frames (%d)" % nf}
    try:
        instr = json.load(open(INSTR_PATH, encoding="utf-8")).get(qid, "")
    except Exception:  # noqa: BLE001
        instr = ""
    txt = "\n".join(["# instruction (%s)" % qid, instr.strip(), "",
                     "# video %s: %sx%s, %s fps, %.1f s, codec %s" % (name, info.get("w"), info.get("h"), info.get("fps"),
                                                                   info["duration"], info.get("codec")),
                     "# whole-clip deterministic metrics (%d fps grayscale decode)" % DENSE_FPS,
                     json.dumps(dm, ensure_ascii=False), "", "Output the JSON according to the system instructions."])
    parsed, errs = vote_call(model, qid, imgs, txt, parse, system=SYSTEM, votes=votes)
    if not parsed:
        return {"required": True, "camera": None, "file": name, "error": "all_votes_failed " + " | ".join(errs)[:300]}
    agg = aggregate(parsed)
    if dm.get("fast_pan") and agg["level"] > 2:     # 确定性上限: 全片持续快速转镜 = 明显运镜问题(档位 2)
        agg.update(level=2, score=round(2 / MAX_LEVEL, 4), defects=sorted(set(agg["defects"]) | {"CM_SHAKE"}),
                   capped="fast_pan")
    return {"required": True, "file": name, "camera": agg, "metrics": dm, "vote_errors": errs}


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
    t0 = time.time()
    res = judge(a.slug, a.qid, a.submission, a.model, a.votes)
    res["seconds"] = round(time.time() - t0, 1)
    out = a.out or os.path.join(EENV, "cam_verdicts_%s.json" % a.slug)
    doc = {"_doc": "L7 image quality / camera work: only looks at the mp4 the model delivered, 24-frame contact sheets + whole-clip deterministic metrics, %d votes, levels 0-4; rubric in cam_judge.py"
                   % a.votes, "max_level": MAX_LEVEL, "prompt_sha": PSHA, "cases": {a.qid: res}}
    json.dump(doc, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    c = res.get("camera")
    print("camera %s -> %s %s (%.0fs)" % (a.qid, c and c["level"], c and c["votes"], res["seconds"]), flush=True)
    sys.exit(3 if res.get("error") else 0)


if __name__ == "__main__":
    main()
