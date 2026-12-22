#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""渲染空帧门禁: 扫一个 root 下每题的 eval_render/view_*.png。
   空帧 = 4 视角逐字节相同, 或所有视角灰度标准差 < 2(纯底色)。
   有 4 视角却是空帧, 几乎一定是取景/相机/渲染设置的问题(相机远裁剪、取景框住了千米级地台等),
   而不是模型什么都没建 —— 放进判官会被记成"模型交付为空"。发现即非 0 退出。
   audit 已判 ok=false(blend 打不开/无网格)的题不在此列: 那是模型的真实失败, 走原有门禁。
用法: python3 check_renders.py <root> [<root> ...]
"""
import glob, hashlib, json, os, sys
import numpy as np
from PIL import Image

STD_MIN = 2.0

def blank_cases(root):
    bad = []
    for d in sorted(glob.glob(os.path.join(root, "q*/"))):
        qid = os.path.basename(d.rstrip("/"))
        fs = sorted(glob.glob(os.path.join(d, "eval_render", "view_*.png")))
        if len(fs) < 4:
            continue
        try:
            if json.load(open(os.path.join(d, "audit.json"))).get("ok") is False:
                continue
        except Exception:
            pass
        same = len({hashlib.md5(open(f, "rb").read()).hexdigest() for f in fs}) == 1
        sd = max(float(np.asarray(Image.open(f).convert("L"), dtype=float).std()) for f in fs)
        if same or sd < STD_MIN:
            bad.append((qid, same, round(sd, 2)))
    return bad

if __name__ == "__main__":
    if sys.argv[1] == "--json":          # 供 eval_pipeline(系统 python 无 numpy/PIL)经 venv 子进程调用
        print(json.dumps(blank_cases(sys.argv[2])))
        sys.exit(0)
    rc = 0
    for root in sys.argv[1:]:
        bad = blank_cases(root)
        print("%s: 空帧 %d 题 %s" % (root, len(bad), bad))
        rc |= 1 if bad else 0
    sys.exit(rc)
