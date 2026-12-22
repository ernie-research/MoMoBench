# -*- coding: utf-8 -*-
"""评测侧渲染重试阶梯 (渲染脚本用 RENDER_RUNG 环境变量读取当前档)。

只纠正**评测方自己**的问题 —— 取景/裁剪/渲染设置/合成器与设备 —— 不碰被评测场景的几何、材质、灯光
(评测方不修改被测提交物)。每一档都写进 render_attempts.json,
最终报告里带着 rung 一起披露, 判官和人都能看到"这张图是第几档才渲出来的"。

  rung 0  原流程: 分类环境件 + 主体分位取景 (旧口径, 命中者成像不变)
  rung 1  稳妥取景: 全部可渲染 mesh 的世界包围盒角点取景, 不隐藏任何物体, 远裁剪放到 10 倍距离、近裁剪压到 1mm
  rung 2  降级渲染: 在 rung 1 之上关合成器/序列器、开 Simplify(细分上限 1)、采样 <=16 —— 解决超时/OOM/合成器崩溃
  rung 3  离群物体不参与取景: 在 rung 1 之上, 包围盒最大边超过第 90 分位物体 10 倍的单个物体(散飞的顶点、
          落出房间几百米的粒子流)不进取景框, 但照常渲染; 不降级渲染设置
eval_pipeline.step_render 驱动: rung 0 渲出 4 张但是空帧时依次试 rung 1、rung 3, 每档写进 render_attempts.json。
"""
import os

RUNG = int(os.environ.get("RENDER_RUNG", "0") or 0)


def apply_safe_settings(sc, samples):
    """rung 2: 评测侧降级设置, 返回实际采样数。"""
    r = sc.render
    r.use_compositing = False
    r.use_sequencer = False
    r.use_simplify = True
    r.simplify_subdivision_render = 1
    r.simplify_child_particles_render = 0.1
    return min(samples, 16)
