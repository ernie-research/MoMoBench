#!/bin/bash
# V3.1 打分 = V3 + 判官票取均值 + 骨架实测因子 + 可编辑性实测。只读已有 verdict/facts。用法: score_v31.sh <slug>
set -eu
EENV=/opt/b3bench/eval_env; SLUG=$1; B=/opt/b3bench
if [ "$SLUG" = deepseek ]; then ROOT=$B/sampled_cases; else ROOT=$B/model_runs/$SLUG; fi
PY=${PY:-python3}
# 动画逐条检查 verdict 存在才接入 (旧题库没有 anim_checks, 不生成该文件, 打分口径不变)
ACV=""; [ -f "$EENV/anim_check_verdicts_${SLUG}.json" ] && ACV="$EENV/anim_check_verdicts_${SLUG}.json"
# 视频一致性 verdict(V3.1.6, video_check.py)存在才接入
VV=""; [ -f "$EENV/video_verdicts_${SLUG}.json" ] && VV="$EENV/video_verdicts_${SLUG}.json"
# 画面质量/运镜 verdict(V3.1.7, cam_judge.py)存在才接入
CAMV=""; [ -f "$EENV/cam_verdicts_${SLUG}.json" ] && CAMV="$EENV/cam_verdicts_${SLUG}.json"
# 画质乘数(V3.1.7, video_quality.py, 确定性)存在才接入
VQ=""; [ -f "$EENV/video_quality_${SLUG}.json" ] && VQ="$EENV/video_quality_${SLUG}.json"
# 车轮规则判定(V3.1.7, mech_check.py, 确定性)存在才接入
MECH=""; [ -f "$EENV/mech_verdicts_${SLUG}.json" ] && MECH="$EENV/mech_verdicts_${SLUG}.json"
# 动画穿模(V3.1.7, anim_clip_check.py)存在才接入, 与静态穿模取更重的一级
ACLIP=""; [ -f "$EENV/anim_clip_verdicts_${SLUG}.json" ] && ACLIP="$EENV/anim_clip_verdicts_${SLUG}.json"
LIGHT=""; [ -f "$EENV/light_verdicts_${SLUG}.json" ] && LIGHT="$EENV/light_verdicts_${SLUG}.json"
# 手部钻进钻出(2026-11-23, hand_check.py, 确定性)存在才接入
HAND=""; [ -f "$EENV/hand_verdicts_${SLUG}.json" ] && HAND="$EENV/hand_verdicts_${SLUG}.json"
# 成片局部变暗(2026-11-24, dip_check.py)存在才接入, glitch -> 可用性至少 flawed
DIP=""; [ -f "$EENV/dip_verdicts_${SLUG}.json" ] && DIP="$EENV/dip_verdicts_${SLUG}.json"
# 名字语义兜底(2026-11-25, name_sem.py)存在才接入
NAMESEM=""; [ -f "$EENV/name_sem_${SLUG}.json" ] && NAMESEM="$EENV/name_sem_${SLUG}.json"
# 自定义属性语义兜底(2026-12-07, prop_sem_check.py)存在才接入
PROPSEM=""; [ -f "$EENV/prop_sem_${SLUG}.json" ] && PROPSEM="$EENV/prop_sem_${SLUG}.json"
# 蒙皮/形态键撕扯(2026-11-25, skin_check.py, 确定性)存在才接入, strong -> 可用性至少 flawed
SKIN=""; [ -f "$EENV/skin_verdicts_${SLUG}.json" ] && SKIN="$EENV/skin_verdicts_${SLUG}.json"
# 夹爪作业姿态(2026-11-25, grip_check.py, 确定性)存在才接入
THIN=""; [ -f "$EENV/thin_verdicts_${SLUG}.json" ] && THIN="$EENV/thin_verdicts_${SLUG}.json"
# 人形姿态错误(2026-11-26, pose_check.py, 骨骼候选 + VLM 确认)存在才接入, fault -> 可用性至少 flawed
POSE=""; [ -f "$EENV/pose_verdicts_${SLUG}.json" ] && POSE="$EENV/pose_verdicts_${SLUG}.json"
# 布件戳穿上方的顶(2026-11-26, cloth_check.py, 候选 + VLM 定级)存在才接入, 并入穿模乘数
CLOTH=""; [ -f "$EENV/cloth_verdicts_${SLUG}.json" ] && CLOTH="$EENV/cloth_verdicts_${SLUG}.json"
# 动作完成度(2026-11-26, act_check.py, 时间表 + VLM)存在才接入, 独立乘法因子
ACT=""; [ -f "$EENV/act_verdicts_${SLUG}.json" ] && ACT="$EENV/act_verdicts_${SLUG}.json"
# 成片高频闪烁(2026-11-26, flick_check.py, 逐帧扫 mp4 + VLM)存在才接入, 与 zfight 取重
FLICK=""; [ -f "$EENV/flick_verdicts_${SLUG}.json" ] && FLICK="$EENV/flick_verdicts_${SLUG}.json"
# 部件没跟随身体(2026-11-26, detach_check.py, Blender 候选 + VLM 确认)存在才接入, detached -> 可用性至少 flawed
DETACH=""; [ -f "$EENV/detach_verdicts_${SLUG}.json" ] && DETACH="$EENV/detach_verdicts_${SLUG}.json"
GRIP=""; [ -f "$EENV/grip_verdicts_${SLUG}.json" ] && GRIP="$EENV/grip_verdicts_${SLUG}.json"
SCORE_DETACH=$DETACH SCORE_FLICK=$FLICK SCORE_ACT=$ACT SCORE_CLOTH=$CLOTH SCORE_POSE=$POSE SCORE_THIN=$THIN SCORE_GRIP=$GRIP SCORE_SKIN=$SKIN SCORE_NAMESEM=$NAMESEM SCORE_PROPSEM=$PROPSEM SCORE_ACV=$ACV SCORE_VV=$VV SCORE_CAMV=$CAMV SCORE_VQ=$VQ SCORE_MECH=$MECH SCORE_ACLIP=$ACLIP SCORE_LIGHT=$LIGHT SCORE_HAND=$HAND SCORE_DIP=$DIP \
SCORE_VCOVER=1 SCORE_VOTEMEAN=1 SCORE_NAMES2=1 SCORE_MAT2=1 SCORE_RIGFIX=1 SCORE_RIGQ=1 SCORE_EDIT=1 SCORE_ROOT=$ROOT SCORE_IV=$EENV/image_verdicts_${SLUG}_vlm.json SCORE_CV=$EENV/clip_verdicts_${SLUG}.json \
SCORE_RUBRIC=$EENV/rubric.json SCORE_CAL=$EENV/cal_shared.json SCORE_UV=$EENV/usability_verdicts_${SLUG}.json \
SCORE_DV=$EENV/dim8_verdicts_${SLUG}.json SCORE_AV=$EENV/anim_verdicts_${SLUG}.json \
SCORE_WEIGHTS=$EENV/rubric_weights.json SCORE_OUT=$EENV/scores_v31_${SLUG}.json $PY "$EENV/score_engine.py"
