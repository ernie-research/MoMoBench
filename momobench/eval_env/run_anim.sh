#!/bin/bash
# 动画层: 对"题面要求运动"的 case 采 24 帧渲染 -> 动画判官 -> anim_verdicts_<slug>.json。
# 用法: run_anim.sh <slug> [render|judge|all]     slug=deepseek 时 root=sampled_cases, 其余 root=model_runs/<slug>
# 渲染并发由 ANIM_JOBS 控制 (默认 4); 判官需要 MOMOBENCH_JUDGE_BASE_URL / MOMOBENCH_JUDGE_API_KEY。
set -eu
EENV=/opt/b3bench/eval_env; SLUG=$1; STEP=${2:-all}
B=/opt/b3bench
if [ "$SLUG" = deepseek ]; then ROOT=$B/sampled_cases; else ROOT=$B/model_runs/$SLUG; fi
JUDGE=${JUDGE:-deepseek-v4.1-flash-1017}; PY=${PY:-python3}; JOBS=${ANIM_JOBS:-4}
VOTES=${MOMOBENCH_VOTES:-${B3_VOTES:-5}}; WORKERS=${MOMOBENCH_WORKERS:-${B3_WORKERS:-4}}
export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}"
cd "$EENV"

if [ "$STEP" = render ] || [ "$STEP" = all ]; then
  source ./blender_env.sh
  echo "##### anim render $SLUG $(date +%H:%M:%S)"
  # 只渲染需要运动的题 (判定口径与 anim_judge.requires_motion 同源)
  LIST=$($PY - "$ROOT" <<'EOF'
import sys, os, glob, json
sys.path.insert(0, "/opt/b3bench/eval_env")
from anim_judge import requires_motion
r = json.load(open("/opt/b3bench/eval_env/rubric.json"))["cases"]
ins = json.load(open("/opt/b3bench/eval_env/instructions.json"))
for d in sorted(glob.glob(sys.argv[1] + "/q*/")):
    d = d.rstrip("/"); q = os.path.basename(d).split("__")[0]
    if q in r and requires_motion(r[q], ins.get(q, "")):
        print(d)
EOF
)
  render_one() {
    d=$1
    blend="$d/model_orig.blend"; [ -f "$blend" ] || blend="$d/model.blend"; [ -f "$blend" ] || blend=$(ls "$d"/*.blend 2>/dev/null | head -1)
    [ -n "${blend:-}" ] && [ -f "$blend" ] || { echo "no blend: $d"; return 0; }
    run_blender --background "$blend" --python "$EENV/render_anim_frames.py" -- "$d" 24 512 16 2>&1 \
      | grep -E "ANIM_OK|Traceback|ANIM_FRAME_FAIL" | sed "s|^|$(basename $d): |" || echo "ANIM FAIL $d"
  }
  export -f render_one run_blender; export EENV BL_SYSROOT BL_BIN
  echo "$LIST" | xargs -P "$JOBS" -I{} bash -c 'render_one {}'
fi

if [ "$STEP" = judge ] || [ "$STEP" = all ]; then
  echo "##### anim judge $SLUG $(date +%H:%M:%S)"
  $PY "$EENV/anim_judge.py" --slug "$SLUG" --root "$ROOT" --model "$JUDGE" --votes "$VOTES" --workers "$WORKERS"
  # 逐条检查 (rubric.anim_checks); rubric 里没有 anim_checks 的题不会触发该步, 旧题库口径不变
  if grep -q '"anim_checks"' "$EENV/rubric.json"; then
    echo "##### anim check judge $SLUG $(date +%H:%M:%S)"
    $PY "$EENV/anim_check_judge.py" --slug "$SLUG" --root "$ROOT" --model "$JUDGE" --votes "$VOTES" --workers "$WORKERS"
  fi
fi
echo "##### ANIM DONE $SLUG $(date +%H:%M:%S)"
