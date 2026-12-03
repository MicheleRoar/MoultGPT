#!/usr/bin/env bash
# Additional experiments for the submission, run one after the other (from vision/):
#   1. retrain cross-validation fold 2 on a free GPU (it was trained while the GPU was shared)
#   2. image-level baselines without detector (fine-tuned CNN, BioCLIP-2 + logistic regression)
#   3. bootstrap confidence intervals and paired comparisons
#   4. detector benchmark, part A: YOLO11n (same protocol as the others), YOLO11s,
#      single-class YOLO + BioCLIP crop classifier, YOLO trained on tiles   (then bootstrap)
#   5. detector benchmark, part B: YOLO11m, RT-DETR-L, RF-DETR               (then bootstrap; SKIP_B=1 to skip)
#
#   cd ~/MoultGPT-main/vision
#   nohup bash run_experiments.sh > scripts/results/logs/experiments.out 2>&1 &
#   tail -f scripts/results/logs/experiments.out
#
# Results are usable as soon as each step finishes: scripts/results/cv_stats/report.md and
# scripts/results/cv_detbench/summary.md are rewritten along the way.
# Summary: scripts/results/logs/EXPERIMENTS_SUMMARY.txt
# Refuses to start if another instance is running or if other processes are using the GPU
# (FORCE=1 to start anyway: shared GPU = slow training and a different AutoBatch size).
# START_AT=4 skips steps 1-3 (e.g. to resume after an interruption; finished trainings are reused).
set -uo pipefail
cd "$(dirname "$0")"
PY=${PY:-.venv/bin/python}
DEVICE=${DEVICE:-0}
LOG=scripts/results/logs
mkdir -p "$LOG"
SUMMARY="$LOG/EXPERIMENTS_SUMMARY.txt"

exec 9>"$LOG/.experiments.lock"
if ! flock -n 9; then echo "run_experiments.sh is already running"; exit 1; fi
if pgrep -f "cross_validate_pipeline.py|run_all_analyses.sh" > /dev/null; then
  echo "another cross-validation / run_all_analyses.sh is still running:"; pgrep -af "cross_validate_pipeline.py|run_all_analyses.sh"; exit 1
fi
OTHER=$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader 2>/dev/null)
if [ -n "$OTHER" ] && [ "${FORCE:-0}" != "1" ]; then
  echo "other processes are using the GPU (pid, memory):"; echo "$OTHER"
  echo "wait until they finish, or run with FORCE=1"; exit 1
fi

: > "$SUMMARY"
step() {  # step <name> <command...>
  local name=$1; shift
  echo "=== [$(date '+%d.%m %H:%M')] $name: $*" | tee -a "$SUMMARY"
  if "$@" > "$LOG/exp_$name.log" 2>&1; then
    grep -E "accuracy|macro-F1|±|moved incomplete|reusing|Using batch-size|failed|saved ->|########|skipping" "$LOG/exp_$name.log" \
      | grep -vE "^\s+[0-9]+/[0-9]+" | tail -40 | tee -a "$SUMMARY"
  else
    echo "!!! $name FAILED (see $LOG/exp_$name.log)" | tee -a "$SUMMARY"; tail -15 "$LOG/exp_$name.log" | tee -a "$SUMMARY"
  fi
  echo | tee -a "$SUMMARY"
}

# never let pip replace torch / torchvision (they come from the shared environment): pin installed versions
CONSTRAINTS="$LOG/.torch_constraints.txt"
$PY -c "import torch, torchvision; print(f'torch=={torch.__version__}'); print(f'torchvision=={torchvision.__version__}')" > "$CONSTRAINTS" 2>/dev/null || : > "$CONSTRAINTS"

{ echo "=== environment"; $PY -c "import torch, ultralytics; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), '| ultralytics', ultralytics.__version__)"; echo; } | tee -a "$SUMMARY"

if [ "${START_AT:-1}" -le 3 ]; then
# 1. fold 2 again (folds 0, 1, 3, 4 are reused; AutoBatch on a free GPU, like folds 1, 3, 4)
step cv_fold2 $PY scripts/pipeline/cross_validate_pipeline.py --reuse_fold0 --trained_folds 1,3,4 --device $DEVICE

# 2. image-level baselines
if ! $PY -c "import open_clip" 2>/dev/null; then
  echo "installing open_clip_torch for the BioCLIP baseline" | tee -a "$SUMMARY"
  TMPDIR=~/pip-tmp $PY -m pip install --resume-retries 50 -c "$CONSTRAINTS" open_clip_torch > "$LOG/exp_pip_open_clip.log" 2>&1 \
    || echo "!!! open_clip_torch not installed: the bioclip baseline will be skipped" | tee -a "$SUMMARY"
fi
step image_baselines $PY scripts/pipeline/image_level_baseline.py --methods cnn,bioclip --device $DEVICE

# 3. statistics on what exists so far
step stats_1 $PY scripts/eval/bootstrap_ci.py --n_boot 5000
fi

# 4. detector benchmark, part A
if [ "${START_AT:-1}" -le 4 ]; then
  step detbench_A $PY scripts/pipeline/detector_benchmark.py --methods yolo11n,yolo11s,singleclass,tiled --device $DEVICE
  step stats_2 $PY scripts/eval/bootstrap_ci.py --n_boot 5000
fi

# 5. detector benchmark, part B (heavier models)
if [ "${SKIP_B:-0}" != "1" ]; then
  if ! $PY -c "import rfdetr" 2>/dev/null; then
    echo "installing rfdetr" | tee -a "$SUMMARY"
    TMPDIR=~/pip-tmp $PY -m pip install --resume-retries 50 -c "$CONSTRAINTS" rfdetr > "$LOG/exp_pip_rfdetr.log" 2>&1 \
      || echo "!!! rfdetr not installed: RF-DETR will be skipped" | tee -a "$SUMMARY"
  fi
  step detbench_B $PY scripts/pipeline/detector_benchmark.py --methods yolo11m,rtdetr,rfdetr --device $DEVICE
  step stats_3 $PY scripts/eval/bootstrap_ci.py --n_boot 5000
fi

echo "=== done $(date '+%d.%m %H:%M'). Reports: scripts/results/cv_stats/report.md, scripts/results/cv_detbench/summary.md" | tee -a "$SUMMARY"
