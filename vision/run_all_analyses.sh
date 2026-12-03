#!/usr/bin/env bash
# Runs every analysis needed for the submission, in order, from vision/.
# Logs: scripts/results/logs/<step>.log   Summary: scripts/results/logs/SUMMARY.txt
#
#   cd vision
#   nohup bash run_all_analyses.sh > scripts/results/logs/run_all.out 2>&1 &
#   tail -f scripts/results/logs/run_all.out
#
# Optional: DEVICE=cpu to run on CPU; ONLY="name1 name2" to run only some steps.
# Optional: SKIP_CV=1 to skip the cross-validation (the longest step, ~2-3 h).
# Python: uses $PY if set, else vision/.venv/bin/python, else python3.
set -uo pipefail
cd "$(dirname "$0")"
if [ -z "${PY:-}" ]; then
  if [ -x .venv/bin/python ]; then PY=.venv/bin/python; else PY=python3; fi
fi
LOG=scripts/results/logs
mkdir -p "$LOG"
SUMMARY="$LOG/SUMMARY.txt"
: > "$SUMMARY"
EVAL=scripts/pipeline/unified_classifier_eval.py
MODEL=models/yolo_detect_GROUPED_SPLIT.pt
DEVICE=${DEVICE:-0}   # same device for every model of a run (cpu or GPU index)

run() {  # run <name> <command...>
  local name=$1; shift
  if [ -n "${ONLY:-}" ] && [[ " $ONLY " != *" $name "* ]]; then return; fi
  echo "=== [$(date +%H:%M:%S)] $name: $*" | tee -a "$SUMMARY"
  if "$@" > "$LOG/$name.log" 2>&1; then
    grep -E "accuracy=|precision=|rescue pass|identical predictions|summary|± |saved ->|not found|licence changed|classifier train_n|scale_pos_weight" \
      "$LOG/$name.log" | tee -a "$SUMMARY"
  else
    echo "!!! $name FAILED (see $LOG/$name.log)" | tee -a "$SUMMARY"
    tail -20 "$LOG/$name.log" | tee -a "$SUMMARY"
  fi
  echo | tee -a "$SUMMARY"
}

{
  echo "=== environment"
  echo "python: $PY"; $PY --version
  $PY -m pip show ultralytics sahi xgboost scikit-learn torch 2>/dev/null | grep -E "^(Name|Version)"
  $PY -c "import torch; print('torch cuda:', torch.cuda.is_available(), torch.version.cuda)" 2>&1 | tail -1
  nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null || echo "no GPU visible"
  echo
} | tee -a "$SUMMARY"

$PY -c "import sahi, ultralytics, xgboost" 2>/dev/null || { echo "!!! missing packages in $PY — see setup instructions"; exit 1; }

# 1. Final pipeline (Table 3, last row) + save the classifier loaded by the backend
run final_standard_rescue $PY $EVAL --model $MODEL --backend standard --rescue --device $DEVICE \
    --save_model models/xgboost_unified_weighted.pkl
# 2. Missing Table 3 rows
run unweighted_sahi     $PY $EVAL --model $MODEL --backend sahi --scale_pos_weight 1 --device $DEVICE
run unweighted_standard $PY $EVAL --model $MODEL --backend standard --scale_pos_weight 1 --device $DEVICE
run weighted_sahi       $PY $EVAL --model $MODEL --backend sahi --device $DEVICE
run weighted_standard   $PY $EVAL --model $MODEL --backend standard --device $DEVICE
# 3. Unified classifier with oracle boxes (reference for the new pipeline)
run oracle_unified      $PY $EVAL --model $MODEL --oracle --device $DEVICE
# 4. Deployed backend == evaluated pipeline
USE_CUDA=$([ "$DEVICE" = cpu ] && echo false || echo auto) run backend_parity $PY scripts/eval/check_backend_parity.py \
    --eval_csv scripts/results/unified_classifier_eval_yolo_detect_GROUPED_SPLIT_standard_rescue.csv
# 5. iNaturalist attribution (needs internet)
run inat_attribution $PY scripts/pipeline/fetch_inat_attribution.py
# 6. Observation-grouped 5-fold cross-validation of the full pipeline
if [ "${SKIP_CV:-0}" != "1" ]; then
  run cross_validation $PY scripts/pipeline/cross_validate_pipeline.py --reuse_fold0 --device $DEVICE
fi

echo "=== done $(date +%H:%M:%S). Send me $SUMMARY" | tee -a "$SUMMARY"
