#!/usr/bin/env bash
# Runs every analysis needed for the submission, in order, from vision/.
# Logs: scripts/results/logs/<step>.log   Summary: scripts/results/logs/SUMMARY.txt
#
#   cd vision
#   nohup bash run_all_analyses.sh > scripts/results/logs/run_all.out 2>&1 &
#   tail -f scripts/results/logs/run_all.out
#
# Optional: SKIP_CV=1 to skip the cross-validation (the longest step, ~2-3 h).
set -uo pipefail
cd "$(dirname "$0")"
LOG=scripts/results/logs
mkdir -p "$LOG"
SUMMARY="$LOG/SUMMARY.txt"
: > "$SUMMARY"
EVAL=scripts/pipeline/unified_classifier_eval.py
MODEL=models/yolo_detect_GROUPED_SPLIT.pt

run() {  # run <name> <command...>
  local name=$1; shift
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
  python --version
  pip show ultralytics sahi xgboost scikit-learn torch 2>/dev/null | grep -E "^(Name|Version)"
  nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null || echo "no GPU visible"
  echo
} | tee -a "$SUMMARY"

python -c "import sahi" 2>/dev/null || pip install "sahi>=0.11.18" | tail -1 | tee -a "$SUMMARY"

# 1. Final pipeline (Table 3, last row) + save the classifier loaded by the backend
run final_standard_rescue python $EVAL --model $MODEL --backend standard --rescue \
    --save_model models/xgboost_unified_weighted.pkl
# 2. Missing Table 3 rows
run unweighted_sahi     python $EVAL --model $MODEL --backend sahi --scale_pos_weight 1
run unweighted_standard python $EVAL --model $MODEL --backend standard --scale_pos_weight 1
run weighted_sahi       python $EVAL --model $MODEL --backend sahi
run weighted_standard   python $EVAL --model $MODEL --backend standard
# 3. Unified classifier with oracle boxes (reference for the new pipeline)
run oracle_unified      python $EVAL --model $MODEL --oracle
# 4. Deployed backend == evaluated pipeline
run backend_parity python scripts/eval/check_backend_parity.py \
    --eval_csv scripts/results/unified_classifier_eval_yolo_detect_GROUPED_SPLIT_standard_rescue.csv
# 5. iNaturalist attribution (needs internet)
run inat_attribution python scripts/pipeline/fetch_inat_attribution.py
# 6. Observation-grouped 5-fold cross-validation of the full pipeline
if [ "${SKIP_CV:-0}" != "1" ]; then
  run cross_validation python scripts/pipeline/cross_validate_pipeline.py --reuse_fold0
fi

echo "=== done $(date +%H:%M:%S). Send me $SUMMARY" | tee -a "$SUMMARY"
