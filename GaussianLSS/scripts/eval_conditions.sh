#!/usr/bin/env bash
# Evaluate one checkpoint across the four condition splits (D3): overall, rain,
# night, day-clear. Prints a summary table at the end and tees the full run to
# results/.
#
#   scripts/eval_conditions.sh [CKPT] [EXPERIMENT]
#
# Defaults to the camera-only baseline. Pass the fusion checkpoint/experiment in
# W6 to produce the comparison row.
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"   # .../GaussianLSS
RESULTS_DIR="$(cd "$REPO_DIR/.." && pwd)/results"

CKPT="${1:-checkpoints/effb4_224_480_2.ckpt}"
EXPERIMENT="${2:-GaussianLSS}"
# Override for models trained on nuScenes-mini, which have seen 4 scenes of the
# standard val split (see scripts/make_clean_splits.py):
#   SPLITS="val_rain_clean val_night_clean val_day_clear_clean val_clean" scripts/eval_conditions.sh ...
read -r -a SPLITS <<< "${SPLITS:-val_rain val_night val_day_clear val}"

cd "$REPO_DIR"
mkdir -p "$RESULTS_DIR"
LOG="$RESULTS_DIR/eval_conditions_$(date +%Y%m%d_%H%M).log"

{
  echo "checkpoint : $CKPT"
  echo "experiment : $EXPERIMENT"
  echo "code       : $(git rev-parse --short HEAD)"
  echo "date       : $(date -Is)"
  echo

  for split in "${SPLITS[@]}"; do
    echo "=== $split ==="
    python scripts/evaluate.py \
      +experiment="$EXPERIMENT" \
      +ckpt="$CKPT" \
      data.val_split="$split"
    echo
  done
} 2>&1 | tee "$LOG"

echo
echo "=== summary (IoU_vehicle) ==="
# Only lines inside lightning's metric table (they start with the box-drawing
# bar) count. Matching on the metric name alone also catches lightning's
# "You called self.log('val/metrics/IoU_vehicle', ...)" warnings, which is what
# produced doubled rows here before. IoU is printed as the percentage the
# results tables use; the threshold it was selected at is part of the number
# (D3 reports the best of 0.40/0.45/0.50) so it travels alongside.
awk '
  /^=== / { split_name = $2 }
  /^│/ {
    gsub(/│/, " ")
    # Exact key match, not a substring: IoUMetric also emits
    # "val/metrics/IoU_vehicle@0.40" rows, and a substring match silently
    # reports whichever of those came last instead of the headline number.
    if ($1 == "val/metrics/IoU_vehicle")                  iou = $NF
    if ($1 == "val/metrics/IoU_vehicle@0.40")             at40 = $NF
    if ($1 == "val/metrics/IoU_vehicle@0.45")             at45 = $NF
    if ($1 == "val/metrics/IoU_vehicle@0.50")             at50 = $NF
    if ($1 == "val/metrics/Max" && $2 == "threshold")
      printf "  %-20s %6.2f  @0.40 %6.2f  @0.45 %6.2f  @0.50 %6.2f  (best %.2f)\n",
             split_name, iou * 100, at40 * 100, at45 * 100, at50 * 100, $NF
  }
' "$LOG"
echo
echo "full log: $LOG"
