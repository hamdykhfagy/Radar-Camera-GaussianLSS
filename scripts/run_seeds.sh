#!/usr/bin/env bash
# W3 seed replication (issue 3): the R3/R4 result rests on one seed, and the
# night bucket is 15 scenes. Two extra seeds per model is ~1 h on the local GPU
# and is affordable exactly now -- at full scale (W5/W6) it would not be.
#
# Trains fusion and control at each seed, then evaluates on the clean splits.
#   scripts/run_seeds.sh 2026 2027
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/GaussianLSS"
cd "$REPO_DIR"

CKPT="$REPO_DIR/checkpoints/effb4_224_480_2.ckpt"
export SPLITS="val_rain_clean val_night_clean val_day_clear_clean val_clean"
export WANDB_MODE=offline

for seed in "$@"; do
  for variant in fusion control; do
    if [ "$variant" = fusion ]; then
      experiment=GaussianLSSFusion
      extra=()
    else
      experiment=GaussianLSS
      extra=(freeze='[backbone,neck,decoder]')
    fi

    echo "###### seed=$seed variant=$variant"
    python scripts/train.py "+experiment=$experiment" \
      data.version=v1.0-mini \
      trainer.max_steps=2000 \
      experiment.seed="$seed" \
      init_from="$CKPT" \
      "${extra[@]}" > /dev/null 2>&1

    run="$(ls -td logs/GaussianLSS/*/ | head -1)"
    echo "checkpoint: ${run}checkpoints/last.ckpt"
    scripts/eval_conditions.sh "${run}checkpoints/last.ckpt" "$experiment" 2>&1 | tail -6
  done
done
