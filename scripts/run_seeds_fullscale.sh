#!/usr/bin/env bash
# W8: three-seed replication at full scale.
#
#   scripts/run_seeds_fullscale.sh 2025 2026 2027       # ~4.2 h, 6 runs
#   SMOKE=1 scripts/run_seeds_fullscale.sh 2025         # ~3 min, wiring check
#
# "Single seed" is the caveat attached to the headline number and the first
# thing a reviewer attacks. W6 established it is affordable to remove: the
# convergence curves are flat from half an epoch, so 14,000 steps buys the same
# result as 28,000 at half the cost -- 41 min per run at the measured 5.62 it/s.
#
# These runs supersede R11/R12 rather than extending them, and must not be
# pooled with them, for two reasons:
#
#   1. R11/R12 were trained before the frozen-BatchNorm fix (DECISIONS.md
#      2026-08-16), so their frozen camera path drifted in a way these runs' will
#      not. Same weights, slightly different dynamics.
#   2. They fit `train` (700 scenes) and selected checkpoints on `val`, the
#      reporting split. These fit `train_fit` (680) and select on `train_sel`
#      (20 held out of train), so selection never touches what is reported.
#
# Both arms change identically, so the delta stays single-variable either way.
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/GaussianLSS"
PROJECT_DIR="$(cd "$REPO_DIR/.." && pwd)"
cd "$REPO_DIR"

CKPT="$REPO_DIR/checkpoints/effb4_224_480_2.ckpt"
STEPS="${STEPS:-14000}"

# Set here, never inherited. eval_conditions.sh reads SPLITS as ${SPLITS:-...},
# so a stale export from mini work silently redirects a full-scale evaluation to
# the _clean splits -- which is exactly what happened in W6 and cost a re-run.
# Full-scale models train on the real train split and have never seen a val
# scene, so the clean splits do not apply to them.
export SPLITS="val_rain val_night val_day_clear val"
export WANDB_MODE="${WANDB_MODE:-offline}"

# Validation cadence, also the checkpoint cadence: `final.ckpt` is written by a
# save_last callback, which only fires on a validation. A smoke run therefore has
# to validate at least once or it exits 0 having written nothing.
VAL_INTERVAL="${VAL_INTERVAL:-0.25}"
SMOKE_ARGS=()

if [ "${SMOKE:-0}" = 1 ]; then
  STEPS=8
  VAL_INTERVAL=4                      # steps, not a fraction of an epoch
  SMOKE_ARGS=(trainer.limit_val_batches=2)
  export SPLITS="val_night"
  echo "SMOKE: $STEPS steps, splits '$SPLITS' -- wiring only, numbers meaningless"
fi

[ -f "$CKPT" ] || { echo "missing $CKPT"; exit 1; }
[ $# -gt 0 ] || { echo "usage: $0 SEED [SEED ...]"; exit 1; }

# The split files are committed, so this cannot silently drift -- but a stale
# train_fit would mean the arms fit different data than the provenance claims.
python "$PROJECT_DIR/scripts/make_selection_split.py" --check > /dev/null \
  || { echo "train_fit/train_sel are stale; re-run scripts/make_selection_split.py"; exit 1; }

SHA="$(git -C "$PROJECT_DIR" rev-parse --short HEAD)"
DIRTY=""
git -C "$PROJECT_DIR" diff --quiet HEAD -- . || DIRTY=" (DIRTY TREE -- these runs have no reproducible SHA)"

echo "code    : $SHA$DIRTY"
echo "steps   : $STEPS per run, $# seed(s) x 2 arms = $(( $# * 2 )) runs"
echo "splits  : $SPLITS"
echo "fit/sel : train_fit / train_sel"
echo

for seed in "$@"; do
  for variant in fusion control; do
    if [ "$variant" = fusion ]; then
      experiment=GaussianLSSFusion
      extra=()
    else
      experiment=GaussianLSS
      # The fusion experiment file carries its own freeze list; the camera-only
      # one is the unfrozen baseline by design, so Stage 1 has to be requested
      # explicitly here. Getting this wrong trains a different control and the
      # run looks entirely normal.
      extra=(freeze='[backbone,neck,decoder]')
    fi

    # A fixed uuid, not `ls -td | head -1`. If a run dies, the newest directory
    # is the *previous* run, so the script would evaluate a stale checkpoint and
    # print a plausible number for a model that was never trained. Caught in
    # exactly that way while writing this: a failed launch reported 47.78, which
    # was the previous run's result.
    uuid="fs${STEPS}_${seed}_${variant}"
    run="logs/GaussianLSS/${uuid}/"
    [ -e "$run" ] && { echo "$run exists; move or delete it first"; exit 1; }

    echo "###### seed=$seed variant=$variant experiment=$experiment"
    train_log="$PROJECT_DIR/results/train_${uuid}.log"
    if ! python scripts/train.py "+experiment=$experiment" \
      data.train_split=train_fit \
      data.val_split=train_sel \
      trainer.max_steps="$STEPS" \
      trainer.val_check_interval="$VAL_INTERVAL" \
      experiment.seed="$seed" \
      experiment.uuid="$uuid" \
      init_from="$CKPT" \
      "${extra[@]}" ${SMOKE_ARGS[@]+"${SMOKE_ARGS[@]}"} > "$train_log" 2>&1
    then
      echo "TRAINING FAILED (seed=$seed variant=$variant). Last lines of $train_log:"
      tail -15 "$train_log"
      exit 1
    fi

    [ -f "${run}checkpoints/final.ckpt" ] || {
      echo "no final.ckpt in $run -- training exited 0 but wrote nothing"; exit 1; }

    # tqdm writes every progress-bar update into the file, so a run's log is
    # ~2.4 MB of carriage returns around ~20 KB of content. results/*.log is
    # committed as evidence, and progress bars are not evidence.
    tr '\r' '\n' < "$train_log" \
      | grep -vE "^(Epoch|Training|Validation|Sanity)" \
      | grep -vE "it/s\]|s/it\]" > "$train_log.tmp" && mv "$train_log.tmp" "$train_log"

    echo "run       : $run"
    # final.ckpt: the end-of-training state, chosen by no metric. best.ckpt is
    # written too and is now honestly selected (on train_sel), but its ranking
    # did not transfer to val for the Stage 2a pair, so the un-selected
    # checkpoint is the one that needs no explanation.
    echo "checkpoint: ${run}checkpoints/final.ckpt"
    scripts/eval_conditions.sh "${run}checkpoints/final.ckpt" "$experiment" 2>&1 | tail -7
    echo
  done
done

echo "All runs done. Every row needs: seed, ${SHA} , checkpoint path, raw log."
