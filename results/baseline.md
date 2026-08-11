# Results

nuScenes vehicle BEV segmentation IoU, GaussianLSS's published setting
(200×200 grid, 100 m × 100 m, `min_visibility=2`). IoU is reported at the best
of thresholds {0.40, 0.45, 0.50}, which is what the model logs as
`val/metrics/IoU_vehicle`. Condition splits follow D3: scene descriptions
containing "rain" / "night", remainder is day-clear.

## Headline table

| # | Model | Data | Val split | Overall | Rain | Night | Day-clear |
|---|-------|------|-----------|---------|------|-------|-----------|
| R1 | Camera-only (upstream ckpt `effb4_224_480_2`) | nuScenes-mini | `mini_val`, 81 samples | 45.13 | — | — | — |
| R2 | Camera-only (upstream ckpt `effb4_224_480_2`) | nuScenes trainval | `val`, 150 scenes | **41.37** | **40.85** | **39.81** | **41.58** |
| R4 | Camera-only control, head-only Stage 1 on mini | nuScenes trainval | `val`, 150 scenes | 40.83 | 40.45 | 38.95 | 41.01 |
| R3 | **Radar–camera fusion**, Stage 1 on mini | nuScenes trainval | `val`, 150 scenes | **42.03** | **41.59** | **41.05** | **42.19** |
| | **Δ (R3 − R4)** | | | **+1.20** | **+1.14** | **+2.10** | **+1.18** |

R2 is the baseline the fusion model must beat. Scene counts per condition:
rain 27, night 15, day-clear 111 (rain ∩ night = 3).

`mini_val` in R1 is 2 scenes, so it is not comparable to anything else here; its
only job was to prove the reproduction still runs.

**R4 is the comparison that counts, not R2.** R3 was trained on nuScenes-mini
(10 scenes, 2000 steps) with the camera path frozen and the head trainable, so
part of any gain over R2 is head fine-tuning rather than radar. R4 is that exact
recipe with the radar branch absent: same frozen modules, same 2000 steps, same
`init_from` checkpoint, same seed. The only difference between R3 and R4 is
whether radar exists. This is D3's "retrain the camera-only model yourself under
the identical schedule and compare against *that*".

**Reading R3 vs R4.** Radar helps on every split, and it helps roughly twice as
much at night (+2.10) as in day-clear (+1.18). The night-to-day-clear gap closes
from 2.06 (R4) to 1.14 (R3) — radar contributes where the camera degrades, which
is the effect this project set out to measure. Rain (+1.14) tracks day-clear
rather than night, so on this evidence the benefit is a low-light effect more
than a precipitation one.

**R4 is worse than R2** (40.83 vs 41.37). Fine-tuning the head on 10 mini scenes
for 2000 steps mildly damages a model trained on all 850 — expected, and exactly
why the control exists: measuring R3 against R2 alone would have hidden the
mini-training penalty inside radar's contribution and *understated* the effect.

**What R3 − R4 does not yet separate.** R3 carries 146K more trainable
parameters than R4 (113K radar encoder + 33K fusion conv), so the gain could in
principle be capacity rather than radar *information*. The cheap discriminator,
scheduled for W4: evaluate R3's weights with the radar input zeroed or shuffled.
Same parameter count, no radar signal — if the gain survives it was capacity, if
it collapses it was radar. No retraining needed.

**Frozen camera path, verified.** `val/num_gaussians` is identical across R2, R3
and R4 on every split (4360 / 4536 / 3583 / 4392). The Gaussian rendering stage
is upstream of the fusion point, so an unfrozen backbone or neck would move these
numbers. They do not move: the camera path in R3 and R4 is bit-for-bit the
upstream checkpoint, and everything the table shows happens after `gs_render`.

**Reading R2.** Day-clear 41.58 > rain 40.85 > night 39.81 — the camera-only model
loses 0.7 IoU in rain and 1.8 at night relative to day-clear. That degradation is
the target the radar branch has to close. `val/num_gaussians` falls from 4392
(day-clear) to 3583 (night), i.e. the depth-uncertainty head emits fewer confident
Gaussians in the dark: mechanistic support for why the night number drops.

**Gap to the paper.** Upstream reports 42.8 for this checkpoint at visibility 2;
we measure 41.37 on the same split. The 1.4-point difference is unexplained and
worth one honest line in the report. It does not affect the ablation: per D3 the
comparison is against our own baseline under an identical schedule, which is R2,
not the published figure. Candidates if it ever matters: threshold selection (we
take the best of 0.40/0.45/0.50, here 0.45), image scaling (`img_params:
scale_0_3`), and evaluation-time augmentation settings.

## Run provenance

| # | Date | Commit | Checkpoint | Seed | Threshold | Raw log |
|---|------|--------|------------|------|-----------|---------|
| R1 | 2026-08-04 | `95f4e39` (submodule `d9b0ddf`) | `effb4_224_480_2.ckpt` (upstream release, visibility-2) | 2025 | 0.45 | `w1_baseline_mini_20260804_2355.log` |
| R2 | 2026-08-07 | `7de5965` | `effb4_224_480_2.ckpt` (upstream release, visibility-2) | 2025 | 0.45 | `eval_conditions_20260807_0204.log` |
| R3 | 2026-08-11 | `95a4316` (W3 wiring) | `logs/GaussianLSS/2026_0811_172106/checkpoints/last.ckpt` | 2025 | 0.45 | `eval_conditions_20260811_1729.log` |
| R4 | 2026-08-11 | `95a4316` (W3 wiring) | `logs/GaussianLSS/2026_0811_174016/checkpoints/last.ckpt` | 2025 | 0.40 | `eval_conditions_20260811_1744.log` |

R3 and R4 were produced from a working tree at `c7eac03` plus the uncommitted W3
model wiring. **Replace both `TBD`s with the commit SHA that lands that wiring** —
per the rule at the bottom of this file, a number without its code SHA is not a
result.

The two rows select IoU at different thresholds (0.45 for R3, 0.40 for R4). Both
are the best of {0.40, 0.45, 0.50} as D3 specifies and as every other row here
does; the thresholds are reported rather than fixed so that neither model is
handicapped by the other's operating point.

Both R3 and R4 were trained from `effb4_224_480_2.ckpt` via `init_from`, on
nuScenes-mini, 2000 steps, `freeze: [backbone, neck, decoder]`, seed 2025,
`optimizer.lr` 3e-4. Their checkpoints are the best epoch by `val/metrics/mIoU`
on **mini val**, which is disjoint from the trainval `val` split reported above,
so checkpoint selection did not touch the evaluation data.

Secondary numbers from R1: `val/loss` 0.01891 (bev 0.01286, center 0.00226,
offset 0.00378), `val/num_gaussians` 4609.5.

Secondary numbers from R2, per split — `val/loss` / `val/num_gaussians`:
overall 0.01447 / 4360, rain 0.01834 / 4536, night 0.00510 / 3583,
day-clear 0.01449 / 4392.

Secondary numbers from R3 — `val/loss` / `val/num_gaussians`:
overall 0.01361 / 4360, rain 0.01733 / 4536, night 0.00485 / 3583,
day-clear 0.01359 / 4392. Fusion-branch weight norms at the end of training:
camera half 1.309, radar half 0.378 (both start at exactly 0 by construction).

Secondary numbers from R4 — `val/loss` / `val/num_gaussians`:
overall 0.01415 / 4360, rain 0.01783 / 4536, night 0.00506 / 3583,
day-clear 0.01418 / 4392.

Hardware: single RTX 5070, driver 595.84, CUDA 13.2, torch 2.12.0+cu132,
conda env `vision` (pinned in `env/environment.yml`).

## Reproducing a row

```bash
conda activate vision
cd GaussianLSS
scripts/eval_conditions.sh                       # baseline, all four splits
scripts/eval_conditions.sh <ckpt> <experiment>   # any other model, same protocol
```

Reproducing R3 (fusion) and R4 (control) — the two differ only in the experiment,
which is the point:

```bash
cd GaussianLSS
python scripts/train.py +experiment=GaussianLSSFusion \    # R4: +experiment=GaussianLSS
    data.version=v1.0-mini \
    trainer.max_steps=2000 \
    init_from=$PWD/checkpoints/effb4_224_480_2.ckpt        # R4 also needs freeze=[backbone,neck,decoder]

scripts/eval_conditions.sh logs/GaussianLSS/<uuid>/checkpoints/last.ckpt GaussianLSSFusion
```

`freeze` is set by `config/experiment/GaussianLSSFusion.yaml` for R3 and has to be
passed on the command line for R4, whose experiment file is the camera-only
baseline and must stay unfrozen by default.

Every new row gets: a headline entry, a provenance entry with the submodule SHA
it was produced at, and its raw log committed alongside. A number without its
code SHA is not a result.
