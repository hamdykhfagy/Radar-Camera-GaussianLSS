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

R2 is the baseline the fusion model must beat. Scene counts per condition:
rain 27, night 15, day-clear 111 (rain ∩ night = 3).

`mini_val` in R1 is 2 scenes, so it is not comparable to anything else here; its
only job was to prove the reproduction still runs.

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

Secondary numbers from R1: `val/loss` 0.01891 (bev 0.01286, center 0.00226,
offset 0.00378), `val/num_gaussians` 4609.5.

Secondary numbers from R2, per split — `val/loss` / `val/num_gaussians`:
overall 0.01447 / 4360, rain 0.01834 / 4536, night 0.00510 / 3583,
day-clear 0.01449 / 4392.

Hardware: single RTX 5070, driver 595.84, CUDA 13.2, torch 2.12.0+cu132,
conda env `vision` (pinned in `env/environment.yml`).

## Reproducing a row

```bash
conda activate vision
cd GaussianLSS
scripts/eval_conditions.sh                       # baseline, all four splits
scripts/eval_conditions.sh <ckpt> <experiment>   # any other model, same protocol
```

Every new row gets: a headline entry, a provenance entry with the submodule SHA
it was produced at, and its raw log committed alongside. A number without its
code SHA is not a result.
