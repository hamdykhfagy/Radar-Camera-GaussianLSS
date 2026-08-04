# Results

nuScenes vehicle BEV segmentation IoU, GaussianLSS's published setting
(200×200 grid, 100 m × 100 m, `min_visibility=2`). IoU is reported at the best
of thresholds {0.40, 0.45, 0.50}, which is what the model logs as
`val/metrics/IoU_vehicle`. Condition splits follow D3: scene descriptions
containing "rain" / "night", remainder is day-clear.

## Headline table

| # | Model | Data | Val split | Overall | Rain | Night | Day-clear |
|---|-------|------|-----------|---------|------|-------|-----------|
| R1 | Camera-only (upstream ckpt `effb4_224_480_2`) | nuScenes-mini | `mini_val`, 81 samples | **45.13** | — | — | — |

Dashes = not measured yet (condition-split harness lands in W1's second half).

`mini_val` is 2 scenes (`scene-0103`, `scene-0916`), so this number is **not**
comparable to the paper's 42.8, which is full trainval `val`. Its only job is to
prove the reproduction still runs and still gives the number it gave in May.

## Run provenance

| # | Date | Parent commit | `GaussianLSS` submodule | Checkpoint | Seed | Threshold | Raw log |
|---|------|---------------|-------------------------|------------|------|-----------|---------|
| R1 | 2026-08-04 | `95f4e39` | `d9b0ddf` | `effb4_224_480_2.ckpt` (upstream release, visibility-2) | 2025 | 0.45 | `w1_baseline_mini_20260804_2355.log` |

Secondary numbers from R1: `val/loss` 0.01891 (bev 0.01286, center 0.00226,
offset 0.00378), `val/num_gaussians` 4609.5.

Hardware: single RTX 5070, driver 595.84, CUDA 13.2, torch 2.12.0+cu132,
conda env `vision` (pinned in `env/environment.yml`).

## Reproducing a row

```bash
conda activate vision
cd GaussianLSS
python scripts/evaluate.py \
  +experiment=GaussianLSS \
  +ckpt=checkpoints/effb4_224_480_2.ckpt \
  data.version=v1.0-mini \
  2>&1 | tee ../results/w1_baseline_mini_$(date +%Y%m%d_%H%M).log
```

Every new row gets: a headline entry, a provenance entry with the submodule SHA
it was produced at, and its raw log committed alongside. A number without its
code SHA is not a result.
