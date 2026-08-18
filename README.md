# Radar–Camera GaussianLSS

Radar–camera BEV vehicle segmentation on nuScenes: accumulate radar sweeps with
ego-motion compensation, rasterize them onto the camera model's own BEV grid,
fuse with a gated residual before the decoder, and measure what radar buys —
overall and specifically where cameras degrade.

Built on [GaussianLSS](https://github.com/HCIS-Lab/GaussianLSS) (camera-only),
vendored at `d9b0ddf`.

## Result

nuScenes vehicle BEV segmentation IoU, the published setting (200×200 grid over
100×100 m, `min_visibility=2`), full 150-scene `val`. The control is the same
model, same schedule, same initialisation, same steps, **radar branch absent**.

| | camera-only | **+ radar** | Δ |
|---|---|---|---|
| **overall** | 40.71 ±0.04 | **45.29 ±0.02** | **+4.58** |
| rain | 40.13 ±0.02 | **44.94 ±0.01** | +4.81 |
| **night** | 38.73 ±0.04 | **45.69 ±0.12** | **+6.95** |
| day-clear | 40.97 ±0.04 | **45.37 ±0.01** | +4.40 |

Three seeds per arm (2025/2026/2027), ± sample standard deviation. **The worst
fusion seed beats the best control seed on every split** — 45.27 > 40.74 overall,
45.57 > 38.76 at night — so the two distributions do not overlap anywhere. No
checkpoint is selected on the reported split: both arms fit 680 scenes, monitor 20
held out of `train`, and report the end-of-training weights.

**Radar helps most where cameras degrade.** The camera-only model loses 2.2 IoU
at night relative to day-clear; with radar the gap closes and reverses — the
fusion model is 0.3 IoU *better* at night than in daylight. The
ordering holds across three seeds, all three IoU thresholds, 14 of 15 individual
night scenes, and both training stages.

The fusion model also beats the authors' released camera checkpoint (41.37) by
**+3.92** on the same splits, so the result does not rest on a weak control.

### What that looks like

![Radar, ground truth, and both arms on scene-1072](results/figures/night_scene-1072.gif)

One night scene, all 40 keyframes, left to right: the front camera, the radar
returns (five sweeps accumulated and rasterized onto the model's BEV grid), the
ground truth, and the two models. Both arms run on the same batch — the
camera-only model never reads the radar tensor — so every difference between the
last two panels is the radar branch.

The recurring pattern is vehicles off to the side of the ego lane: the camera-only
model holds the ones directly ahead and drops the ones at the edges, and fusion
recovers several of them. Neither recovers everything in the ground truth, which
is the honest state of a 40.7 → 45.3 IoU result rather than a solved task.

**The radar panel is not a clean set of vehicle markers**, and that is the point.
About 1% of the grid is occupied on a typical keyframe, and the returns come off
guardrails, parked cars, vegetation and road furniture as well as the vehicles
being segmented. The model has to learn what to do with that — which is also why
feeding it another scene's radar drops it *below* camera-only rather than merely
cancelling the gain ([below](#is-the-gain-radar-or-just-more-parameters)).

<sub>⚠️ The prediction panels threshold at a fixed sigmoid > 0.4, while the
reported IoU takes the best of {0.40, 0.45, 0.50} — 0.45 for these checkpoints.
The radar panel shows occupancy only; the encoder also sees RCS and sweep
time-lag.</sub>

## Accuracy at near-constant compute

Radar is the cheapest route to accuracy on this architecture. The paper prices
its own two alternatives; this is the third:

| route to +IoU | accuracy | cost |
|---|---|---|
| resolution 224×480 → 448×800 | +2.6 IoU | **3.3×** backbone pixels |
| projection-based (PointBEV) | +0.7 IoU | **2.1×** latency, **3.5×** memory |
| **radar fusion (this work)** | **+4.58 IoU** | **1.07–1.08×** latency, **1.003×** memory |

Both of the paper's routes cost multiples. This one costs single-digit percent —
it moves the accuracy/efficiency frontier rather than sliding along it.

Measured with both arms in one process, batch 1, fp32, 200 timed iterations over
100 real `val` samples, on a single **RTX 5070**:

| | camera-only | + radar | delta |
|---|---|---|---|
| latency p50 | 22.39 ms | 24.02 ms | **+1.62 ms (+7.3%)** |
| latency p99 | 23.22 ms | 24.94 ms | +1.72 ms (+7.4%) |
| throughput | 44.7 FPS | **41.6 FPS** | −3.1 FPS |
| peak memory | 360.6 MiB | 361.6 MiB | +1.0 MiB (+0.3%) |
| parameters | 8.32 M | 8.47 M | +1.8% |
| conv+linear | 68.31 GMAC | 74.21 GMAC | +8.6% |

FPS is for **this** hardware and precision (RTX 5070, batch 1, fp32) and is not
comparable to numbers measured elsewhere — the claim is the *ratio*, not the
absolute. Radar preprocessing is measured on the clock rather than assumed free:
+8% is the GPU-only cost, +10% with a rolling sweep buffer, +17% if CPU and GPU
never overlap.

**Training cost.** Everything above was trained on that same RTX 5070. A
full-scale arm is 14,000 steps at batch 4 with the camera path frozen — ~20 min
per epoch, ~42 min per run — so the six runs behind the headline table (three
seeds × two arms), including their evaluations, took one five-hour pass. The
entire study — mini-scale development, four ablations, the full-scale seeds and a
Stage 2 continuation — cost **€0** of rented compute against a €150 budget.

## Is the gain radar, or just more parameters?

The fusion branch adds 146K trainable parameters, so the table above cannot on
its own separate radar *information* from added capacity. The test needs no
retraining: re-evaluate the trained model with its radar input corrupted.

| radar input | overall | night |
|---|---|---|
| intact | **45.30** | **45.68** |
| **shuffled** (another scene's radar) | 39.45 | 36.70 |
| camera-only control | 40.74 | 38.75 |

Shuffling preserves sweep count, sparsity and accumulation statistics and breaks
only the correspondence to the camera view. It **erases the entire gain and puts
the model below camera-only**, with all 146K parameters present and trained. A
model that had merely grown larger would be indifferent to which scene's radar it
received; being actively harmed by mismatched radar is only possible for a model
reading the channel's contents.

Zeroing the radar instead — a dead sensor — costs about half a point against
camera-only rather than collapsing the model.

## Method

```mermaid
flowchart LR
    subgraph camera["camera path — frozen"]
        IMG[6 cameras] --> BB[EfficientNet-b4] --> NECK[AGP neck<br/>depth + opacity] --> GS[Gaussian render] --> X[BEV features<br/>128×200×200]
    end
    subgraph radar["radar branch — trained"]
        SW[5 radar sweeps] --> ACC[ego-motion<br/>accumulation] --> RAS[rasterize to<br/>the same BEV grid] --> ENC[CNN encoder<br/>113K params] --> R[radar features<br/>128×200×200]
    end
    X --> FUSE
    R --> FUSE["gated residual<br/>x + σ(gate)·fusion"]
    FUSE --> DEC[BEV decoder] --> HEAD[seg head] --> OUT[vehicle IoU]
```

1. **Accumulate** five radar sweeps into the keyframe with ego-motion
   compensation — *including rotating the velocity vectors*, which the devkit
   does not do and which sends corner-radar velocities the wrong way if missed.
2. **Rasterize** onto the model's own BEV grid (200×200 over 100×100 m), with
   channels for occupancy count, RCS and sweep time-lag. Precomputed to one
   `.npz` per keyframe; points are cached, not the grid, so augmentation can move
   them before binning.
3. **Encode** with three Conv-BN-ReLU blocks to the camera BEV feature width.
4. **Fuse** with a gated residual before the decoder:
   `x = x + sigmoid(gate(cat(x, r))) * fusion(cat(x, r))`. `fusion` is
   zero-initialised, so at step 0 the model *is* the camera-only model exactly —
   which makes "the only difference is radar" checkable rather than asserted.

Concatenation was chosen over cross-attention deliberately: a single-variable
change, the pretrained camera path untouched, and an interpretable ablation on a
budget that could not have tuned attention.

Training is staged: the camera path (backbone, neck, decoder) is frozen and only
the radar branch and head train — 591K of 8.47M parameters.

## Ablations

Three seeds each, mini-scale, evaluated on contamination-free splits:

| question | answer |
|---|---|
| 5 sweeps vs 1? | **+0.67 IoU** for accumulation — all 12 seed×split differences negative |
| velocity channels? | **no measurable effect** (+0.42, inside seed noise) |
| gated fusion vs plain concat? | **+0.61 IoU**, non-overlapping seed distributions |

The velocity null was predicted in advance, not discovered late: nuScenes radar
velocity is radial-only, 91% of returns are near-stationary, and vehicle
occupancy segmentation has no mechanism to reward a motion signal.

## What's in this repo

| | |
|---|---|
| [`results/baseline.md`](results/baseline.md) | every number, with its code SHA, checkpoint, seed, threshold and raw log |
| [`DECISIONS.md`](DECISIONS.md) | every design decision with its rationale and the alternatives rejected |
| [`docs/REPORT.md`](docs/REPORT.md) | the technical report (drafting) |
| [`scripts/`](scripts/) | radar preprocessing, split generation, test suites, seed runners |
| [`GaussianLSS/`](GaussianLSS/) | the vendored fork: model, training, evaluation, visualization |

Note there are **two** `scripts/` directories: this one (radar, splits, tests) and
`GaussianLSS/scripts/` (train, evaluate, visualize).

Raw evaluation logs are committed alongside every result. A number without its
code SHA is not a result.

## Reproduce

Base install, dataset download and label generation follow
[upstream](https://github.com/HCIS-Lab/GaussianLSS#-installation); the exact
environment used here is pinned in [`env/environment.yml`](env/environment.yml).
The radar-specific steps are:

```bash
# 1. radar cache: accumulated points, one .npz per keyframe
#    needs the non-keyframe sweeps archive mounted when nsweeps > 1
python scripts/precompute_radar.py --version v1.0-trainval --workers 8

# 2. condition splits (rain / night / day-clear), once
#    hydra resolves its config path from the cwd, so run it from GaussianLSS/
cd GaussianLSS
python scripts/make_condition_splits.py

# 3. train both arms — identical but for the radar branch
python scripts/train.py +experiment=GaussianLSSFusion \
    trainer.max_steps=14000 init_from=$PWD/checkpoints/effb4_224_480_2.ckpt
python scripts/train.py +experiment=GaussianLSS freeze='[backbone,neck,decoder]' \
    trainer.max_steps=14000 init_from=$PWD/checkpoints/effb4_224_480_2.ckpt

# 4. evaluate on all four condition splits
scripts/eval_conditions.sh <ckpt> GaussianLSSFusion

# 5. the capacity discriminator, no retraining
scripts/eval_conditions.sh <ckpt> GaussianLSSFusion data.radar.ablate=shuffle
```

Three seeds of both arms at full scale: `scripts/run_seeds_fullscale.sh 2025 2026 2027`
(~4.2 h). Wiring test suites need no dataset and no GPU:
`python scripts/test_fusion_wiring.py`, `test_radar_grid.py`, `test_stage2_wiring.py`.

## Limitations

- **One class, one dataset.** Vehicle segmentation on nuScenes only.
- **Single seed at full scale.** Three seeds at mini scale, where the effect
  replicates with non-overlapping distributions.
- **The night bucket is 15 scenes with consecutive IDs**, so likely a few
  distinct drives rather than 15 independent samples of "night". A property of
  the nuScenes val split, not of the measurement.
- **Radar as occupancy.** The task cannot reward radar's velocity signal; a
  velocity-supervised head is the obvious next experiment.
- **Absolute IoU is not a state-of-the-art claim.** The camera path is frozen and
  the input is 224×480. The claim is the delta against a matched control under a
  fixed protocol.

## Credit

Model, training and evaluation code are from
[GaussianLSS](https://github.com/HCIS-Lab/GaussianLSS) (Lu et al.), vendored as a
subtree at `d9b0ddf` and modified for radar fusion. Their released checkpoint
`effb4_224_480_2.ckpt` initialises both arms of every experiment here.

```bibtex
@InProceedings{Lu_2025_CVPR,
    author    = {Lu, Shu-Wei and Tsai, Yi-Hsuan and Chen, Yi-Ting},
    title     = {Toward Real-world BEV Perception: Depth Uncertainty Estimation via Gaussian Splatting},
    booktitle = {Proceedings of the Computer Vision and Pattern Recognition Conference (CVPR)},
    month     = {June},
    year      = {2025},
    pages     = {17124-17133}
}
```
