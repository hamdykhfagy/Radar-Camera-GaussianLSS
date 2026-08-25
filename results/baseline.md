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
| R4 | Camera-only control, head-only Stage 1 on mini, **3 seeds** | nuScenes trainval | `val_clean`, 146 scenes | 40.72 ±0.03 | 40.30 ±0.13 | 38.75 ±0.18 | 40.94 ±0.04 |
| R3 | **Radar–camera fusion**, Stage 1 on mini, **3 seeds** | nuScenes trainval | `val_clean`, 146 scenes | **42.24 ±0.36** | **41.79 ±0.30** | **42.61 ±1.35** | **42.41 ±0.39** |
| | **Δ (R3 − R4)** | | | **+1.52** | **+1.50** | **+3.86** | **+1.47** |
| R9 | **Frozen config**: fusion + gate, 3 channels, 5 sweeps, **3 seeds** | nuScenes trainval | `val_clean`, 146 scenes | **43.27 ±0.15** | **42.42 ±0.17** | **43.76 ±0.31** | **43.53 ±0.15** |
| | **Δ (R9 − R4)** | | | **+2.55** | **+2.12** | **+5.01** | **+2.59** |
| R17 | Camera-only control, **full-scale, 3 seeds**, no selection on `val` | nuScenes trainval | `val`, 150 scenes | 40.71 ±0.04 | 40.13 ±0.02 | 38.73 ±0.04 | 40.97 ±0.04 |
| R18 | **Radar–camera fusion, full-scale, 3 seeds**, no selection on `val` | nuScenes trainval | `val`, 150 scenes | **45.29 ±0.02** | **44.94 ±0.01** | **45.69 ±0.12** | **45.37 ±0.01** |
| | **Δ (R18 − R17)** — *the headline* | | | **+4.58** | **+4.81** | **+6.95** | **+4.40** |
| R11 | Camera-only control, full-scale, 1 seed — *superseded by R17* | nuScenes trainval | `val`, 150 scenes | 40.74 | 40.09 | 39.08 | 41.01 |
| R12 | Radar–camera fusion, full-scale, 1 seed — *superseded by R18* | nuScenes trainval | `val`, 150 scenes | 45.95 | 45.66 | 46.72 | 46.00 |
| | Δ (R12 − R11), inflated ≈0.6 by checkpoint selection | | | +5.21 | +5.57 | +7.64 | +4.99 |
| R14 | Camera-only control, **Stage 2a** (decoder unfrozen) | nuScenes trainval | `val`, 150 scenes | 40.33 | 39.80 | 38.69 | 40.56 |
| R15 | **Radar–camera fusion, Stage 2a** (decoder unfrozen) | nuScenes trainval | `val`, 150 scenes | **46.44** | **46.15** | **47.78** | **46.47** |
| | **Δ (R15 − R14)** | | | **+6.11** | **+6.35** | **+9.09** | **+5.91** |

R3 and R4 are means over seeds 2025/2026/2027 (±  sample standard deviation),
reported on `val_clean`, which removes the 4 scenes they saw during mini training
— see the contamination note below. R2 on the same splits scores
41.29 / 40.85 / 39.81 / 41.49.

R2 is the baseline the fusion model must beat. Scene counts per condition:
rain 27, night 15, day-clear 111 (rain ∩ night = 3).

`mini_val` in R1 is 2 scenes, so it is not comparable to anything else here; its
only job was to prove the reproduction still runs.

### ⚠️ R3 and R4 are contaminated on `val`; use the clean rows below

nuScenes' mini splits are **subsets of the full splits**, and not in the tidy way
the names suggest:

```
mini_val   ∩ val = scene-0103, scene-0916     (checkpoint selection saw these)
mini_train ∩ val = scene-0553, scene-0796     (training saw these)
```

Every model trained on nuScenes-mini — which per D5 is all W3/W4 development —
has therefore seen 4 of the 150 scenes it is evaluated on above, two of them as
training data. That is ~161 of ~6045 val samples, **2.7% of the split**.

Three things bound the damage, and none of them is a reason to leave the numbers
uncorrected:

- It hits **R3 and R4 identically** (same `mini_train`, same schedule, same seed),
  so the Δ that carries the result is largely insulated. The absolute numbers are
  what is compromised.
- **All four scenes are day-clear.** `val_night` and `val_rain` contain no mini
  scene at all, so the night and rain columns — including the night result — were
  never contaminated.
- R2 is an upstream checkpoint trained on the real `train` split, so it is clean
  by construction; it is only listed against the same splits for comparability.

`scripts/make_clean_splits.py` derives `val_clean` (146 scenes) and
`val_day_clear_clean` (107) by removing all 10 mini scenes; `val_rain` and
`val_night` come back unchanged, which is itself the check that the night result
never depended on this. W5/W6 models trained on the real `train` split need none
of it and should keep using the original splits.

**What correcting it changed.** Every model was re-evaluated on the clean splits.
Both readings, for the seed-2025 pair (the headline table reports 3-seed means):

| | Overall | Rain | Night | Day-clear |
|---|---|---|---|---|
| R2 on `val` (150) | 41.37 | 40.85 | 39.81 | 41.58 |
| R2 on `val_clean` (146) | 41.29 | 40.85 | 39.81 | 41.49 |
| R3 on `val` | 42.03 | 41.59 | 41.05 | 42.19 |
| R3 on `val_clean` | 41.90 | 41.59 | 41.05 | 42.03 |
| R4 on `val` | 40.83 | 40.45 | 38.95 | 41.01 |
| R4 on `val_clean` | 40.75 | 40.45 | 38.95 | 40.90 |
| **Δ (R3−R4) on `val`** | +1.20 | +1.14 | +2.10 | +1.18 |
| **Δ (R3−R4) on `val_clean`** | **+1.15** | **+1.14** | **+2.10** | **+1.13** |

The delta moves by 0.05 overall and not at all on rain or night. Every model
drops slightly on `val_clean`, R2 included — the four removed scenes are simply
easier than average, which is a property of the scenes and not of contamination.
So the correction changes no conclusion. That is the expected outcome and not a
reason to have skipped it: "we checked and it moved 0.05" is a claim; "it is
disjoint" was a false one.

### Seed replication: 3 seeds, no overlap between the two models

Both models retrained at seeds 2026 and 2027 (`scripts/run_seeds.sh`), identical
in every other respect. Per-seed IoU on `val_clean`:

| Split | Model | 2025 | 2026 | 2027 | mean ± sd |
|---|---|---|---|---|---|
| overall | R4 control | 40.75 | 40.72 | 40.69 | 40.72 ±0.03 |
| | R3 fusion | 41.90 | 42.21 | 42.61 | 42.24 ±0.36 |
| night | R4 control | 38.95 | 38.62 | 38.67 | 38.75 ±0.18 |
| | R3 fusion | 41.05 | 43.32 | 43.46 | 42.61 ±1.35 |
| rain | R4 control | 40.45 | 40.20 | 40.24 | 40.30 ±0.13 |
| | R3 fusion | 41.59 | 41.65 | 42.14 | 41.79 ±0.30 |
| day-clear | R4 control | 40.90 | 40.97 | 40.96 | 40.94 ±0.04 |
| | R3 fusion | 42.03 | 42.39 | 42.81 | 42.41 ±0.39 |

**On every split the worst fusion seed beats the best control seed** — 41.90 >
40.75 overall, 41.05 > 38.95 at night, 41.59 > 40.45 in rain, 42.03 > 40.97 in
day-clear. The two distributions do not overlap anywhere, which is a stronger
statement than any mean difference.

**The night-over-day-clear ordering holds in all three seeds**, and by a wide
margin every time:

| Seed | night Δ | day-clear Δ | overall Δ |
|---|---|---|---|
| 2025 | +2.10 | +1.13 | +1.15 |
| 2026 | +4.70 | +1.42 | +1.49 |
| 2027 | +4.79 | +1.85 | +1.92 |

Two things follow that a single seed could not have told us:

**The original single-seed result was the pessimistic one.** Seed 2025 gave the
smallest gain of the three on every split; the 3-seed mean is +1.52 overall
against the +1.15 first reported, and +3.86 at night against +2.10. Reporting one
seed understated the effect — the opposite of the usual failure mode, but equally
a reason to run the seeds.

**The control is far more stable than the fusion model** (±0.03 vs ±0.36 overall,
±0.18 vs ±1.35 at night). That asymmetry is mechanistic, not noise: the control's
only trainable weights start from a pretrained head, while the fusion model's
radar encoder and fusion conv are freshly initialised, so seed variation has
something to act on. It also means the night figure is the least stable number in
this table — ±1.35 on a 15-scene bucket — and the honest reading is "radar helps
substantially more at night", not "+3.86 at night".

### Per-scene night breakdown: not carried by one scene

`val_night` is 15 scenes, so its bucket delta could in principle be one lucky
scene. IoU per night scene for the seed-2025 pair, at each scene's best threshold
(`scripts/make_scene_splits.py`, logs `..._1916` and `..._1918`):

| Scene | R4 control | R3 fusion | Δ | | Scene | R4 control | R3 fusion | Δ |
|---|---|---|---|---|---|---|---|---|
| 1059 | 41.35 | 43.12 | +1.77 | | 1067 | 34.72 | 37.38 | +2.66 |
| 1060 | 31.67 | 33.74 | +2.07 | | 1068 | 35.72 | 37.28 | +1.56 |
| 1061 | 31.67 | 35.79 | +4.12 | | 1069 | 48.64 | 51.20 | +2.56 |
| 1062 | 30.24 | 32.39 | +2.15 | | 1070 | 49.04 | 50.87 | +1.83 |
| 1063 | 41.38 | 45.13 | +3.75 | | 1071 | 43.24 | 43.13 | **−0.11** |
| 1064 | 34.69 | 36.24 | +1.55 | | 1072 | 37.37 | 43.32 | **+5.95** |
| 1065 | 33.30 | 34.72 | +1.42 | | 1073 | 37.78 | 38.43 | +0.65 |
| 1066 | 25.40 | 25.86 | +0.46 | | | | | |

**14 of 15 scenes improve**; the single regression is −0.11, which is noise. Mean
per-scene Δ is +2.16, and dropping the largest contributor (scene-1072, +5.95)
leaves +1.89 — so the bucket result is not an artefact of one or two scenes. This
is the check that would have caught a "night" effect that was really a
"one particular night drive" effect.

⚠️ **The night scenes are consecutively numbered, 1059–1073.** nuScenes numbers
scenes by recording session, so these 15 are likely a small number of night
drives in a small number of locations, not 15 independent samples of "night". The
per-scene consistency above bounds the single-scene risk but not the
single-*session* risk. This is a limitation of the nuScenes val split, not of the
measurement, and it should be stated in the report rather than solved.

### Threshold sensitivity: the result holds at every operating point

The headline IoU takes the best of {0.40, 0.45, 0.50}, and that best is chosen on
the split being reported — so a Δ between two models mixes the model difference
with each model's luck at picking an operating point on the evaluation data. R3
and R4 do in fact land on different thresholds (0.45 and 0.40), which is exactly
the situation where that matters.

`IoUMetric` computes all three thresholds and previously reported only the
maximum; it now emits every one. The full grid on the clean splits:

| Split | Model | @0.40 | @0.45 | @0.50 | best |
|---|---|---|---|---|---|
| `val_clean` | R4 control | **40.75** | 40.61 | 38.06 | 40.75 |
| | R3 fusion | 41.12 | **41.90** | 39.72 | 41.90 |
| | **Δ** | **+0.37** | **+1.29** | **+1.66** | **+1.15** |
| `val_night_clean` | R4 control | **38.95** | 38.53 | 35.47 | 38.95 |
| | R3 fusion | 40.52 | **41.05** | 38.32 | 41.05 |
| | **Δ** | **+1.57** | **+2.52** | **+2.85** | **+2.10** |
| `val_rain_clean` | R4 control | **40.45** | 40.01 | 37.17 | 40.45 |
| | R3 fusion | 41.04 | **41.59** | 39.11 | 41.59 |
| | **Δ** | **+0.59** | **+1.58** | **+1.94** | **+1.14** |
| `val_day_clear_clean` | R4 control | **40.90** | 40.88 | 38.46 | 40.90 |
| | R3 fusion | 41.15 | **42.03** | 39.97 | 42.03 |
| | **Δ** | **+0.25** | **+1.15** | **+1.51** | **+1.13** |

**R3 beats R4 at all three thresholds on all four splits** — 12 of 12
comparisons, never by less than +0.25. The threshold-selection objection is
therefore moot for this result: no choice of a fixed common operating point
reverses it, and the best-of-three convention is not doing any work.

The night-over-day-clear ordering also survives every threshold (+1.57 vs +0.25
at 0.40, +2.52 vs +1.15 at 0.45, +2.85 vs +1.51 at 0.50). The *ratio* is
threshold-dependent — 6.3× at 0.40 down to 1.9× at 0.50 — so "radar helps at
night" is robust while "roughly twice as much" is an artefact of the operating
point it happens to be quoted at. The report should claim the ordering, not the
multiple.

The smallest margin, +0.25 on day-clear at 0.40, is the number a sceptical reader
should be handed first.

**R4 is the comparison that counts, not R2.** R3 was trained on nuScenes-mini
(10 scenes, 2000 steps) with the camera path frozen and the head trainable, so
part of any gain over R2 is head fine-tuning rather than radar. R4 is that exact
recipe with the radar branch absent: same frozen modules, same 2000 steps, same
`init_from` checkpoint, same seed. The only difference between R3 and R4 is
whether radar exists. This is D3's "retrain the camera-only model yourself under
the identical schedule and compare against *that*".

**Reading R3 vs R4.** Radar helps on every split, and substantially more at night
(+3.86) than in day-clear (+1.47). The night-to-day-clear gap closes from 2.19
(R4) to −0.20 (R3): with radar, the fusion model is no worse at night than in
daylight, which is the effect this project set out to measure. Rain (+1.50)
tracks day-clear rather than night, so on this evidence the benefit is a
low-light effect more than a precipitation one.

The ordering survives every robustness check available at this scale — all three
seeds, all three IoU thresholds, and 14 of 15 individual night scenes — and the
two models' seed distributions do not overlap on any split. What does *not*
survive is any precise multiple: the night-to-day-clear ratio ranges from 1.9× to
6.3× across thresholds and 1.9× to 3.3× across seeds. Claim the ordering, never
the multiple.

Remaining caveats, both structural rather than fixable here: the night bucket is
15 scenes with **consecutive IDs** (likely few distinct drives, see below), and
3 of them are also rain scenes.

**R4 is worse than R2** (40.75 vs 41.29). Fine-tuning the head on 10 mini scenes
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

> **Corrected in W8, and the statistic replaced.** "Bit-for-bit" holds for every
> *learnable* weight and not for the BatchNorm buffers. Frozen modules were put
> back into train mode after every mid-epoch validation (fixed in `8b3eae5`;
> `ModelModule.train` documents the mechanism), so their running statistics kept
> updating. These mini rows are unaffected in practice — they validate once per
> epoch, so the epoch-start hook restored eval mode before the next training
> batch, which is exactly why their `num_gaussians` agree — but R11 and R12
> validate twice per epoch and theirs do not agree (4407.9 vs 4369.7). The check
> itself was therefore weaker than it looked: it is sensitive to BN drift, which
> is harmless, as well as to a genuinely unfrozen path, which is not. It is
> superseded by a direct comparison of the weights, which is what the claim was
> always about:
>
> ```
> learnable tensors in backbone+neck differing from effb4_224_480_2.ckpt
>   R11 0/526   R12 0/526   R14 0/526   R15 0/526
> ```
>
> Zero in all four full-scale runs. The single-variable claim stands on that,
> not on `num_gaussians`.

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

## Capacity discriminator: is the gain radar, or 146K extra parameters? (W4)

R3 carries 146K more trainable parameters than R4 (113K radar encoder, 33K fusion
conv), so R3 − R4 on its own cannot separate radar *information* from added
capacity. The test needs no retraining: re-evaluate R3's weights with the radar
input corrupted. The parameters stay present and trained in every row below; only
the input changes.

- **zeroed** — the radar grid replaced by all zeros. Empty cells already hold 0 in
  every channel and normalisation is scale-only, so this is exactly what "no
  returns anywhere" rasterises to: a dead sensor, not an out-of-distribution
  input. Doubles as the sensor-failure robustness number.
- **shuffled** — each scene reads another scene's radar cache, index-matched
  within the scene under a fixed derangement (`RADAR_SHUFFLE_SEED = 4242`, no
  scene donates to itself). Sweep count, sparsity, accumulation and ego-motion
  statistics are all preserved; only the correspondence to the camera view is
  broken. This is the sharper of the two tests.

3-seed means ± sd on `val_clean`, seeds 2025/2026/2027:

| Split | R4 control | R3 intact | R3 radar zeroed | R3 radar shuffled |
|---|---|---|---|---|
| overall | 40.72 ±0.03 | **42.24 ±0.36** | 40.17 ±0.56 | 38.75 ±1.34 |
| rain | 40.30 ±0.13 | **41.79 ±0.30** | 39.92 ±0.46 | 39.01 ±0.94 |
| night | 38.75 ±0.18 | **42.61 ±1.35** | 38.46 ±0.32 | 35.00 ±2.24 |
| day-clear | 40.94 ±0.04 | **42.41 ±0.39** | 40.31 ±0.61 | 38.93 ±1.32 |

Relative to the R4 control:

| Split | intact | zeroed | shuffled |
|---|---|---|---|
| overall | +1.52 | −0.55 | −1.97 |
| rain | +1.50 | −0.37 | −1.29 |
| night | +3.86 | −0.29 | −3.75 |
| day-clear | +1.47 | −0.63 | −2.02 |

**The gain is radar information, not capacity.** Shuffling removes the entire
+1.52 and puts the model *below* camera-only — in 12 of 12 seed×split
comparisons. A model that had merely grown larger would be unaffected by which
scene's radar it received. Being actively harmed by mismatched radar is only
possible for a model reading the channel's contents, so this is a positive
result, not just the absence of a negative one.

**Wrong radar is worse than no radar**, on all four splits and in 12 of 12
seed×split comparisons (intact > zeroed > shuffled without exception). Zeroing
removes the information; shuffling removes it *and* substitutes plausible,
correctly-distributed false occupancy evidence, which the model acts on. The gap
is widest at night (38.46 vs 35.00), where the model relies on radar most.

**Dead radar degrades gracefully.** Zeroed sits 0.29–0.63 below control on the
3-seed means (per-seed range 0.14–1.18 overall; 11 of 12 below control, seed
2027's night marginally above at +0.04). So a radar failure costs roughly half a
point against camera-only rather than collapsing the model — worth stating as a
range, since it is consistently *below* control rather than equal to it. The
likely cause is that the fusion conv has adapted its camera-path weighting to a
world where radar carries signal, so a permanently blank channel is slightly off
the distribution the head was tuned for, even though any individual blank cell is
not.

**Reliance predicts vulnerability, monotonically.** Per seed, the night gain from
intact radar and the night damage from shuffled radar track each other:

| Seed | night gain (intact − control) | night damage (shuffled − control) |
|---|---|---|
| 2025 | +2.10 | −1.43 |
| 2026 | +4.70 | −4.41 |
| 2027 | +4.79 | −5.41 |

This also explains the standard deviations: the ablated columns carry much more
seed spread (±2.24 at night) than the control (±0.18), because the seeds differ
mainly in *how much* they learned to lean on radar, and corrupting the input
amplifies exactly that difference. There is no fixed "shuffled floor" — night
shuffled ranges 33.26–37.52 across seeds — so the damage is a property of the
model's reliance, not of the corrupted input.

One seed was enough to settle the capacity question; the monotone relationship
above exists only because all three were run.

**Caveats.** Best-threshold selection moves under ablation (several ablated rows
select 0.40 where their intact counterpart selected 0.45), which is expected —
corrupting the input changes the score map's calibration — but it means these
rows are best-of-{0.40,0.45,0.50} like every other row here rather than pinned to
the intact model's operating point. Per-split thresholds are in the logs. The
shuffle donor permutation is fixed across seeds by design, so seed variance is
not confounded with donor variance.

## Ablation: are the velocity channels doing anything? (W4)

The rasterized grid carries 5 channels — `[0] count, [1] RCS, [2] vx_comp,
[3] vy_comp, [4] time lag`. R7 is R3 retrained on `[0, 1, 4]`: same recipe, same
three seeds, same 2000 steps, velocity removed. The channels are **dropped**
(`radar_encoder.inC: 3`), not zeroed — a zeroed channel is constant across the
dataset, so its 1152 encoder weights receive no gradient and sit at
initialisation for the whole run. Counting inert parameters as "capacity held
constant" would have been cosmetic, and the W4 discriminator above is precisely
about not making that kind of claim.

3-seed means ± sd on `val_clean`, seeds 2025/2026/2027:

| Split | R4 control | R3 (5 ch) | R7 no velocity (3 ch) | Δ (R7 − R3) | R7 − control |
|---|---|---|---|---|---|
| overall | 40.72 ±0.03 | 42.24 ±0.36 | **42.66 ±0.11** | +0.42 ±0.42 | **+1.94** |
| rain | 40.30 ±0.13 | 41.79 ±0.30 | **41.98 ±0.03** | +0.19 ±0.33 | **+1.68** |
| night | 38.75 ±0.18 | 42.61 ±1.35 | **42.99 ±0.23** | +0.38 ±1.25 | **+4.25** |
| day-clear | 40.94 ±0.04 | 42.41 ±0.39 | **42.87 ±0.12** | +0.46 ±0.47 | **+1.93** |

**Velocity contributes nothing measurable.** The whole fusion gain survives
without it — +1.94 over control on 3 channels against +1.52 on 5. This is the
predicted outcome, not a surprise: D1 records that radar velocity is *radial
only* (cross-traffic reads as near-stationary) and that 91% of returns have
`|v_comp| < 0.5 m/s`, while the task is vehicle occupancy segmentation, which has
no mechanism to reward a motion signal. The ablation confirms a limitation that
was stated in advance rather than discovering one.

**R7 is not better than R3.** The +0.42 overall is inside the noise: per-seed
paired differences are +0.87 / +0.35 / +0.04, a spread as large as the effect
itself. The claim this table supports is "no measurable difference", not "removing
velocity helps".

**What is real is the variance collapse.** R7's seed spread is a fraction of
R3's — ±0.11 vs ±0.36 overall, and **±0.23 vs ±1.35 at night**, a ~6× reduction
on the least stable number in this file:

| Split | R3 (5 ch) sd | R7 (3 ch) sd |
|---|---|---|
| overall | ±0.36 | ±0.11 |
| rain | ±0.30 | ±0.03 |
| night | ±1.35 | ±0.23 |
| day-clear | ±0.39 | ±0.12 |

The mechanism is the same physics: two channels that are near-zero almost
everywhere and carry no task-relevant signal still give a freshly-initialised
encoder something seed-dependent to fit. Removing them removes variance, not
information. Concretely, R3's weakest seed was 2025 at night (41.05, against
43.32 and 43.46); R7 has no equivalent bad seed (42.85 / 42.87 / 43.26).

**Scope.** Mini-scale, one class, occupancy task. This is a configuration result
for *this* study, not a claim that radar velocity is useless — a velocity-aware
task (motion forecasting, or a velocity-supervised head) is the obvious next
experiment and is already listed as future work.

## Ablation: how much does multi-sweep accumulation buy? (W4)

R8 is R7 retrained on a 1-sweep radar cache — same recipe, same three seeds, same
frozen 3-channel input. The two caches cannot share a directory (one manifest,
one `nsweeps`, colliding `radar_<token>.npz` names), so `radar.cache_dir` selects
between them and the 5-sweep cache is untouched. Building the 1-sweep cache takes
27 s and 133 MB for all 850 scenes, and unlike `nsweeps=5` it reads only keyframe
`.pcd` files, so it does not need the non-keyframe sweeps archive mounted.

A 1-sweep grid could not be filtered out of the 5-sweep cache. The cache stores a
per-point `times` value, but the five radars fire up to 73 ms apart against a
~77 ms sweep period, so the per-sweep clusters overlap and no global threshold
separates them; some samples would get 4 radars and others 6 sweeps' worth. It
had to be built.

3-seed means ± sd on `val_clean`, seeds 2025/2026/2027:

| Split | R4 control | R7 (5 sweeps) | R8 (1 sweep) | Δ (1 − 5) | R8 − control |
|---|---|---|---|---|---|
| overall | 40.72 ±0.03 | **42.66 ±0.11** | 41.99 ±0.05 | **−0.67 ±0.15** | +1.27 |
| rain | 40.30 ±0.13 | **41.98 ±0.03** | 41.27 ±0.07 | −0.71 ±0.05 | +0.98 |
| night | 38.75 ±0.18 | **42.99 ±0.23** | 42.47 ±0.14 | −0.53 ±0.11 | +3.72 |
| day-clear | 40.94 ±0.04 | **42.87 ±0.12** | 42.20 ±0.05 | −0.67 ±0.16 | +1.26 |

**Accumulation is load-bearing.** Unlike the velocity ablation, this is a real
effect: all 12 seed×split differences are negative, and the spread of the
difference (±0.15 overall) is small against the −0.67 effect. The two
distributions do not overlap. This is the result that justifies W2's decision to
write a custom multi-sweep accumulation rather than take the devkit's — 5 sweeps
raise grid occupancy from 0.37% to 1.25% and buy 0.67 IoU for it.

**One sweep is nonetheless most of the gain.** R8 beats camera-only by +1.27
overall and **+3.72 at night** — 96% of R7's night advantage from a single sweep
on a 99.6%-empty grid. So the night benefit is not an accumulation effect: it
comes from radar seeing anything at all where the camera degrades. Accumulation
adds a roughly uniform 0.5–0.7 across all four conditions, consistent with
"denser evidence everywhere" rather than a condition-specific mechanism.

**Confound, stated rather than hidden.** At 1 sweep the lag channel is nearly
constant — every return sits within ±0.035 s of the keyframe — so R8's third
channel carries almost no information and the model is effectively 2-channel.
The −0.67 is therefore "5 sweeps vs 1 sweep as configured", not a clean
measurement of point density alone. Separating the two would need a fourth arm
(1 sweep, count + RCS only); it was judged not worth a training run against the
W4 ablation budget.

**Frozen config keeps `nsweeps: 5`.** The cost is a 5× larger cache and a
dependency on the non-keyframe sweeps archive, which is the component that goes
missing after a reboot — it is a loop-mounted image on an external drive, and
`docs/WEEK2.md` §7 has the two commands that re-mount it. W5 must have it mounted
before the full-scale cache build.

## Gated fusion: the plan's optional row (W4)

R9 replaces plain concat-and-add with a per-location gate on the fusion residual:

```
x = x + sigmoid(gate(cat(x, radar))) * fusion(cat(x, radar))
```

`gate` is a 3×3 conv to a single logit (2,305 parameters). The sigmoid of one
logit *is* the 2-way softmax over the camera/radar logits the plan specifies —
written this way so the zero-init identity survives: `fusion` is still zero at
step 0, so the output equals the camera-only model exactly, for any gate value.
Mixing the two sources directly (`w0*x + w1*fusion`) would halve the camera
features at initialisation and hand the frozen decoder an input it was never
trained on. Everything else is the frozen config: 5 sweeps, channels `[0, 1, 4]`,
`freeze: [backbone, neck, decoder]`, 2000 steps, same three seeds.

| Split | R4 control | R7 plain concat | R9 gated | Δ (R9 − R7) | R9 − control |
|---|---|---|---|---|---|
| overall | 40.72 ±0.03 | 42.66 ±0.11 | **43.27 ±0.15** | +0.61 ±0.10 | **+2.55** |
| rain | 40.30 ±0.13 | 41.98 ±0.03 | **42.42 ±0.17** | +0.44 ±0.14 | **+2.12** |
| night | 38.75 ±0.18 | 42.99 ±0.23 | **43.76 ±0.31** | +0.77 ±0.51 | **+5.01** |
| day-clear | 40.94 ±0.04 | 42.87 ±0.12 | **43.53 ±0.15** | +0.66 ±0.09 | **+2.59** |

**The criterion was set before the runs**: adopt only if gated beats plain on
overall *and* night with non-overlapping seed distributions. It clears that on
all four splits — the worst gated seed beats the best plain seed everywhere
(43.14 > 42.77 overall, 43.50 > 43.26 night, 42.26 > 42.00 rain, 43.41 > 43.00
day-clear).

### The gate is not a camera-side trick

2,305 new parameters and a spatially adaptive scaling of the residual could raise
IoU without using radar any better — the gate sees `cat(camera, radar)` and could
condition on the camera half alone. The W4 discriminator settles it. Shuffled
radar, gated model, 3 seeds:

| Split | R9 intact | R9 shuffled | vs control | damage | R3's damage, for scale |
|---|---|---|---|---|---|
| overall | 43.27 | 38.44 | −2.28 | −4.83 | −3.49 |
| rain | 42.42 | 38.31 | −1.99 | −4.11 | −2.79 |
| night | 43.76 | 35.09 | −3.65 | −8.67 | −7.61 |
| day-clear | 43.53 | 38.75 | −2.19 | −4.78 | −3.48 |

Shuffling hurts the gated model **more** than it hurt R3, and drops it below
camera-only in 12 of 12 seed×split comparisons. Gating increases the model's
dependence on radar rather than substituting for it.

### The gate learned a spatial prior, not per-sample trust

`val/gate_mean` was logged per condition split to test whether the gate opens
wider where cameras degrade. It does not — and the honest reading is that the
gate is not input-adaptive at all:

| | rain | day-clear | overall | night |
|---|---|---|---|---|
| gate_mean | 0.5517 ±0.0224 | 0.5486 ±0.0230 | 0.5485 ±0.0229 | 0.5392 ±0.0232 |

Night is *lower* than day-clear, reproducibly (−0.0103 / −0.0089 / −0.0090 across
the three seeds) but by a hair. The decisive observation is that feeding the model
**another scene's radar barely moves the gate at all**: 0.5373 → 0.5378 overall,
0.5271 → 0.5274 at night. A gate implementing per-sample sensor arbitration would
close when the radar is wrong. This one does not.

So the mechanism is a **static spatial prior** — a learned map of where in the BEV
grid radar evidence is worth applying — not dynamic trust. That is a weaker claim
than "the model learned when to trust radar" and it is the one the evidence
supports. Two caveats on the statistic itself: a global spatial mean is dominated
by the ~99% of cells with no returns, and the values sit close to the 0.5
initialisation throughout, so the gate's behaviour *where returns exist* is not
resolved by this number. Visualising the gate map per sample would settle it and
is the obvious next check if this reaches the report.

## Full scale: training on the real `train` split (W6)

Everything above is mini-scale development (D5). R11/R12 are the same frozen
config trained on the **700-scene `train` split** — 28,000 steps (4 epochs at
batch 4), `init_from` the released camera checkpoint, seed 2025, `val_check_interval
0.5`. Evaluated on the **original** splits: these models never saw a val scene, so
the `val_clean` correction does not apply and must not be used here.

| Split | R2 released ckpt | R11 control | R12 fusion | Δ (R12 − R11) | Δ vs R2 |
|---|---|---|---|---|---|
| overall | 41.37 | 40.74 | **45.95** | **+5.21** | +4.58 |
| rain | 40.85 | 40.09 | **45.66** | **+5.57** | +4.81 |
| night | 39.81 | 39.08 | **46.72** | **+7.64** | +6.91 |
| day-clear | 41.58 | 41.01 | **46.00** | **+4.99** | +4.42 |

**The gain roughly doubles at full scale** — +5.21 against mini's +2.55, and
+7.64 at night against +5.01. The mechanism is consistent with the design: the
camera path is frozen, so the radar branch and head are the only components
learning, and they are exactly the parts that benefit from going from ~320 to
~28,000 training samples. The night ordering that has held since W3 holds here
too, and more strongly.

**The result does not depend on the control being weak.** R12 also beats the
released camera checkpoint by **+4.58** on the same 150 scenes. R11 does sit 0.63
*below* R2, the same head-refresh penalty measured at mini (R4 below R2 by 0.54) —
fine-tuning a head that was trained under a 50-epoch schedule for 4 epochs costs a
little. It affects the absolute control number, not the single-variable comparison.

### Discriminator at full scale

The capacity question was settled at mini; it was re-run here because the effect
size is much larger. R12's own weights, radar shuffled scene-to-scene:

| Split | R11 control | R12 intact | R12 shuffled | damage | vs control |
|---|---|---|---|---|---|
| overall | 40.74 | 45.95 | 39.35 | **−6.60** | −1.39 |
| rain | 40.09 | 45.66 | 39.18 | −6.48 | −0.91 |
| night | 39.08 | 46.72 | 36.92 | **−9.80** | −2.16 |
| day-clear | 41.01 | 46.00 | 39.54 | −6.46 | −1.47 |

Wrong-scene radar erases the entire +5.21 and puts the model below camera-only on
all four splits, with the 146K radar parameters still present and trained. The
damage is *larger* than at mini (−6.60 vs −4.83 overall), which is the expected
direction: a model trained on 28,000 samples leans on radar harder than one
trained on 320, so corrupting it costs more.

### Caveats

- **Single seed** (2025). Mini-scale seed spread for the gated config was ±0.15
  overall and ±0.31 at night, so the +5.21 is far outside plausible seed noise —
  but the third decimal place is not established at full scale.
- **Checkpoint selection.** `ModelCheckpoint` keeps the best epoch by
  `val/metrics/mIoU`, and validation ran on `val` — the reporting split. So each
  arm is the best of 8 measurements on the set it is reported on. Consistent with
  every row in this file, but it inflates both arms, and the arms peaked at
  different points (control step 14,065, fusion step 21,098 of 28,000), so the
  bias does not cleanly cancel in the delta.
- **Inherited initialisation.** Both arms start from the authors' released
  checkpoint; that it saw only `train` is taken from the paper rather than
  verified here. Shared by both arms, so the delta is unaffected.
- The first evaluation of these checkpoints accidentally ran on the `_clean`
  splits (a stale `SPLITS` export). Re-run on the original splits; the difference
  was +0.08 for control and +0.09 for fusion, consistent with the 0.05 shift W3
  measured. `eval_conditions.sh` now records the split set in its log header so
  the mistake is visible rather than silent.

## Three seeds at full scale, and the price of checkpoint selection (W8)

R17/R18 repeat the full-scale Stage-1 comparison at seeds 2025/2026/2027 with two
changes, both applied identically to each arm: they fit `train_fit` (680 scenes)
and monitor `train_sel` (20 held out of `train`), so **no checkpoint is selected
on the reporting split**; and they report `final.ckpt`, the end-of-training state
chosen by no metric at all. 14,000 steps, `scripts/run_seeds_fullscale.sh`.

| Split | R17 control | R18 fusion | **Δ** | worst fusion seed vs best control seed |
|---|---|---|---|---|
| overall | 40.71 ±0.04 | **45.29 ±0.02** | **+4.58** | 45.27 > 40.74 |
| rain | 40.13 ±0.02 | **44.94 ±0.01** | **+4.81** | 44.93 > 40.14 |
| night | 38.73 ±0.04 | **45.69 ±0.12** | **+6.95** | 45.57 > 38.76 |
| day-clear | 40.97 ±0.04 | **45.37 ±0.01** | **+4.40** | 45.36 > 41.01 |

Per-seed, `val` overall: control 40.74 / 40.72 / 40.67, fusion 45.30 / 45.27 /
45.29.

**The seed spread is an order of magnitude smaller than at mini scale** — ±0.02
against ±0.36 overall, ±0.12 against ±1.35 at night. Both arms now see ~28,000
training samples instead of ~320, so the seed has far less to act on. The night
figure, the least stable number in this file since W3, is finally tight.

### Checkpoint selection was worth ≈0.6 IoU, to one arm only

R18 lands 0.66 *below* R12 while R17 lands 0.03 below R11. The control is
unchanged and the fusion arm lost two-thirds of a point, which is not what a
change in training budget looks like — both arms got the identical treatment.

W6 flagged the cause and could not price it: `ModelCheckpoint` kept the best
epoch by `val/metrics/mIoU`, and validation ran on `val`, the reporting split, so
"each arm is the best of 8 measurements on the set it is reported on ... the bias
does not cleanly cancel in the delta". The W6 convergence table shows why it
cancels so badly: the fusion arm oscillated in a 45.4–46.0 band across its eight
validation points while the control was flat within 0.18. Taking the maximum of
eight noisy measurements on the reporting split is worth ~0.6 IoU to a noisy arm
and ~0 to a flat one.

So **+5.21 was inflated by roughly 0.6, all of it on the fusion side**, and
+4.58 is the same comparison with the mechanism removed rather than bounded.
The three differences between the two sets — selection split, 14,000 vs 28,000
steps, 680 vs 700 training scenes — are all applied to both arms; only the first
can produce a one-sided change.

This is why the headline number went *down* when the study got more careful. The
direction is the reassuring part: a bias that had been declared, then measured,
then removed.

### What did not change

The night-over-day-clear ordering holds and is now measured at +6.95 vs +4.40,
with non-overlapping seed distributions on every split — the worst fusion seed
beats the best control seed by 4.53 overall and 6.81 at night. Rain (+4.81)
tracks day-clear rather than night, as at every earlier scale, so the benefit
remains a low-light effect more than a precipitation one.

### Discriminator, re-run on these checkpoints

R19 is R18's seed-2025 weights with radar shuffled scene-to-scene. Re-run rather
than inherited from R13, so that the headline and the evidence for it come from
the same checkpoint:

| Split | R17 control (seed 2025) | R18 intact | R19 shuffled | damage | vs control |
|---|---|---|---|---|---|
| overall | 40.74 | 45.30 | 39.45 | **−5.85** | −1.29 |
| rain | 40.14 | 44.95 | 39.24 | −5.71 | −0.90 |
| night | 38.75 | 45.68 | 36.70 | **−8.98** | −2.05 |
| day-clear | 41.01 | 45.38 | 39.65 | −5.73 | −1.36 |

Wrong-scene radar again erases the entire gain and puts the model below
camera-only on all four splits, with the 146K radar parameters present and
trained. The damage is smaller than R13's (−5.85 vs −6.60 overall) for the same
reason the delta is smaller: R13 was measured on a val-selected checkpoint whose
intact score was inflated. The shuffled *absolute* barely moves between the two
(39.45 vs 39.35), which is the expected behaviour — selection bias inflates the
intact score, not the corrupted one.

### Caveats

- These runs postdate the frozen-BatchNorm fix (`8b3eae5`) and R11/R12 predate
  it, so the two sets are not bit-comparable and must not be pooled. The fix
  affects both arms of each set identically.
- The discriminator is one seed (2025). The mini-scale version was run at three
  and was monotone across them.
- `train_sel` is *not* a generalisation estimate — it sits ~15 IoU above `val`
  because nuScenes scenes are consecutive segments of longer drives. It is used
  only to stop, never reported.
- Still one dataset, one class, and a 15-scene night bucket with consecutive IDs.

## Stage 2a: unfreezing the decoder (W8)

R14/R15 continue R11/R12 with the **decoder unfrozen** — backbone and neck stay
frozen — for 14,000 further steps (~2 epochs) at base LR 1e-4 with the decoder at
1e-5. Both arms identical but for radar. Checkpoints are selected on `train_sel`,
20 scenes held out of `train`, so for the first time in this file selection never
touches the reporting split; `val` remains the full 150 scenes.

| Split | R11 ctrl | R12 fusion | Δ S1 | R14 ctrl | R15 fusion | **Δ S2a** |
|---|---|---|---|---|---|---|
| overall | 40.74 | 45.95 | +5.21 | 40.33 | **46.44** | **+6.11** |
| rain | 40.09 | 45.66 | +5.57 | 39.80 | **46.15** | **+6.35** |
| night | 39.08 | 46.72 | +7.64 | 38.69 | **47.78** | **+9.09** |
| day-clear | 41.01 | 46.00 | +4.99 | 40.56 | **46.47** | **+5.91** |

Rows are `final.ckpt`, the end-of-training state selected by no metric. On
`best.ckpt` the deltas are +5.72 / +6.11 / +8.38 / +5.49 — same direction,
0.3-0.7 smaller. Nothing here depends on which is reported.

**The delta grew; it did not compress.** The prediction written down before the
run was the opposite — that unfreezing would help the control more, since the
control has more to gain from a refreshed decoder. Instead the control *fell*
0.41 and fusion rose 0.49.

**But the capacity hypothesis is mostly falsified.** Stage 2a was run because the
W6 curves were flat and the natural corollary was that capacity, not data, was
binding: Stage 1 trains 591K of 8.47M parameters. Unfreezing the decoder — 5.7M
parameters, the largest arithmetic block in the model (19.01 of 68.31 GMAC),
sitting directly downstream of the fusion point — bought the fusion arm **+0.49
IoU**. That is not what a capacity-bound model does. Whatever separates 46.44
from the 57.3 that a related model reports on this base architecture, the frozen
decoder was worth about half a point of it; the rest must be resolution and
end-to-end backbone training.

**The control got worse on `val` while looking much better on `train_sel`** —
55.25 there against 40.33 here, and 0.41 below its own Stage-1 self. Stage 2a
fits the training distribution harder without generalising. This is the matched
control earning its keep: the fusion arm's +4.35 on `train_sel` would otherwise
have read as progress rather than as two arms drifting apart.

⚠️ **`train_sel` is not a generalisation estimate and must not be reported as
one.** It sits ~15 IoU above `val` for both arms. nuScenes scenes are consecutive
segments of longer drives, so 20 scenes held out of `train` share sessions and
locations with the 680 that were fitted. It is a valid *stopping* signal — which
is all it is used for — and its ranking did not even transfer: `final` beats
`best` on `val` for the fusion arm despite losing on `train_sel`. Within-run
spread was 0.25, so that is noise, not a defect, but it is the reason to keep
reporting both checkpoints.

### Convergence: Stage 2a converged as fast as Stage 1

Validation IoU on `train_sel` at the eight validation points:

| | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | spread |
|---|---|---|---|---|---|---|---|---|---|
| R14 control | **55.49** | 55.30 | 55.25 | 55.31 | 55.39 | 55.23 | 55.32 | 55.25 | 0.26 |
| R15 fusion | 59.43 | 59.47 | 59.59 | 59.61 | **59.68** | 59.46 | 59.61 | 59.60 | 0.25 |

Flat from the first point in both arms. The bumpy-curve risk that motivated the
selection split did not materialise — which does not retire the split, since
"the curve turned out flat" is only knowable afterwards.

### Discriminator at Stage 2a

R16 is R15's own weights with radar shuffled scene-to-scene:

| Split | R14 ctrl | R15 intact | R16 shuffled | damage | vs control |
|---|---|---|---|---|---|
| overall | 40.33 | 46.44 | 39.12 | **−7.32** | −1.21 |
| rain | 39.80 | 46.15 | 38.90 | −7.25 | −0.90 |
| night | 38.69 | 47.78 | 36.56 | **−11.22** | −2.13 |
| day-clear | 40.56 | 46.47 | 39.36 | −7.11 | −1.20 |

Wrong-scene radar again erases the entire gain and puts the model below
camera-only on all four splits. The damage is larger than at Stage 1 (−7.32 vs
−6.60 overall, −11.22 vs −9.80 at night) while the shuffled *absolute* is
essentially unchanged (39.12 vs 39.35) — the model leans on radar harder, so the
same corrupted input costs it more.

### The gate is still not input-adaptive

The Stage-2a config recorded a prediction before the run: if the frozen decoder
was what confined the gate to a static spatial prior, `val/gate_mean` should
become input-responsive once the decoder could learn. It does not.

| | rain | night | day-clear | overall |
|---|---|---|---|---|
| intact | 0.4043 | 0.3926 | 0.3972 | 0.3981 |
| shuffled | 0.4039 | 0.3926 | 0.3969 | 0.3979 |

Another scene's radar moves the gate by 0.0004 / 0.0000 / 0.0003 — the same
non-response W4 measured at 0.0005 with the decoder frozen. The prediction is
falsified and the frozen decoder was not the explanation.

What *did* change is the level: ≈0.549 at Stage 1, ≈0.398 here, so the gate has
moved decisively off its 0.5 initialisation and learned a stronger prior. The
night-below-day-clear ordering survives (0.3926 vs 0.3972). The W4 reading stands
unchanged and is now tested twice: **a static spatial prior, not per-sample
sensor arbitration.**

### Caveats

- Single seed, and the effect being claimed here (+0.49 absolute on the fusion
  arm) is far smaller than at Stage 1, so it is the least seed-protected number
  in this file. The *delta* (+6.11) is not: it is an order of magnitude above
  plausible seed noise.
- Both arms inherit R11/R12, which are `last.ckpt` files selected on `val`. The
  starting point therefore carries the old selection bias identically in both
  arms; the delta is unaffected, the absolutes are not.
- Frozen-module BatchNorm buffers drifted during training in these runs and in
  W6's (see the correction above; fixed in `8b3eae5`). No learnable camera-path
  weight moved in any of them.

## Efficiency: what the radar branch costs (W7)

D3's secondary numbers. Both arms in one process, interleaved, batch 1, fp32,
200 timed iterations each over 100 real `val` samples, on one RTX 5070.
**Ratios only** — absolute FPS here is not comparable to the paper's Table 3
(different GPU, unstated in the paper).

| | camera (R11) | fusion (R12) | delta |
|---|---|---|---|
| latency p50 | 22.39 ms | 24.02 ms | **+1.62 ms (+7.3%)** |
| latency p99 | 23.22 ms | 24.94 ms | +1.72 ms (+7.4%) |
| peak memory | 360.6 MiB | 361.6 MiB | +1.0 MiB (+0.3%) |
| parameters | 8.32 M | 8.47 M | +1.8% |
| conv+linear | 68.31 GMAC | 74.21 GMAC | +8.6% |

Four runs span +7.3% to +8.1% on p50; report ~+8%. Per-stage p50 on the fusion
arm: backbone 12.78, neck 2.53, decoder 2.00, head 1.76, gs_render 0.82,
radar_encoder 0.51, gate 0.50, fusion 0.13, unhooked tensor ops 2.97.

**Cross-check:** the paper reports 0.36 GiB for the camera-only model; we measure
0.352 GiB independently. The memory advantage that motivated building on
GaussianLSS survives fusion (+1 MiB).

Radar preprocessing per keyframe, CPU, single-threaded: 8.97 ms p50 with the
`.pcd` files in RAM (95% of it accumulation), 2.12 ms for the incremental
one-sweep path a deployment would run, 0.67 ms from the W2 cache. A first touch
off this machine's external sweeps drive costs 205 ms p50 / 744 ms p99 — that is
storage, not method, and belongs nowhere near the efficiency claim.

End-to-end: **+8%** GPU-only, **+10%** with a rolling sweep buffer, **+17%** if
CPU and GPU never overlap. **+8% is the measured GPU cost and the number to lead
with**, +10% is the realistic deployed cost, and +17% is a floor-of-effort bound;
which applies is an implementation choice, not a property of the method.

```bash
cd GaussianLSS
python scripts/bench_latency.py +experiment=GaussianLSSFusion \
    +ckpt=logs/GaussianLSS/2026_0815_075800/checkpoints/last.ckpt \
    +ckpt_camera=logs/GaussianLSS/2026_0815_063900/checkpoints/last.ckpt
```

| # | Date | Commit | Artifact | Notes |
|---|------|--------|----------|-------|
| B1 | 2026-08-15 | `86da0f6` | `bench_latency_20260815_1751.json` | the row above |
| B2 | 2026-08-15 | `23730bb` | `bench_latency_20260815_1723.json` | cold-disk preprocessing only; pre-commit script version |

## Run provenance

| # | Date | Commit | Checkpoint | Seed | Threshold | Raw log |
|---|------|--------|------------|------|-----------|---------|
| R1 | 2026-08-04 | `95f4e39` (submodule `d9b0ddf`) | `effb4_224_480_2.ckpt` (upstream release, visibility-2) | 2025 | 0.45 | `w1_baseline_mini_20260804_2355.log` |
| R2 | 2026-08-07 | `7de5965` | `effb4_224_480_2.ckpt` (upstream release, visibility-2) | 2025 | 0.45 | `eval_conditions_20260807_0204.log` |
| R3 | 2026-08-11 | `95a4316` (W3 wiring) | `logs/GaussianLSS/2026_0811_172106/checkpoints/last.ckpt` | 2025 | 0.45 | `eval_conditions_20260811_1828.log` (clean), `..._1729.log` (`val`) |
| R4 | 2026-08-11 | `95a4316` (W3 wiring) | `logs/GaussianLSS/2026_0811_174016/checkpoints/last.ckpt` | 2025 | 0.40 | `eval_conditions_20260811_1834.log` (clean), `..._1744.log` (`val`) |
| R2 | 2026-08-11 | `95a4316` | `effb4_224_480_2.ckpt` — re-evaluated on the clean splits | 2025 | 0.45 | `eval_conditions_20260811_1822.log` |
| R3b | 2026-08-11 | `95a4316` | `logs/GaussianLSS/2026_0811_192057/checkpoints/last.ckpt` | 2026 | 0.45 | `eval_conditions_20260811_1924.log` |
| R4b | 2026-08-11 | `95a4316` | `logs/GaussianLSS/2026_0811_192947/checkpoints/last.ckpt` | 2026 | 0.45 | `eval_conditions_20260811_1932.log` |
| R3c | 2026-08-11 | `95a4316` | `logs/GaussianLSS/2026_0811_193747/checkpoints/last.ckpt` | 2027 | 0.45 | `eval_conditions_20260811_1940.log` |
| R4c | 2026-08-11 | `95a4316` | `logs/GaussianLSS/2026_0811_194631/checkpoints/last.ckpt` | 2027 | 0.45 | `eval_conditions_20260811_1949.log` |
| R5 | 2026-08-14 | `bd212af` (W4 ablation wiring) | R3's checkpoint (`..._172106`), `data.radar.ablate=shuffle` | 2025 | 0.45 | `eval_conditions_20260814_1750_data_radar_ablate_shuffle.log` |
| R6 | 2026-08-14 | `bd212af` (W4 ablation wiring) | R3's checkpoint (`..._172106`), `data.radar.ablate=zero` | 2025 | 0.45 | `eval_conditions_20260814_1758_data_radar_ablate_zero.log` |
| R5b | 2026-08-14 | `bd212af` (W4 ablation wiring) | R3b's checkpoint (`..._192057`), `ablate=shuffle` | 2026 | 0.45 | `eval_conditions_20260814_1823_data_radar_ablate_shuffle.log` |
| R6b | 2026-08-14 | `bd212af` (W4 ablation wiring) | R3b's checkpoint (`..._192057`), `ablate=zero` | 2026 | 0.40 | `eval_conditions_20260814_1829_data_radar_ablate_zero.log` |
| R5c | 2026-08-14 | `bd212af` (W4 ablation wiring) | R3c's checkpoint (`..._193747`), `ablate=shuffle` | 2027 | 0.45 | `eval_conditions_20260814_1837_data_radar_ablate_shuffle.log` |
| R6c | 2026-08-14 | `bd212af` (W4 ablation wiring) | R3c's checkpoint (`..._193747`), `ablate=zero` | 2027 | 0.40 | `eval_conditions_20260814_1843_data_radar_ablate_zero.log` |
| R7 | 2026-08-15 | `d308de0` + channel-selection wiring | `logs/GaussianLSS/2026_0815_012539/checkpoints/last.ckpt` | 2025 | 0.45 | `eval_conditions_20260815_0132_data_radar_channels_0_1_4_model_radar_encoder_inC_3.log` |
| R7b | 2026-08-15 | `d308de0` + channel-selection wiring | `logs/GaussianLSS/2026_0815_013911/checkpoints/last.ckpt` | 2026 | 0.45 | `eval_conditions_20260815_0146_data_radar_channels_0_1_4_model_radar_encoder_inC_3.log` |
| R7c | 2026-08-15 | `d308de0` + channel-selection wiring | `logs/GaussianLSS/2026_0815_015248/checkpoints/last.ckpt` | 2027 | 0.45 | `eval_conditions_20260815_0159_data_radar_channels_0_1_4_model_radar_encoder_inC_3.log` |
| R8 | 2026-08-15 | `d308de0` + channel/cache wiring | `logs/GaussianLSS/2026_0815_025050/checkpoints/last.ckpt` | 2025 | 0.45 | `eval_conditions_20260815_0257_data_radar_nsweeps_1_data_radar_cache_dir_home_hamdy_Radar_Camera_GaussianLSS_GaussianLSS_data_nuscenes_labels_radar_ns1.log` |
| R8b | 2026-08-15 | `d308de0` + channel/cache wiring | `logs/GaussianLSS/2026_0815_030341/checkpoints/last.ckpt` | 2026 | 0.45 | `eval_conditions_20260815_0310_data_radar_nsweeps_1_data_radar_cache_dir_home_hamdy_Radar_Camera_GaussianLSS_GaussianLSS_data_nuscenes_labels_radar_ns1.log` |
| R8c | 2026-08-15 | `d308de0` + channel/cache wiring | **TBD** — checkpoint deleted, retrain at seed 2027 | 2027 | 0.45 | `eval_conditions_20260815_0323_data_radar_nsweeps_1_data_radar_cache_dir_home_hamdy_Radar_Camera_GaussianLSS_GaussianLSS_data_nuscenes_labels_radar_ns1.log` |
| R9 | 2026-08-15 | `d308de0` + gated-fusion wiring | `logs/GaussianLSS/2026_0815_041241/checkpoints/last.ckpt` | 2025 | 0.45 | `eval_conditions_20260815_0419_model_gated_fusion_true.log` |
| R9b | 2026-08-15 | `d308de0` + gated-fusion wiring | `logs/GaussianLSS/2026_0815_042539/checkpoints/last.ckpt` | 2026 | 0.45 | `eval_conditions_20260815_0432_model_gated_fusion_true.log` |
| R9c | 2026-08-15 | `d308de0` + gated-fusion wiring | `logs/GaussianLSS/2026_0815_043836/checkpoints/last.ckpt` | 2027 | 0.45 | `eval_conditions_20260815_0445_model_gated_fusion_true.log` |
| R10 | 2026-08-15 | `d308de0` + gated-fusion wiring | R9's checkpoint (`..._041241`), `ablate=shuffle` | 2025 | 0.40 | `eval_conditions_20260815_0453_model_gated_fusion_true_data_radar_ablate_shuffle.log` |
| R10b | 2026-08-15 | `d308de0` + gated-fusion wiring | R9b's checkpoint (`..._042539`), `ablate=shuffle` | 2026 | 0.40 | `eval_conditions_20260815_0500_model_gated_fusion_true_data_radar_ablate_shuffle.log` |
| R10c | 2026-08-15 | `d308de0` + gated-fusion wiring | R9c's checkpoint (`..._043836`), `ablate=shuffle` | 2027 | 0.40 | `eval_conditions_20260815_0506_model_gated_fusion_true_data_radar_ablate_shuffle.log` |
| R11 | 2026-08-15 | `23730bb` | `logs/GaussianLSS/2026_0815_063900/checkpoints/last.ckpt` | 2025 | 0.45 | `eval_conditions_20260815_1423.log` (`_clean` first pass: `..._0934.log`) |
| R12 | 2026-08-15 | `23730bb` | `logs/GaussianLSS/2026_0815_075800/checkpoints/last.ckpt` | 2025 | 0.45 | `eval_conditions_20260815_1431.log` (`_clean` first pass: `..._0940.log`) |
| R13 | 2026-08-15 | `23730bb` | R12's checkpoint (`..._075800`), `ablate=shuffle` | 2025 | 0.40 | `eval_conditions_20260815_1443_data_radar_ablate_shuffle.log` |
| R14 | 2026-08-15 | `e2c7eaf` | `logs/GaussianLSS/2026_0815_212843/checkpoints/final.ckpt`, continued from R11 | 2025 | 0.45 | `eval_conditions_20260815_2317.log` (`best.ckpt`: `..._2304.log`) |
| R15 | 2026-08-15 | `e2c7eaf` | `logs/GaussianLSS/2026_0815_221020/checkpoints/final.ckpt`, continued from R12 | 2025 | 0.45 | `eval_conditions_20260815_2323.log` (`best.ckpt`: `..._2311.log`) |
| R16 | 2026-08-15 | `e2c7eaf` | R15's checkpoint (`..._221020`), `ablate=shuffle` | 2025 | 0.45 | `eval_conditions_20260815_2334_data_radar_ablate_shuffle.log` |
| R18 | 2026-08-16 | `083b79b` | `logs/GaussianLSS/fs14000_2025_fusion/checkpoints/final.ckpt` | 2025 | 0.45 | `eval_conditions_20260816_0215.log` |
| R17 | 2026-08-16 | `083b79b` | `logs/GaussianLSS/fs14000_2025_control/checkpoints/final.ckpt` | 2025 | 0.45 | `eval_conditions_20260816_0255.log` |
| R18b | 2026-08-16 | `083b79b` | `logs/GaussianLSS/fs14000_2026_fusion/checkpoints/final.ckpt` | 2026 | 0.45 | `eval_conditions_20260816_0341.log` |
| R17b | 2026-08-16 | `083b79b` | `logs/GaussianLSS/fs14000_2026_control/checkpoints/final.ckpt` | 2026 | 0.45 | `eval_conditions_20260816_0421.log` |
| R18c | 2026-08-16 | `083b79b` | `logs/GaussianLSS/fs14000_2027_fusion/checkpoints/final.ckpt` | 2027 | 0.45 | `eval_conditions_20260816_0508.log` |
| R17c | 2026-08-16 | `083b79b` | `logs/GaussianLSS/fs14000_2027_control/checkpoints/final.ckpt` | 2027 | 0.45 | `eval_conditions_20260816_0547.log` |
| R19 | 2026-08-18 | `083b79b` | R18's checkpoint (`fs14000_2025_fusion`), `ablate=shuffle` | 2025 | 0.45 | `eval_conditions_20260818_2218_data_radar_ablate_shuffle.log` |

R17/R18 and their replicates were produced by `scripts/run_seeds_fullscale.sh
2025 2026 2027` in one 5-hour pass; the runner's own transcript, including the
code SHA it printed at launch, is `seeds_fullscale.log`. Each run's training log
is `train_fs14000_<seed>_<variant>.log`. Unlike every earlier row here, their
checkpoints were selected on `train_sel` rather than on the reported split — see
the section above for what that was worth (≈0.6 IoU, to the fusion arm only).
The threshold column gives each run's best of {0.40, 0.45, 0.50} on `val`;
per-split thresholds vary (the 2025 and 2027 controls select 0.40 on rain and
night) and are in the logs.

R5/R6 and their replicates train nothing: they re-evaluate R3's three existing
checkpoints with the radar input ablated, so their "checkpoint" column points at
the R3 rows above. They were produced from a working tree that was not yet
committed; that tree landed unchanged as `bd212af`, which is the SHA the table
gives — the ablation wiring (`data/data_module.py`, `data/transforms.py`, the
`radar.ablate` config key and the override pass-through in
`scripts/eval_conditions.sh`) is exactly what that commit contains. The one
difference between the tree that produced R5 and the tree that produced R6c is
`loader.val_batch_size` 2 → 4, changed midway; it moves no number, since the val
loader has `shuffle=False` and no `drop_last`, nothing at eval time is
batch-dependent, and the metric aggregates per sample.

R7/R7b/R7c are trained, not re-evaluated: the R7 row is a full retrain of the R3
recipe with `data.radar.channels=[0,1,4]` and `model.radar_encoder.inC=3`, at the
same three seeds. Their checkpoints carry a 3-channel radar encoder, so they can
only be evaluated with both overrides passed — the assertion in
`common.py::setup_experiment` turns a mismatch into a message rather than a shape
error deep in the encoder. Their SHA is `d308de0` plus the channel-selection
wiring (`data/transforms.py`, `common.py`, `radar.channels` in the data config),
which is uncommitted at the time of writing and must be pinned once it lands.

R8/R8b/R8c are the same recipe again with `data.radar.nsweeps=1` and
`data.radar.cache_dir=<labels_radar_ns1>`; the 1-sweep cache manifest records
`git_sha` for the code that built it. Evaluating these checkpoints needs both
overrides, or a 1-sweep model is scored on 5-sweep input — which runs without
complaint and means nothing. The `nsweeps` guard in `LoadDataTransform._init_radar`
catches the reverse mistake (pointing at the 1-sweep cache while asking for 5).

R3b/R3c and R4b/R4c are the seed replicates of R3 and R4, produced by
`scripts/run_seeds.sh 2026 2027`. The threshold column gives each run's best of
{0.40, 0.45, 0.50} on `val_clean`; per-split thresholds vary and are in the logs.

The per-scene night breakdown and the threshold grid below were measured on the
seed-2025 pair (R3/R4) only. The seed table above is the check that their
conclusions are not seed-specific.

R3 and R4 were run from a working tree that was not yet committed; the wiring it
contained landed as `91b138d` and `210f64c`. The SHA in the table is `95a4316`,
two commits later, because that is the first commit whose tree contains the whole
W3 toolchain — and it reproduces both runs exactly, since nothing between
`210f64c` and `95a4316` touches training:

```
$ git diff --stat 210f64c 95a4316
 GaussianLSS/scripts/eval_conditions.sh |  14 +-      # summary printer only
 scripts/test_fusion_wiring.py          | 285 +++     # new test file
```

Stated rather than asserted so it stays checkable: the claim is not "these runs
came from `95a4316`" but "`95a4316` produces them", which is the property the
rule at the bottom of this file actually needs.

The two rows select IoU at different thresholds (0.45 for R3, 0.40 for R4). Both
are the best of {0.40, 0.45, 0.50} as D3 specifies and as every other row here
does; the thresholds are reported rather than fixed so that neither model is
handicapped by the other's operating point. Since that selection happens on the
reported split, the full per-threshold grid is published above — the result holds
at all three, so nothing rests on the convention.

Both R3 and R4 were trained from `effb4_224_480_2.ckpt` via `init_from`, on
nuScenes-mini, 2000 steps, `freeze: [backbone, neck, decoder]`, seed 2025,
`optimizer.lr` 3e-4. Their checkpoints are the best epoch by `val/metrics/mIoU`
on mini val — `ModelCheckpoint` writes that best epoch under the filename
`last.ckpt`, which is why the paths above say `last` and this text says best.
They are the same file.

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

**Checkpoint names changed in W7.** R1–R13 were produced by a single callback
writing `last.ckpt` while monitoring `val/metrics/mIoU` — so every historical
file named `last.ckpt` is the *best-on-`val`* checkpoint, not the final one, and
the final weights of those runs were never written to disk. Those files keep
their name and their meaning; the commands below are unchanged. Runs from
2026-08-15 (W7) onward write two files instead: `best.ckpt` under the same
selection rule, and `final.ckpt`, the end-of-training state selected by no
metric. Rows reported from `final.ckpt` say so.

```bash
conda activate vision
cd GaussianLSS
scripts/eval_conditions.sh                       # baseline, all four splits
scripts/eval_conditions.sh <ckpt> <experiment>   # any other model, same protocol

# any model trained on nuScenes-mini must use the clean splits:
SPLITS="val_rain_clean val_night_clean val_day_clear_clean val_clean" \
  scripts/eval_conditions.sh <ckpt> <experiment>

# R3/R5/R6 predate the W4 config freeze and carry a 5-channel radar encoder,
# so they need the pre-freeze input restored explicitly:
SPLITS="val_rain_clean val_night_clean val_day_clear_clean val_clean" \
  scripts/eval_conditions.sh <ckpt> GaussianLSSFusion \
    data.radar.channels='[0,1,2,3,4]' model.radar_encoder.inC=5 \
    model.gated_fusion=false

# R7/R8 are 3-channel but ungated, so they need only:
#   model.gated_fusion=false          (plus the nsweeps/cache_dir pair for R8)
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
