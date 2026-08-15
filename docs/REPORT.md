# Radar–Camera BEV Fusion on GaussianLSS

**Status: drafting.** Section 1 is written and is the framing the whole report
leads with; the rest is an outline with its sources named, so nothing has to be
reconstructed later. Every number here comes from `results/baseline.md`, where it
carries a code SHA and a committed raw log.

---

## 1. Summary

Camera-only bird's-eye-view perception degrades exactly where autonomous driving
can least afford it — at night and in rain. Radar does not: it is unaffected by
illumination, and nuScenes ships it with every keyframe. This project adds radar
to GaussianLSS, a camera-only BEV segmentation model chosen for its accuracy /
efficiency position, and measures what radar buys — overall, and specifically
under the conditions that motivate it.

**The method, in one paragraph.** Five nuScenes radar sweeps are accumulated with
ego-motion compensation into the keyframe — including rotation of the
`vx_comp`/`vy_comp` velocity vectors, which the devkit does not transform and
which point the wrong way for corner radars if you forget. The accumulated
returns are rasterized onto the model's own BEV grid (200×200 over 100×100 m), so
fusion needs no resampling, with channels for occupancy count, RCS and sweep
time-lag. A three-block CNN encoder (113K parameters) brings the grid to the
camera BEV feature width, and a gated residual merges the two downstream of the
Gaussian renderer and upstream of the decoder:

```
x = x + sigmoid(gate(cat(x, radar))) * fusion(cat(x, radar))
```

`fusion` is zero-initialised, so at step 0 the model *is* the camera-only model
exactly — which makes "the only difference is radar" a checkable property rather
than a claim. Concatenation was chosen over cross-attention deliberately: it is a
single-variable change, it leaves the pretrained camera path untouched, and it
keeps the ablation interpretable on a budget that could not have tuned attention.

**The result.** Against a matched camera-only control — same schedule, same
initialisation, same steps, radar branch absent — on the full 150-scene nuScenes
val split:

| | camera-only | + radar | Δ |
|---|---|---|---|
| overall | 40.74 | **45.95** | **+5.21** |
| rain | 40.09 | **45.66** | +5.57 |
| night | 39.08 | **46.72** | **+7.64** |
| day-clear | 41.01 | **46.00** | +4.99 |

The fusion model also beats the authors' released camera checkpoint by +4.58, so
the result does not rest on a weak control. It costs **+1.8% parameters, ~+8%
latency and +0.3% memory** — measured, not estimated from a parameter count.

**Radar helps most where cameras degrade**, which is the effect the project set
out to test. The camera-only model loses 1.8 IoU at night relative to day-clear;
with radar that gap closes and reverses. The ordering survives three seeds, all
three IoU thresholds, 14 of 15 individual night scenes, and both training stages.

**The gain is radar information, not the extra capacity.** Giving each scene
another scene's radar — identical statistics, broken correspondence — erases the
entire gain and puts the model *below* camera-only (−6.60 overall, −9.80 at
night), with all 146K radar parameters present and trained. A model that had
merely grown larger would be indifferent to which scene's radar it received.

**In one sentence:** radar accumulated and ego-motion-compensated into the BEV
grid, encoded with a small CNN and gated-residual fused before the decoder, is
worth +5.2 IoU overall and +7.6 at night over a matched control, for +1.8%
parameters and ~8% latency — with a shuffled-radar control proving the gain is
the sensor rather than the capacity.

---

## Outline of the remaining sections

**2. Related work and positioning.** Radar–camera fusion for BEV segmentation
versus detection; why rasterize-and-conv rather than attention or a learned point
encoder. ⚠️ Protocol comparability is the trap: nuScenes BEV segmentation numbers
are reported under incompatible grid extents, visibility filters and threshold
conventions, so no published absolute number is quoted without its setting, and
this project's Δ is never added to another paper's absolute.

**3. Method.** Expand §1. Sources: `DECISIONS.md` D1/D2 and the W2 entries — the
reference-frame fixes, the alignment check, the normalization, and the BEV
augmentation of the radar branch.

**4. Experimental protocol.** D3, fixed before any result and never changed:
vehicle IoU at GaussianLSS's published setting, condition splits from scene
descriptions, matched-control baseline, best of three thresholds reported per
split. Includes the `val_clean` contamination correction and why it changed no
conclusion.

**5. Results and ablations.** Full-scale table (§1), the capacity discriminator,
and the three ablations that decided the frozen config: multi-sweep accumulation
(+0.67, load-bearing), gating (+0.61 over plain concat), velocity channels (no
measurable effect — predicted in advance from radar's radial-only velocity, then
confirmed). Stage 2a reported as its own row, not folded into the headline.

**6. Efficiency.** W7: measured latency delta with a per-stage breakdown, P50/P99,
radar preprocessing on the clock. The three deployment regimes (+8% GPU-only,
+10% with a rolling sweep buffer, +17% fully serial) and which one leads.

**7. What was tested and did not hold.** Unfreezing the decoder bought +0.49, so
capacity was not the binding constraint. The gate learned a static spatial prior,
not per-sample sensor arbitration — tested twice, frozen and unfrozen. 448×800
was priced at 56 days locally and abandoned. Negative results are reported, per
cut-line C2.

**8. Limitations.** One class, one dataset, single seed at full scale,
radar-as-occupancy (the task cannot reward velocity — that is the next
experiment), and the night bucket being 15 scenes with consecutive IDs, i.e.
few distinct drives rather than 15 independent samples of "night".

**9. Reproducibility.** The whole study — mini development, four ablations, both
full-scale runs — ran on one consumer GPU for €0 against a €150 budget. Every row
carries its code SHA and raw log.
