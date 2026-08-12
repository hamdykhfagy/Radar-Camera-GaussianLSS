# Project A — Radar–Camera BEV Fusion on GaussianLSS
## Week-by-week execution plan · Aug 4 – Sep 28, 2026 · ~10 h/week

**Goal:** turn "reproduced GaussianLSS" into "designed, trained, and ablated a multi-modal BEV model" — with one clean ablation table, a public repo, and a short technical report.

**The one-sentence design:** accumulate nuScenes radar sweeps with ego-motion compensation, rasterize them into the same BEV grid GaussianLSS uses, encode with a small CNN, concatenate with the camera-lifted BEV features before the segmentation head, and measure whether radar helps — overall and specifically on rain/night scenes.

---

## Decisions — made now so you never stall mid-sprint

**D1. Radar encoding → BEV rasterization (chosen), not learned point encoder, not attention.**
Accumulate 5–7 radar sweeps per sample, ego-motion-compensate them into the keyframe (this is literally your MicroVision skill — say so in the report), then rasterize onto the model's BEV grid with ~5 channels: occupancy, RCS, compensated radial velocity (vx, vy), and sweep-age. Encoder: 2–3 conv blocks (Conv-BN-ReLU), output channels matched to the camera BEV feature width.
*Why not PointPillars-style or deformable attention:* they add capacity you can't afford to tune on this compute budget, and they make the ablation multi-variable. Rasterize-and-conv is what CRN-family papers show already captures most of the radar signal. Attention goes in the report's "future work" — and in your interview answers.

**D2. Fusion point → concat at the BEV feature level (chosen), before the BEV decoder/segmentation head.**
Concatenate radar BEV features with camera BEV features channel-wise, then a 1×1 conv back to the original width so the pretrained decoder sees the expected shape. *Why:* single-variable change; the entire pretrained camera path survives untouched, which keeps training cheap (see D4) and makes "the only difference is radar" a defensible claim.

**D3. Eval protocol → fixed now, never changed after W1.**
- Task/metric: nuScenes **vehicle BEV segmentation IoU**, exactly GaussianLSS's published setting (same grid extent/resolution, same val split). Do not invent a custom metric.
- Condition splits: build scene lists from nuScenes scene descriptions containing "rain" and "night"; the remainder is "day-clear". Report four numbers per model: overall / rain / night / day-clear.
- Range stratification: additionally report IoU in ego-distance bands 0–20 / 20–35 / 35–50 m (static BEV cell masks). Motivated by TruckDrive's long-range degradation findings — the hypothesis is radar helps most at range.
- Baseline: **retrain the camera-only model yourself under the identical schedule** and compare against *that*, not only the paper number. Apples to apples, or a reviewer-brained interviewer will dismantle it.
- Secondary numbers: parameter count and per-frame latency delta of the radar branch (you own latency tooling — use it, it's a differentiator).
- Seeds: 1 during development; 3 for the final table if budget allows, otherwise 1 with an honest note.

**D4. Training strategy → staged.**
Stage 1: freeze the camera path (backbone + lifting), train only radar encoder + fusion conv + head — converges fast, cheap. Stage 2 (optional, if budget allows): unfreeze and jointly fine-tune at low LR for a few epochs. Report both if you do both.

**D5. Compute → local mini, rented full.**
All development on **nuScenes-mini** (10 scenes) on your own GPU. Exactly two full-scale trainings on a rented A100 (RunPod/Lambda, ~€1.50–2/h): the camera-only baseline and the fusion model. Budget cap: **€150**. If your reproduction checkpoint used the same schedule you'll use for fusion, you may reuse it as the baseline and cut to one rented run.

---

## The weeks

### Week 1 · Aug 4–10 — Baseline re-verification + eval harness
- Create the repo (public from day 1 — the commit history *is* evidence). README stub with the one-sentence design.
- Re-run your camera-only GaussianLSS eval on nuScenes-mini and confirm you can still reproduce your own numbers.
- Write the condition-split script (rain/night scene lists) and wire it into eval so every future run reports all four numbers automatically.
- Add range-stratified IoU (0–20 / 20–35 / 35–50 m distance bands, computed as static BEV cell masks) — the TruckDrive-motivated "radar helps most where cameras degrade" angle.
- Explore the radar data: points per sweep, field meanings, how sparse it really is. Plot raw radar over camera BEV GT for 5 samples.
- **Done when:** baseline eval reruns cleanly AND `eval.py` prints overall/rain/night/day-clear plus per-range-band IoU in one shot.

### Week 2 · Aug 11–17 — Radar preprocessing pipeline
- Multi-sweep accumulation with ego-motion compensation into the keyframe.
- **Rotate the velocity channels too:** the devkit transforms positions only — vx_comp/vy_comp stay in each radar's sensor frame. Apply the rotation part (no translation) of the same sensor→ego→keyframe chain to the velocity vectors, or corner-radar velocities point the wrong way (silent failure). Verify with velocity arrows overlaid on the multi-sweep trails: arrows must align with smear direction on moving vehicles.
- BEV rasterization to the model's grid with the D1 channel set.
- **Sanity check, non-negotiable:** overlay the radar BEV occupancy channel on GT vehicle masks for ~20 samples. Radar returns must sit on/near vehicles. If they don't, it's a coordinate-frame bug — fix before writing any model code.
- **Done when:** the dataloader yields aligned (camera, radar-BEV, GT) tensors and the overlays look right.

### Week 3 · Aug 18–24 — Model wiring + first training
- Implement radar encoder + concat fusion + 1×1 conv (D1/D2).
- **Overfit test:** train on 10 samples until near-zero loss. If it can't overfit, the wiring is broken — this test finds it in minutes, not days.
- First real mini-split training (Stage 1, frozen camera path).
- **Done when:** the fusion model trains stably on mini and produces a full eval row.

### Week 4 · Aug 25–31 — Mini-split ablation + config freeze
*Already banked in W3 (ahead of schedule): 3-seed replication, threshold-sensitivity grid, per-scene night breakdown, `val_clean` contamination fix. Any model trained on mini is evaluated on the clean splits — permanently.*
- **Capacity discriminator** (highest value, no retraining): evaluate R3's weights with radar input shuffled across samples *and* zeroed. Shuffled is the sharper test — zeros are in-distribution for a 98.8%-empty grid, so shuffling preserves input statistics and breaks only correspondence. The zeroed run doubles as a sensor-failure robustness number ("dead radar degrades to ≈control, not below").
- Small ablations on mini: sweeps 1 vs 5–7; velocity channels on/off. Two ablations max.
- Optional third row *only if everything above is green*: gated fusion (3×3 conv + softmax → per-location weights) vs. plain concat, per the SDEF-BEV comparison. Not a license to import experts, deformable attention, or a second path.
- Pick the final config. Keep logging to `DECISIONS.md` — it becomes report Section 3 and interview ammunition.
- **Done when:** config frozen; fusion ≥ camera-only on mini overall, or clearly ahead on mini rain/night. If neither: see cut-line C2 before proceeding.
- **Then stop.** Marginal scientific return on mini is now low; remaining project risk is entirely in W5–6.

### Week 5 · Sep 1–7 — Full-scale prep + baseline run
- **Start the trainval download/transfer NOW, not in September** — it is the hidden time sink of the whole project and the only remaining thing that can break the calendar. Use the week you are ahead for this.
- Set up the rented-GPU environment; get nuScenes trainval onto a persistent cloud volume.
- Launch the full camera-only baseline retrain (or validate the checkpoint-reuse decision in D5).
- Full-scale models train on the real `train` split and use the **original** splits — the `val_clean` correction applies only to mini-trained models.
- **Done when:** full-scale baseline number is logged with the four-way split.

### Week 6 · Sep 8–14 — The fusion run
- Launch full Stage-1 fusion training; monitor, don't babysit.
- Eval with the four-way split; optional Stage-2 fine-tune if the budget clock allows.
- **Done when:** the main table exists: baseline vs. fusion × four conditions.

### Week 7 · Sep 15–21 — Buffer week (something *will* have broken)
- Repair whatever W5–6 surfaced; rerun if needed.
- **Efficiency measurement — promoted to a first-class deliverable, not a footnote.** The whole reason this project sits on GaussianLSS is its accuracy/efficiency position; the claim "radar for ~2% overhead" needs a measurement, not arithmetic. Protocol: baseline vs. fusion on the same GPU, batch 1, per-stage breakdown isolating the radar branch, P50/P99 (not a mean), and **radar preprocessing measured online rather than from the W2 cache** — accumulation + rasterization has never been on the clock. Report deltas and ratios, never absolute FPS against the paper's table (different hardware). Params are already known: +146K on 8.32M = +1.8%.
- Run the 3-seed finals at full scale; start drafting the report.
- **Done when:** final numbers are frozen, including the latency delta.

### Week 8 · Sep 22–28 — Report + ship
- Technical report, 6–10 pages: motivation → method (with your ego-motion-compensation angle) → experiments → ablation table → limitations & future work. PDF in the repo.
- **The conclusion's central claim, if W7 supports it:** accuracy gain at ~constant compute *moves* the accuracy/efficiency frontier rather than sliding along it — contrast with the paper's own alternatives (resolution 224×480→448×800 costs ~3.3× the backbone pixels; projection-based methods cost ~2× FPS and ~3.5× memory). Conditional on the numbers; state the Δ within your own eval protocol and never add it to the paper's headline IoU.
- Limitations to state plainly: mini-scale development, one class, one dataset, radar-as-occupancy (the task cannot reward radar's velocity signal — that is the next experiment), night bucket = 15 scenes with consecutive IDs.
- README with the headline table and one architecture figure.
- Update the CV per the v3 edit pack `[ADD WHEN DONE]` blocks; refresh the applications sent in August with a short "since applying" note where a portal allows it.
- **Done when:** a stranger can read the README in 3 minutes and believe you.

---

## Cut-lines — decided now, so a bad week doesn't kill the project

- **C1 — schedule slip:** if W5 hasn't started by Sep 14, skip full-scale entirely and ship the mini-split result labeled honestly ("small-scale study; full-scale training in progress"). A small verified number beats a large promised one.
- **C2 — radar doesn't help overall:** entirely possible; radar is sparse. The rain/night improvement alone is a publishable-shaped story ("radar contributes exactly where cameras degrade"). And if it doesn't help *anywhere*: a clean negative result with failure analysis (sparsity maps, per-range breakdown) is still a legitimate report — it demonstrates exactly the experimental judgment hiring managers screen for. Do not quietly abandon; write it up either way.
- **C3 — budget:** hard stop at €150 rented compute. One baseline + one fusion run fit comfortably; seeds are the first thing sacrificed.

## Collision warning
Project B (Jetson deployment) was calendared for August. B is hardware-bound and A's weeks 1–4 are light-compute, so they can interleave — but 10 h/week means 10 h *total*, not per project. If both can't fit alongside the FSD obligations, B slips to September and A keeps priority: the model-development gap costs you more screens than the edge-deployment gap.

## What this buys you in interviews
- "Have you designed and trained models yourself?" → yes, with an ablation table.
- "Experience with radar?" → yes, including why sparse radar needs multi-sweep accumulation and where it helps.
- "Why concat instead of cross-attention?" → a reasoned compute/ablation-hygiene answer — which is a *better* answer than "I used attention because it's newer."
- The NXP cover letter writes itself; sensmore's "BEV + multimodal fusion" preferred-skills line becomes a checked box; CARIAD's world-models team gets a candidate who has actually touched BEV representations at training time.
