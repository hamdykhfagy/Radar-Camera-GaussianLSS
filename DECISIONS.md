# Decisions

Choices made while building, with the alternative that was rejected. Pre-registered
design decisions (radar encoding, fusion point, eval protocol, compute) are in the
project plan.

---

## 2026-08-06 — Condition splits

Rain / night / day-clear scene lists come from `scripts/make_condition_splits.py`,
which substring-matches nuScenes' free-text scene `description` field. Eval picks a
list via `data.val_split`.

| Decision | Why | Rejected |
|---|---|---|
| Committed `.txt` lists, not a runtime filter | Protocol is frozen after W1 — a definition change must show up as a diff | Filtering by keyword inside the dataloader |
| "After rain" counts as rain | Wet-road glare degrades cameras the same way; splitting thins a small bucket | Requiring active rain |
| Day-clear = not rain and not night | No reliable "clear" keyword; descriptions mention weather only sometimes | Positive keyword match |
| Rain and night overlap | Single assignment would drop rainy nights from the night bucket — the scenes radar should help most | One bucket per scene |
| Night from description text | Timestamps need timezone assumptions across Boston and Singapore | `log.json` `date_captured` hour threshold |

Consequence to state in the report: bucket counts don't sum to the split size,
and "day-clear" means *not described as* rain or night.

**Verified on `val` (150 scenes), 2026-08-06:** rain 27, night 15, day-clear 111,
with 3 scenes in both rain and night. Audited for the failure modes of substring
matching — no false positives (no "train"/"drain" caught by `rain`), no scenes
described as wet/puddle/storm without `rain`, none as dark/dusk/evening without
`night`. There are no "after rain" scenes in `val`, so that decision does not
affect any reported number.

**Limitation:** night is 15 scenes (10% of val). Per-condition IoU on that bucket
will be noisy; treat a small night delta as suggestive, not conclusive.

---

## 2026-08-09 — Radar exploration and BEV rasterization (W1/W2)

Measured with `scripts/inspect_radar.py` and `scripts/radar_accumulate.py` on
`v1.0-mini`; visual check in `scripts/plot_radar_bev.py`.

### How sparse radar actually is

| Quantity | Value |
|---|---|
| Raw points per radar per sweep | ~120 |
| After the devkit's default filters | ~50 (42% kept; side radars only 18-29%) |
| Per keyframe, all 5 radars, 1 sweep | ~250 |
| Per keyframe, all 5 radars, 5 sweeps | ~1250 |
| Occupied cells, 200x200 grid, 1 sweep | ~0.37% |
| Occupied cells, 200x200 grid, 5 sweeps | ~1.25% |
| Returns beyond the 50 m grid | ~40% |
| Returns with abs(v_comp) < 0.5 m/s | 91% |
| LIDAR_TOP, for scale | ~34000 points per sweep |

Multi-sweep accumulation is therefore not a refinement; at one sweep the grid is
99.6% empty. Even at five sweeps it is 98.8% empty — the radar branch must be
designed for a nearly-empty input, and this is the number to quote when the
fusion gain turns out small.

### Decisions

| Decision | Why | Rejected |
|---|---|---|
| `nsweeps` as an explicit count (default 5) | It is the sparsity/staleness dial and a W4 ablation axis | Accumulating until the previous keyframe — ties history length to the 2 Hz annotation rate, which is unrelated |
| Own accumulation, not `from_file_multisweep` | The devkit returns points in `ref_chan`'s *sensor* frame and never rotates the velocity channels; both are silent errors | Calling the devkit and correcting afterwards |
| Use `vx_comp`/`vy_comp` | Ego motion already removed; the raw `vx`/`vy` are heavily quantised (54 and 9 unique values per keyframe vs. 241) | `vx`/`vy` plus manual compensation — would double-compensate |
| Ego frame as the accumulation target | The GaussianLSS BEV grid is ego-centred | Lidar frame (the devkit default) — offset ~1.8 m in z and shifted in x |
| Empty cells hold 0 in every channel | Channel 0 (count) disambiguates "empty" from "present with value 0", so no sentinel is needed | -1 fill — an out-of-distribution value the network must learn to ignore |
| Count, not binary, for occupancy | A cell hit by 5 sweeps is more trustworthy than one hit once | Binary hit — discards that evidence |
| `row = (x_max - x)/res`, `col = (y_max - y)/res` | Matches `GaussianLSS/data/common.py::get_view_matrix` and the `draw_polygon(pts[1], pts[0])` call in `transforms.py`, so the radar grid and the GT labels share a layout | Any other convention — would silently transpose the radar map relative to the GT |

### Known limitations, for the report

- **`z` is identically 0.** Radar gives no elevation, so the BEV rasterization is
  genuinely 2D and all height reasoning comes from the camera branch.
- **Velocity is radial only.** A single return measures the component along the
  sensor's line of sight; cross-traffic reads as near-stationary. Occupancy and
  RCS carry the signal there, not velocity.
- **Position accuracy is metres.** `x_rms`/`y_rms` are uncertainty *class
  indices* (19-24 observed), not metres, and must not be fed as continuous
  values. Radar returns landing inside a GT box are expected, not a bug.
- **`time_lag` can be slightly negative** (about -0.03 s) because the radar
  keyframe fires just after the LIDAR_TOP timestamp it is measured against.

### Sanity check

`scripts/plot_radar_bev.py --nsweeps 5 --cameras` overlays returns and velocity
arrows on GT vehicle footprints in BEV, beside the rasterized occupancy grid and
the six surround cameras. On a night scene the arrows separate the oncoming lane
from same-direction traffic and agree with what `CAM_FRONT`/`CAM_FRONT_RIGHT`
show — which is the evidence the transform chain is right. Re-run this before
trusting any change to the accumulation code.

---

## 2026-08-10 — Reference frame fixes and quantitative alignment (W2)

Two frame bugs found by reading the accumulation code against
`GaussianLSS/data/nuscenes_dataset.py`, plus the numeric check that the visual
overlay above could not provide.

### The two bugs

| Bug | Fix | Measured impact |
|---|---|---|
| Reference pose taken per radar channel, so the five radars accumulated into five *different* ego poses | Take it once from `LIDAR_TOP` | The five radar keyframes span **48.7 ms** on average (max 73.3), over which the ego moves a mean of **0.165 m** and up to **0.698 m** — more than one 0.5 m cell, and a systematic per-channel offset rather than noise. This one mattered. |
| Reference rotation used the full quaternion; GT is built in the yaw-only *flat* frame by `get_pose(egolidar, flat=True)` | Drop pitch/roll, matching `common.py::get_pose` | **None measurable.** See below. |

The flat fix changes no number on mini (15.3% vs 15.4% inside GT). The reason is
geometric: radar `z` is identically 0, so a pitch θ changes in-plane range only
by `x(1 − cos θ)`. Mini's worst-case ego pitch is 4.59° (mean 1.15°), giving
**0.16 m at 50 m** — under a third of a cell, so it cannot move a point between
cells at any realistic range.

Kept anyway: matching the GT's frame by construction costs nothing and removes a
standing "why do these disagree?" question. But the honest claim is *"the frames
now agree by construction"*, *not* "the fix improved alignment". On terrain with
real grade the term would grow; flat urban nuScenes is the easy case.

### Alignment check

`scripts/check_radar_alignment.py` measures, for every radar return, the distance
to the nearest GT vehicle cell on the model's own BEV grid — GT built by calling
the repo's `get_bev_from_gtbbox`, not a reimplementation, so this tests the radar
against the exact tensor the loss sees.

A raw hit rate would prove nothing, since vehicles cover only ~2% of the grid.
Every number is therefore reported against two nulls with the radar's own range
distribution: `rot180` (points rotated 180° about the ego origin) and `shuffle`
(uniform random cells, matched count).

**20 keyframes spread across trainval, 5 sweeps, 2 m tolerance:**

| | points | inside GT | within 2 m | median dist |
|---|---|---|---|---|
| radar | 12370 | **14.5%** | **22.2%** | 12.2 m |
| rot180 | 12370 | 2.6% | 11.6% | 11.3 m |
| shuffle | 12370 | 1.8% | 6.8% | 18.7 m |

Mini gives 15.3% / 3.6% / 2.2% — same margins, so the result is not a
split artifact. Radar beats chance ~8× and holds in every scene individually.
**The transform chain is correct.**

**Do not read 14.5% as an error rate.** Most radar returns come from barriers,
walls, poles and parked infrastructure, not annotated vehicles — which is why the
median distance to a *vehicle* is 12.2 m. This is the clutter-and-sparsity fact
about radar, and it is the number to quote when the fusion gain turns out small:
the branch is being asked to find vehicles in a signal that is mostly not
vehicles.

### Decisions

| Decision | Why | Rejected |
|---|---|---|
| Accumulate into ego-lidar-**flat**, not the radar's own ego pose | It is the frame `nuscenes_dataset.py` builds GT boxes in; anything else is a standing discrepancy | Radar ego pose (per-channel, full rotation) — five frames and a pitch mismatch |
| Report against `rot180` and `shuffle` nulls, never a bare hit rate | Vehicles are ~2% of the grid, so any number above zero looks like success without a baseline | Absolute hit-rate threshold — unanchored |
| GT via the repo's `get_bev_from_gtbbox` | A reimplementation could agree with the radar and both be wrong together | Rebuilding footprints in the check script |
| `flat=` kwarg kept on the accumulate functions | Makes the pre/post-fix comparison reproducible rather than a claim | Deleting the old path once fixed |
| Masks built lazily for chosen tokens only | Eagerly rasterizing all of trainval is ~34k masks to score 20 keyframes | Precomputing every scene up front |

### Operational note

Non-keyframe radar sweeps live in a loop-mounted image on an external drive, so
`nsweeps > 1` fails with `FileNotFoundError` after a reboot until:

```bash
udisksctl mount -b /dev/sdb1              # HddStorage, if not already mounted
bash /home/hamdy/nuscenes_setup/mount_sweeps.sh
```

`samples/RADAR_*` (keyframes) are local, so `nsweeps=1` always works — which
makes this failure mode look like a sweeps bug rather than a mount problem.

---

## 2026-08-10 — Radar precompute cache (W2)

`scripts/precompute_radar.py` writes one file per keyframe beside the existing
labels:

```
<labels_dir>/<scene>/radar_<token>.npz   points (5, N) float32, times (N,)
<labels_dir>/radar_manifest.json         params every file was built with
```

Accumulation is ~25 `.pcd` reads plus as many devkit lookups per keyframe, which
is far too slow to repeat in a dataloader worker every epoch.

### Decisions

| Decision | Why | Rejected |
|---|---|---|
| **Cache points, not the rasterized grid** | The grid is a lossy projection. Caching it would force a full re-dump per W4 ablation (1 vs 5–7 sweeps, velocity on/off) and would make BEV augmentation impossible, since augmentation must move points *before* they are binned | Caching `(5, 200, 200)` grids — smaller and simpler, but closes both doors |
| 5-row `CACHE` layout, not the devkit's 18 | 13 rows are unused, and `z` is identically 0 | Storing all 18 — ~3× the disk for nothing |
| `rasterize(..., layout=)` instead of a second rasterizer | Two implementations would drift, and the grid convention is exactly where a silent transpose hides | A separate `rasterize_cached()` |
| float32 | Radar position accuracy is metre-scale; float32 is orders past it. Round-trip verified: occupancy bit-identical, averaged channels differ by 2.4e-7 | float64 — double the disk for noise |
| Keep points outside the 50 m grid | ~40% of returns fall outside, but extent is a config choice and W4 may widen it | Clipping at dump time |
| Manifest with `nsweeps` + git SHA; refuse to mix | A cache built at a different `nsweeps` is *silently wrong*, not broken — it would just quietly train on stale history | Trusting the filename, or a bare timestamp |
| Skip existing files unless `--overwrite` | Makes an interrupted trainval dump resumable | Always rebuilding |

### Cost

mini: 404 keyframes in 97 s at 4 workers, 965 points/keyframe, 7 MB. CPU time
was only 10 s of that 97 — the job is **I/O bound on the external sweeps drive**,
so worker count helps more than core count suggests. Extrapolating to trainval's
~34k keyframes: roughly 2.3 h at 4 workers, ~1 h at 8, and ~600 MB. Worth
starting before it is needed in W5.

### Verification

Cached points rasterize identically to the live devkit path over 25 keyframes —
occupancy channel bit-identical, all channels within 2.4e-7. Re-run that check
after any change to `accumulate_sample` or `rasterize`.

---

## 2026-08-10 — Upstream dataloader bugs found while wiring radar (W2)

Four defects in the inherited GaussianLSS dataloader, all pre-existing and none
radar-related. They surfaced because the radar work needed loader configurations
the original author never used. Recorded because they are upstream behaviour we
have now deliberately changed, and a reviewer comparing against the original repo
should know why.

| Where | Bug | Fix |
|---|---|---|
| `data_module.py` | `num_workers=0` *set* `prefetch_factor=2`; torch rejects that combination outright, so single-process loading could not run at all | Set `None` |
| `transforms.py::get_cameras` | Read `sample.cam_ids`, which the generated label JSONs never contained → `KeyError` | Fall back to positional indices; also record `cam_ids` in `nuscenes_dataset.py` so regenerated labels carry the true rig |
| `transforms.py::get_cameras` | Returned no `extrinsics` when `split_intrin_extrin=False`, but `__call__` immediately does `result['extrinsics'] @ bev_augm` → `KeyError`. `get_cameras_augm` returns them | Return `extrinsics` in that branch too |
| `transforms.py::__call__` | `bev_augm` fallback was `np.eye(4)` (float64) while `RandomTransformationBev` returns float32 in both branches → dtype error in the matmul | `np.eye(4, dtype=np.float32)` |

The last three are one path: `augment_img=False` was entirely broken, failing at
three successive points. Only the augmented path was ever exercised, which is why
this survived — the defaults in `GaussianLSS.yaml` are `augment_img: True`,
`augment_bev: True`.

**Why this matters beyond tidiness:** W5–W7 want deterministic loading for
reproducible eval and for the 3-seed finals, and `num_workers=0` plus
augmentation off is exactly that configuration. Verified all four combinations of
`num_workers` ∈ {0, 2} × `augment` ∈ {True, False} now yield a batch.

None of these change the augmented training path, so the W1 baseline numbers
stand.

---

## 2026-08-10 — Radar in the dataloader, and BEV augmentation (W2)

`data.radar.enabled` (default `False`) makes `LoadDataTransform` load the cached
points and rasterize them onto the grid described by the config's own `bev`
block. Camera-only tensors are bit-identical with radar on, so "the only
difference is radar" is literally true and the W1 baseline still applies.

### Decisions

| Decision | Why | Rejected |
|---|---|---|
| Grid convention moved to `GaussianLSS/data/radar.py` | The dataloader reads it at training time, so the package must not import from the repo's `scripts/`; that breaks on an installed package, which is what W5's rented box will have | Importing `scripts.radar_accumulate` from `transforms.py` — does not even resolve, since training runs with `GaussianLSS/` as cwd and there is a *different* `scripts/` there |
| `radar` block under `data:`, not top level | `common.py` forwards only `cfg.data` into the transform. A top-level block silently never arrives, and radar stays off no matter what the config says | Top-level `radar:` in `config.yaml` |
| Validate in `_init_radar`, at construction | A cache built at a different `nsweeps` is silently wrong, not broken: it would train a whole run on the wrong sweep history | Checking lazily on first batch, or not at all |
| Bounds from the `bev` config via `bounds_from_bev_config` | Same numbers `get_view_matrix` uses, so radar and GT cannot disagree about extent or resolution | Hardcoding ±50 m / 0.5 m, as the exploration scripts did |
| Refuse non-zero `bev.offset` and non-square cells | `rasterize` assumes a centred grid; an offset grid would shift GT but not radar | Silently rasterizing anyway |
| Radar augmented via `_prepare_augmented_boxes` | The GT boxes go through that exact helper, including its `[-1, -1, 1]` translation flip and translate-then-rotate order. Re-deriving it is a coin flip | Hand-written inverse transform |
| Velocities rotated by the `bev_augm` 3×3 block | `vx_comp`/`vy_comp` are ego-frame *vectors*; a yaw rotates them. A box corner has no direction, so the GT path needs no equivalent and offers no template | Transforming positions only — leaves the velocity channels pointing in a stale direction on every training sample |

### Why BEV augmentation was the real risk

`bev_aug_conf: [30., 20., 0., 20., 0., 0.]` draws a **±30 m / ±20 m translation
and ±20° yaw per training sample**, applied to the GT boxes (inverse) and the
camera extrinsics (forward). It is train-only; val always draws identity.

Radar is cached in the ego frame, so it must move too. Unaugmented radar against
augmented GT is not a subtle error — 30 m is nearly a third of the 100 m grid,
and the offset is *different every sample*, so there is no consistent mapping to
learn. The network's optimal response is to ignore the radar channels entirely,
and the symptom would be "radar didn't help" after a full rented-GPU run.

**Measured on mini train, occupied radar cells vs GT vehicle cells:**

| Condition | inside GT | within 2 m | shuffle null |
|---|---|---|---|
| `augment_bev=False` | 12.2% | 21.9% | 1.8% / 6.8% |
| `augment_bev=True`, radar augmented | 10.2% | 18.9% | 1.5% / 5.9% |
| `augment_bev=True`, **radar not augmented** | **2.1%** | 7.5% | 1.8% / 6.6% |

The third row is the bug, reproduced deliberately: alignment collapses to the
null. That the control collapses is what makes the second row evidence rather
than a hopeful number.

Velocity rotation checked separately with a pure 30° yaw over 958 moving returns:
mean velocity direction rotates by **exactly 30.00°** relative to the
positions-only control (−27.27° vs +2.73°; the shared +2.73° is common-mode bias
from returns entering and leaving the grid under rotation, and cancels).

---

## 2026-08-10 — Radar channel normalization (W2)

Measured over 1500 cached keyframes of `v1.0-trainval` at `nsweeps=5`, occupied
cells only:

| channel | min | p1 | median | p99 | max | std |
|---|---|---|---|---|---|---|
| count | 1 | 1 | 1 | 6 | 16 | 1.11 |
| rcs (dBsm) | −5.0 | −4.5 | 5.0 | 27.5 | 52.0 | 7.27 |
| vx (m/s) | −28.7 | −5.4 | −0.02 | 7.9 | 22.8 | 1.64 |
| vy (m/s) | −31.7 | −1.8 | 0.00 | 1.8 | 20.5 | 0.57 |
| lag (s) | −0.04 | −0.03 | 0.11 | 0.34 | 0.49 | 0.11 |

Occupied cells are 0.88% of the grid on average. 69% of occupied cells hold
exactly one return; 90% of returns are under 0.5 m/s.

Left raw, per-channel std spans **62×** (0.11 for lag vs 7.27 for RCS), so the
first conv's activations would be dominated by RCS and the lag channel would
contribute almost nothing.

### Decisions

| Decision | Why | Rejected |
|---|---|---|
| **Scale only — no mean subtraction** | 99% of the grid is empty and holds 0. Subtracting a mean gives every empty cell a constant non-zero value the encoder must learn to ignore, and destroys "0 means no return", which is what lets the channel set work without a sentinel | Standardizing to zero mean / unit variance, the reflexive choice |
| `log1p` on count, then ÷2 | Count is evidence-like and long-tailed: 1→2 returns says far more than 15→16. log1p keeps p99 at 1.95 while the raw max is 16 | Linear ÷6 — workable, but spends most of the range on rare cells |
| RCS ÷ 20 | Round number near the p99 of 27.5; median lands at 0.25, p99 at 1.4 | Standardizing (breaks the zero invariant); clipping (discards the strong-reflector signal that distinguishes vehicles from clutter) |
| Velocity ÷ 10 | p99 of \|vx\| is 7.9 m/s; keeps the 90% near-stationary bulk near 0 without crushing the moving tail | Per-component scaling — vx and vy differ in spread, but a shared scale keeps the velocity *vector* undistorted, which matters since direction is the signal |
| Lag ÷ (nsweeps × 0.1 s) | Scales with history length, so the channel's distribution stays comparable across the W4 sweeps ablation instead of shrinking as history shortens. 0.1 s matches the measured 0.49 s over 5 sweeps | A fixed divisor — would make the 1-sweep and 7-sweep ablation arms differ in channel statistics as well as in content, confounding the comparison |
| `radar.normalize` config toggle, default True | Keeps raw physical units inspectable for overlays, and makes this an ablation axis if the encoder misbehaves | Hardcoding |
| `rasterize` stays in physical units; `normalize` is separate | Debug tools, overlays and the alignment checks should see dBsm and m/s, not scaled numbers | Folding the scaling into `rasterize` |

### Result

Per-channel std after scaling: 0.100 – 0.353, a **3.5×** spread instead of 62×.
All p99 values fall in [0.12, 1.4].

Verified on 3177293 empty cells across 10 batches: **zero** non-zero values in
any channel, everything finite, and 99.29% of the grid still exactly zero. The
sentinel-free design survives normalization, which is the property the whole
channel set depends on.

---

## 2026-08-10 — W2 done: end-to-end verification

`scripts/check_radar_loader.py` collects every check that mattered while building
W2 into one command, so a regression costs one run rather than a re-derivation.
Run it after touching accumulation, the cache format, `rasterize`, `normalize`,
or the augmentation wiring. It exits non-zero on failure.

```
v1.0-mini | 10 batches x 8 | radar loader checks

  [PASS] shape     (8, 5, 200, 200) torch.float32, grid matches vehicle, all finite
  [PASS] baseline  radar adds exactly one key; every camera-only tensor bit-identical
  [PASS] zeros     3176667 empty cells, 0 non-zero values across all channels
  [PASS] scale     per-channel std 0.18/0.35/0.13/0.10/0.23, spread 3.4x
  [PASS] align     aug off: 15.5% inside GT vs 1.8% null (8.5x), 23303 cells
  [PASS] align     aug on : 14.6% inside GT vs 1.7% null (8.8x), max|bev_augm-I| 29.0 m
  [PASS] control   radar un-augmented: 2.1% vs 1.7% null (1.2x) -- collapses
```

The `control` line is the one to keep. It reintroduces the step-5 bug on purpose
and asserts that alignment collapses to chance; without it, `align` could be
passing for reasons unrelated to the radar being correctly placed. A check that
cannot fail proves nothing.

`scripts/plot_radar_loader.py` draws the visual counterpart —
`results/figures/radar_loader_overlay.png`, 20 **augmented** training samples
straight from the dataloader. The W1 overlay drew raw devkit returns; this draws
what the model is actually fed, because the augmented sample is the case that
breaks silently and the un-augmented one always looked fine. Panels are titled
with their jitter magnitude: radar and GT still agree at 25–30 m of ego-frame
translation, which is the claim. `--no-augment` produces the comparison figure.

The overlays also show, plainly, what the alignment percentages mean: long linear
runs of returns along walls and barriers, with vehicle clusters among them. Radar
sees far more than vehicles, and the fusion model's job is to pick the vehicles
out.

### Mechanical grid assertions

`scripts/test_radar_grid.py` — deterministic, needs no nuScenes, runs in
milliseconds, and is run first by `check_radar_loader.py`.

Grid orientation is the most expensive bug available in W2: a transposed or
flipped radar map is invisible in the loss and costs a full run to find. The
overlays and the null-based alignment check *would* catch it, but only
statistically, only after loading real data, and only by reporting "alignment is
poor" rather than naming the axis.

| Check | What it pins down |
|---|---|
| `convention` | 9 probe points must land on the cell **`get_view_matrix` would give**, not on arithmetic I derived by hand. Ties the rasterizer to the model's own convention, so either side drifting fails |
| `known` | Explicit indices for canonical points — a matching pair of conventions drifting the *same* wrong way would still pass `convention` |
| `aggregate` | count / max / mean / mean / min, on four points sharing one cell |
| `bounds` | Out-of-grid points dropped, not wrapped or clamped; interval half-open `[min, max)` |
| `normalize` | Empty cells stay 0 in every channel; signs and finiteness preserved |

**Mutation-tested**, because a check that cannot fail proves nothing. Each
classic bug was injected and the suite confirmed to catch it:

| Injected bug | Caught by |
|---|---|
| x/y transposed | `convention`, `known` |
| rows flipped (forward↔backward) | `convention`, `known` |
| cols flipped (left↔right) | `convention`, `known` |
| resolution 0.5 → 1.0 (a transcribed constant drifting) | `convention`, `known` |
| RCS aggregation changed | `aggregate` |

Writing the suite immediately caught a real defect in its own first draft — the
test built CACHE-layout points while letting `rasterize` default to `DEVKIT`,
which indexes row 5 of a 5-row array. That is the class of error it exists for.

### One source of truth for the grid

`radar.bev_config()` / `grid_from_config()` read the `bev` block from
`config/data/nuscenes.yaml`. **No script transcribes the extent or resolution.**

A copied constant that drifts from the model's grid is the most expensive bug
available in this part of the project: every verification tool keeps passing
while measuring a different grid than the one being trained on. Four files
carried their own copy — `radar_accumulate.py`, `plot_radar_bev.py`,
`check_radar_alignment.py`, and `test_radar_grid.py` itself, which is the one
that mattered most, since a test suite holding its own copy of the thing it
verifies cannot detect that thing changing.

The dataloader never uses these helpers; Hydra hands it `bev` directly. They
exist so the standalone scripts read the same numbers.

Probe coordinates inside `test_radar_grid.py` are expressed as fractions of the
extent for the same reason. Verified by temporarily switching the config to a
128×128 grid over 64 m: the whole suite passes unmodified on both grids, and the
mutation tests still catch a transposition, a row flip and a drifted resolution.

### W2 exit criteria, from the project plan

> Done when: the dataloader yields aligned (camera, radar-BEV, GT) tensors and
> the overlays look right.

Met. The dataloader yields `radar` as `(B, 5, 200, 200)` alongside `image` and
`vehicle`, aligned under augmentation, with the camera-only path bit-identical
when radar is off — so the W1 baseline still stands and "the only difference is
radar" is literally true.

---

## 2026-08-11 — Model wiring, staged training, and the first fusion result (W3)

The radar branch is parallel to the entire camera path, not inserted into it.
`backbone` and `neck` are per-image encoders in perspective space; the lift to
BEV happens at `gs_render`. Radar has been in BEV since W2, so the two meet as
`(B, 128, 200, 200)` tensors immediately after rendering, and everything
downstream — decoder, head, loss, metrics — is untouched.

```
image ─ backbone ─ neck ─ pred_depth ─ gs_render ─┐
                                                   ├─ concat ─ 1×1 conv ─(+)─ decoder ─ head
radar ─ radar_encoder ────────────────────────────┘
```

### Decisions

| Decision | Why | Rejected |
|---|---|---|
| Fuse **before** `decoder`, not before `head` | `BevEncode` is the only stage that mixes BEV features over a large receptive field (200→25→200). Radar fused after it would reach only a 3×3 conv, so a handful of returns per vehicle could not propagate to vehicle-shaped regions | Fusing before `head`, which is where D2's "before the segmentation head" reads most literally |
| Residual fusion, `x + fusion(cat(x, r))`, with the conv zero-initialised | Makes the fusion model **exactly** the camera-only model at step 0, so Stage 1 starts from the baseline's behaviour and radar's contribution grows from zero. The pretrained decoder never sees a shock it was not trained for | Plain `x = fusion(cat(x, r))` with the same zero init — which annihilates the camera features entirely at step 0, since the conv outputs zero. This was written first and caught by the equivalence test |
| Fusion conv built inside `GaussianLSS.__init__`, not a config module | Its shape is fully determined by `embed_dims`, which the model already owns. A configurable module adds an `in_channels` that can disagree with `embed_dims` — a bug class for no flexibility | A `Fusion` module with its own `_target_`. Promote it if W4 wants a gated or attention variant |
| `radar_encoder=None` default; camera-only path unchanged | One class, one checkpoint format. Verified: with radar off the baseline is byte-identical, 8.32M trainable, no `fusion` attribute | A separate `GaussianLSSFusion` model class duplicating `forward` |
| Freeze `decoder` as well as `backbone` and `neck` | D4 says "freeze the camera path"; the decoder is BEV→BEV and arguably not camera path, so this is a judgement call. Freezing it keeps Stage 1 cheap and keeps the pretrained BEV refiner intact, which is what makes the zero-init identity worth having | Training the decoder too — defensible, and the obvious thing to try in W4 if radar's gain plateaus |
| `freeze` as a list of submodule names in config, applied in `ModelModule.__init__` | `configure_optimizers` already filters on `requires_grad`, and `__init__` runs before Lightning calls it, so the existing filter needs no change. `getattr` raises on a typo rather than silently training everything | A boolean `stage1: true` flag — less legible, and hardcodes which modules the stage means |
| `on_train_epoch_start` forces frozen modules to `.eval()` | `requires_grad=False` does **not** stop BatchNorm updating `running_mean`/`running_var`, and Lightning calls `.train()` at every epoch start. A "frozen" camera path would drift for a whole epoch, silently, with no gradient involved | Relying on `requires_grad` alone — the single most plausible way to get a staged-training result that cannot be reproduced from its own checkpoint |
| `init_from` (weights-only) separate from `maybe_resume_training` | Resume restores optimizer state, LR position and global step — correct for a crashed run, wrong for starting Stage 1, where the trainable parameter set has changed. `elif` order means a resumed Stage-1 run does not get clobbered back to baseline weights | Reusing `maybe_resume_training`, which globs the *current* run's uuid and returns `None` on a fresh run — so the fusion model would have trained on a frozen **randomly initialised** backbone, converging to a meaningless number without a single error message |
| `init_from_checkpoint` asserts the missing keys are exactly `radar_encoder.*` / `fusion.*` | The load must be `strict=False` (the camera checkpoint has no radar keys), and `strict=False` will happily load *nothing* on a prefix mismatch | `load_backbone` with `strict=False`: it also rebuilds the model from the checkpoint's own config, which predates the radar branch, discarding the fusion model entirely |

### Mechanical wiring assertions

`scripts/test_fusion_wiring.py` — synthetic tensors, no nuScenes, seconds to run.
Requires CUDA, since the rasteriser has no CPU path.

The failure this guards against is specific: a fusion branch that is wired wrong
still trains, still converges, and still produces a number. Since "radar did not
help" is a result this project is prepared to publish (cut-line C2), a wiring bug
that masquerades as that result is the most expensive failure available in W3.

| Check | What it pins down |
|---|---|
| `fusion_is_identity_at_init` | Radar input cannot reach the output at step 0, and the model is not degenerate — asserted three ways on one model, so no weight copying can confound it |
| `init_from_checkpoint` | The fusion model reproduces the baseline's output exactly, and only radar/fusion tensors were left fresh |
| `stage1_freezing` | Exactly `{radar_encoder, fusion, head}` train. Asserts the module split, not a parameter count, so it survives W4 changing the encoder width |
| `frozen_batchnorm_stays_eval` | Simulates Lightning's `.train()` → `on_train_epoch_start` sequence and checks every frozen BatchNorm is still in eval mode |

Tolerances are measured, not hardcoded: each comparison is made against
run-to-run rasteriser noise sampled on the spot, so the suite does not need
re-tuning on W5's rented A100. On the RTX 5070 that noise is exactly 0, so the
assertions currently reduce to bit-equality.

**Mutation-tested**, as in W2:

| Injected bug | Caught by |
|---|---|
| residual dropped (`x = fusion(cat(...))`) | `fusion_is_identity_at_init`, 1.3e-02 drift |
| zero-init skipped | `fusion_is_identity_at_init` |
| `init_from` prefix mismatch → loads nothing | `init_from_checkpoint` |
| BatchNorm `.eval()` fix removed | `frozen_batchnorm_stays_eval` |

Every equality check is paired with a negative control, since two things that are
trivially equal prove nothing: the output must not be degenerate, and a randomly
initialised model must **not** match the pretrained baseline.

### The overfit test needed to be run unfrozen

The plan's diagnostic is "train on 10 samples until near-zero loss; if it cannot
overfit, the wiring is broken". Run under Stage-1 freezing it is not a valid
test: 7.9M of 8.5M parameters are frozen, so the model *cannot* memorise 10
samples, and it plateaued at train IoU 0.56 — indistinguishable from a genuinely
broken radar path, because the frozen pretrained camera path alone already
segments vehicles adequately.

| Configuration | Steps | LR | Train IoU | Verdict |
|---|---|---|---|---|
| Stage-1 frozen | 300 | 3e-4 | 0.560 | Inconclusive — capacity-limited by design |
| Unfrozen | 300 | 3e-4 | 0.658 | Inconclusive — still climbing, OneCycle had annealed to 1e-5 |
| Unfrozen | 2000 | 1e-3 | **0.854** | Pass — train loss 0.0111 → 0.0025 monotonically, train/val gap 0.854 vs 0.546 |

BEV segmentation IoU has a ceiling well below 1.0 from label rasterisation and
thresholding, so the *signature* is what matters: monotonic loss collapse plus a
widening train/val gap on 10 samples. `fusion/w_norm_radar` went 0 → 1.50 over
that run, which is the direct evidence that gradient reaches the radar branch.

Logging the fusion conv's weight norm **split into its camera and radar halves**
is what makes this observable at all. The conv sees `cat([camera, radar])` on the
input axis; a single lumped norm can grow purely from the camera half, so it
cannot distinguish "radar is being used" from "camera features are being
rescaled". Both halves start at exactly 0 by construction, which makes the radar
half an unusually clean signal — it is zero if and only if radar is contributing
nothing.

### The control run, and why R2 was not enough

Stage 1 trains the head as well as the radar branch, so a fusion model compared
against the upstream checkpoint (R2) conflates "radar helped" with "the head
fine-tuned on mini". R4 is that recipe with the radar branch absent: same frozen
modules, same 2000 steps, same `init_from`, same seed. R3 − R4 is then a
single-variable comparison, which is what D3 demands.

It mattered. R4 scores **40.83**, *below* R2's 41.37 — fine-tuning the head on 10
mini scenes mildly damages a model trained on all 850. Measuring R3 against R2
alone would have folded that penalty into radar's contribution and understated
the effect by roughly half a point on every split.

Results are in `results/baseline.md` (R3, R4). Summary: radar helps on all four
splits, and roughly twice as much at night (+2.10) as in day-clear (+1.18); the
night-to-day-clear gap closes from 2.06 to 1.14. Rain (+1.14) tracks day-clear
rather than night, so on this evidence the benefit is a low-light effect more
than a precipitation one — worth stating plainly before the report drifts into
"radar helps in adverse weather".

`val/num_gaussians` is identical across R2, R3 and R4 on every split. Since
`gs_render` sits upstream of the fusion point, an unfrozen backbone or neck would
move those numbers; they do not move, so the frozen camera path is verified by
the results themselves and not only by the test suite.

### Known limitation, for W4

R3 carries 146K more trainable parameters than R4 (113K radar encoder, 33K fusion
conv), so R3 − R4 does not yet separate radar *information* from added capacity.
The discriminator is cheap and needs no retraining: evaluate R3's weights with
the radar input zeroed or shuffled. If the gain survives it was capacity; if it
collapses it was radar. This belongs alongside the two planned W4 ablations and
is arguably a stronger result than either.

**Resolved in W4 — see "The capacity discriminator" below. The gain is radar.**

### W3 exit criteria, from the project plan

> Done when: the fusion model trains stably on mini and produces a full eval row.

Met, with a matched control the plan did not require. Wiring implemented and
mutation-tested, overfit test passed, Stage-1 training stable over 2000 steps,
and four-way condition rows exist for both the fusion model and its control.

---

## 2026-08-14 — The capacity discriminator (W4)

R3 beats its matched control R4 by +1.52 IoU, but R3 also carries 146K more
trainable parameters. The W3 entry above flagged that as the open question. It is
now closed: **the gain is radar information, not capacity.**

The test needs no retraining. Re-evaluate R3's own weights with the radar input
corrupted, two ways:

- **zeroed** — the radar grid replaced by all zeros. Empty cells already hold 0 in
  every channel and normalisation is scale-only, so this is precisely what "no
  returns anywhere" rasterises to. It is a dead sensor, not an out-of-distribution
  input — which matters, because the robustness claim depends on the model seeing
  something it could legitimately see in deployment.
- **shuffled** — each scene reads another scene's radar cache under a fixed
  derangement, index-matched within the scene. Sweep count, sparsity, accumulation
  and ego-motion statistics all survive; only correspondence to the camera view
  breaks.

Results and the full tables are in `results/baseline.md`. Headline, 3-seed means
on `val_clean`: intact **42.24**, control 40.72, zeroed 40.17, shuffled **38.75**.

### Decisions

| Decision | Why | Rejected |
|---|---|---|
| **Shuffle** is the primary discriminator; zeroing is secondary | Zeros are in-distribution for a 98.8%-empty grid, so a model could score well on them by ignoring an input it correctly reads as "nothing there". Shuffling preserves the input statistics and breaks only the correspondence, which is the thing under test | Zeroing alone, which the W3 note listed first and which would have been the weaker experiment |
| Shuffle **scene-to-scene**, index-matched within the scene, not sample-to-sample | Sweep accumulation is temporal: consecutive frames share ego-motion-compensated returns. A per-sample shuffle would break that continuity too, so a drop could be blamed on incoherent accumulation rather than on wrong-scene radar | Uniform per-sample permutation across the whole split |
| Donor permutation is a **derangement**, fixed at `RADAR_SHUFFLE_SEED = 4242` across all three seeds | No scene may donate to itself, or a fraction of samples would silently be a control. Fixing the seed keeps seed variance from being confounded with donor variance | A fresh permutation per run — cheaper, and makes the three seeds not strictly comparable |
| `radar.ablate` is a config key asserted **val-only** | The ablation is an evaluation-time input swap. A training run that silently picked it up would produce a model, a checkpoint and a plausible number, with nothing anywhere saying the radar was fake | A separate eval script duplicating the dataloader, which drifts from the real one |
| Donor map installed **before** the `loader=False` early-return in `get_split` | The notebook and qualitative paths build their own DataLoader from the returned datasets. Installing only on the loader branch meant those paths ran an "ablation" that served unshuffled radar and said nothing | Installing it where the DataLoader is built, which is where it was first written |
| Ablated rows keep best-of-{0.40,0.45,0.50} threshold selection | Same protocol as every other row in `results/baseline.md`. Corrupting the input changes the score map's calibration, and several ablated rows do select 0.40 where their intact counterpart selected 0.45 | Pinning ablated rows to the intact model's threshold — defensible, but it handicaps the ablation with an operating point chosen for different inputs |

### What the numbers say

**Capacity explains nothing.** The 146K parameters are present and trained in
every ablated row. Shuffling still erases the entire +1.52 and puts the model
below camera-only in **12 of 12** seed×split comparisons.

**The model is actively harmed by wrong radar**, not merely unhelped by it —
1.97 below control overall, 3.75 below at night. That is a stronger statement
than "the gain disappears": a model ignoring the channel could not be hurt by its
contents. Intact > zeroed > shuffled holds in 12 of 12 seed×split comparisons.

**Dead radar degrades gracefully**, 0.29–0.63 below control on the 3-seed means.
Not *equal* to control, which is the honest phrasing — it is consistently a little
below (11 of 12 comparisons). Most likely the fusion conv has adapted its
camera-path weighting to a world where radar carries signal, so a permanently
blank channel sits slightly off the distribution the head was tuned for even
though any individual blank cell does not. Worth one line in the report, not an
investigation.

**Reliance predicts vulnerability.** Per seed, night gain from intact radar and
night damage from shuffled radar are monotone together: +2.10/−1.43,
+4.70/−4.41, +4.79/−5.41 for seeds 2025/2026/2027. This is also why the ablated
columns carry far more seed spread (±2.24 at night) than the control (±0.18) —
the seeds differ mainly in how much they learned to lean on radar, and corrupting
the input amplifies exactly that. There is no fixed "shuffled floor": night
shuffled ranges 33.26–37.52.

One seed was sufficient to settle capacity. The monotone reliance/damage
relationship exists only because all three were run, and it is the more
interesting finding of the two.

### Scope note

This is a discriminator, not one of the two W4 ablations the plan budgets
(sweeps 1 vs 5–7; velocity channels on/off). Those are still open, and both
require retraining.

---

## 2026-08-15 — Velocity channels, and the frozen config (W4)

The radar grid carries `[0] count, [1] RCS, [2] vx_comp, [3] vy_comp, [4] lag`.
R7 retrains the R3 recipe on `[0, 1, 4]` at the same three seeds. Result in
`results/baseline.md`: the fusion gain is entirely intact without velocity
(+1.94 over control on 3 channels, against +1.52 on 5), and the seed spread
collapses — ±0.23 vs ±1.35 at night.

### Decisions

| Decision | Why | Rejected |
|---|---|---|
| **Drop** the velocity channels (`inC: 3`), do not zero them | A zeroed channel is constant across the whole dataset, so the 1152 encoder weights reading it get no gradient and never leave initialisation. Calling that "capacity held constant" would be cosmetic, and W4's whole point was refusing that kind of claim | Zeroing, which was the first proposal here — it keeps the parameter count identical on paper only |
| Channel selection applied **after** `normalize()` | `normalize()` addresses rows 0-4 positionally (`out[2] = bev[2] / VELOCITY_SCALE`). Selecting first would silently scale the lag channel by the velocity constant — wrong numbers, no error | Slicing at rasterization time, which would also force `rasterize()` to learn about the ablation |
| Cross-group assertion in `common.py::setup_experiment` | `radar.channels` is in the data config and `radar_encoder.inC` in the model config, with nothing tying them together. A mismatch is a shape error at best and 2000 wasted steps at worst | Checking on the first forward pass — too late, and only on the training path |
| **Frozen config drops velocity**: `channels: [0, 1, 4]`, `inC: 3` | Same accuracy, materially better reproducibility, 1152 fewer parameters, and a simpler input to describe. Keeping channels that have been shown to do nothing is harder to defend than dropping them | Keeping all five "in case they help at full scale" — untested speculation, and the ablation can be re-run at full scale if it ever matters |

### Why the null was predicted, and why it is still worth reporting

D1 records two facts measured in W1: radar velocity is **radial only**, so
cross-traffic reads as near-stationary, and **91% of returns have
`|v_comp| < 0.5 m/s`**. The task is vehicle occupancy segmentation, which has no
mechanism to reward a motion signal. So the expected result was "no effect", and
that is what happened. A confirmed prediction is a weaker headline than a
surprise but a stronger sign that the measurement is trustworthy — and it closes
off "did you even check?" for the report.

### The variance collapse is the actual finding

R7's seed spread is ~6× smaller than R3's at night (±0.23 vs ±1.35) and ~3×
smaller overall. Two channels that are near-zero almost everywhere carry no
task-relevant signal, but they do give a freshly initialised encoder something
seed-dependent to fit. R3's weakest seed was 2025 at night (41.05 against 43.32
and 43.46); R7 has no equivalent (42.85 / 42.87 / 43.26). This is why the frozen
config drops them: the night number has been the least stable figure in the
project, and this removes most of that instability without costing accuracy.

R7 is **not** better than R3. The +0.42 overall is inside the noise — per-seed
paired differences +0.87 / +0.35 / +0.04, spread as large as the effect. The
claim is "no measurable difference", and the report must not upgrade it.

### Consequence for existing checkpoints

R3/R5/R6 checkpoints carry a 5-channel radar encoder. Once the frozen config
defaults to 3, evaluating them requires
`data.radar.channels=[0,1,2,3,4] model.radar_encoder.inC=5` explicitly. The
assertion above makes that a clear message rather than a confusing failure, and
the provenance table records which rows need it.

### Scope

Mini-scale, one class, occupancy task. This is a configuration decision for this
study, not a claim that radar velocity is useless. A velocity-aware task — motion
forecasting, or a velocity-supervised head — is the natural next experiment and
remains listed as future work.

---

## 2026-08-15 — Sweep count, and W4 closed

R8 retrains the frozen config on a 1-sweep radar cache. Result in
`results/baseline.md`: 5 sweeps beat 1 by **0.67 IoU overall**, consistently —
all 12 seed×split differences negative, difference spread ±0.15. Unlike the
velocity ablation this is a real effect, and it is the number that justifies W2's
custom multi-sweep accumulation.

The more interesting half: 1 sweep still beats camera-only by +1.27 overall and
**+3.72 at night**, which is 96% of the 5-sweep night gain. The night benefit is
therefore not an accumulation effect — it is radar seeing anything at all where
the camera degrades. Accumulation adds a roughly uniform 0.5-0.7 across all four
conditions, i.e. denser evidence everywhere rather than a condition-specific
mechanism.

### Decisions

| Decision | Why | Rejected |
|---|---|---|
| A second cache directory (`radar.cache_dir`), not `--overwrite` | One directory holds one manifest, one `nsweeps`, and `radar_<token>.npz` names collide. Rebuilding in place would destroy the 5-sweep cache that every result from W3 onward depends on, to run one ablation | `precompute_radar.py --overwrite`, which the script offers and which is the obvious wrong move here |
| Build a real 1-sweep cache rather than filter the 5-sweep one | The cache stores per-point `times`, so filtering looked free. Measured: the five radars fire up to 73 ms apart against a ~77 ms sweep period, so per-sweep clusters overlap and no global threshold separates them. Some samples would silently get 4 radars, others 6 sweeps' worth | A `times` threshold, which was the plan until the distribution was actually plotted |
| Ablate against **R7**, not R3 | R7 is the frozen config. Comparing 1-sweep-3-channel against 5-sweep-5-channel would move two variables at once | Comparing to R3, the more familiar number |
| Frozen config keeps `nsweeps: 5` | 0.67 IoU is worth a 5× larger cache at mini scale, and the cost is preprocessing rather than model compute — inference sees one grid either way | `nsweeps: 1`, which would drop the sweeps-archive dependency entirely and is the fallback if W5 disk or mount problems bite |
| No fourth arm to separate density from the lag channel | At 1 sweep the lag channel is near-constant (±0.035 s), so R8 is effectively 2-channel and the −0.67 conflates point density with losing that channel. Stated as a caveat instead — the W4 budget was two ablations, and both are spent | A "1 sweep, count + RCS only" run, which would isolate it cleanly and cost a fourth training run |

### Operational consequence for W5

`nsweeps: 5` means the full-scale cache build needs the non-keyframe sweeps
archive mounted — the loop-mounted image on the external drive that goes missing
after a reboot (see the 2026-08-09 operational note). At 1 sweep it would not,
since only keyframe `.pcd` files are read. Mount it before the trainval build,
not during.

### W4 exit criteria, from the project plan

> Done when: config frozen; fusion >= camera-only on mini overall, or clearly
> ahead on mini rain/night.

Met, and by a wide margin: **+1.94 overall** for the frozen config against its
matched control, +4.25 at night. Config frozen as radar `channels: [0, 1, 4]`,
`nsweeps: 5`, `radar_encoder.inC: 3`, fusion residual with zero-init conv,
`freeze: [backbone, neck, decoder]`.

Three W4 items were delivered rather than the two the plan budgeted: the capacity
discriminator (which the plan listed as highest-value), the velocity ablation and
the sweep ablation. The optional gated-fusion row was initially **not** taken, on
the grounds that it competes with the trainval download for the remaining slack.
That call was reversed the same day and the row was run; it won, and the frozen
config changed as a result. See the gated-fusion entry below. The reasoning above
is left standing rather than edited away — the cost argument was sound, and what
overrode it was a decision to spend the hour, not a flaw in the argument.

---

## 2026-08-15 — Gated fusion (W4 optional row), and the frozen config revised

The plan's optional third row, taken after all: a per-location gate on the fusion
residual, `x = x + sigmoid(gate(cat(x, r))) * fusion(cat(x, r))`, where `gate` is
a 3x3 conv to one logit (2,305 parameters). It won on all four splits and the
frozen config changed to match: **+2.55 overall and +5.01 at night** over the
matched control, against plain concat's +1.94 / +4.25.

### Decisions

| Decision | Why | Rejected |
|---|---|---|
| Gate the **residual**, not the two sources | `x = w0*x + w1*fusion(z)` with softmax weights halves the camera features at initialisation, since the weights start at 0.5/0.5 — a shock to a frozen pretrained decoder, and it would confound "gating helps" with "the init got worse". Gating the residual keeps W3's zero-init identity exact for any gate value | The textbook two-source softmax mix, which is the form the plan's wording suggests |
| One logit + sigmoid, called a 2-way softmax | The sigmoid of one logit is exactly the softmax weight over two logits, so this satisfies the plan's spec while keeping the identity property. Saying so explicitly matters — the code does not literally contain a `softmax` call | A literal 2-channel softmax, which needs a bias hack to approximate identity and still only approximates it |
| Criterion fixed **before** the runs | The gate adds parameters, and W4 established a house standard for capacity questions. "Beat plain on overall and night with non-overlapping seed spreads" was written down first so a +0.2 could not be talked into a win afterwards | Deciding after seeing the numbers |
| Discriminator re-run on the gated model | The gate sees `cat(camera, radar)` and could condition on the camera half alone, buying IoU through spatially adaptive scaling without using radar better. Same question as the capacity discriminator, same tool | Accepting the IoU gain at face value |
| Frozen config becomes `gated_fusion: true` | It wins on every split, the gain is radar-dependent (below), and the cost is 2.3K parameters | Keeping plain concat for simplicity — defensible if the gain had been inside the noise, which it is not |
| `'gate.'` added to the `init_from_checkpoint` whitelist | Like `radar_encoder.` and `fusion.`, the gate is absent from every camera-only checkpoint by construction, so it is a legitimate missing key. Without this every gated run dies at startup | Loosening the check to `strict=False` with no whitelist, which is what the assertion exists to prevent |

### The gate is not a camera-side trick

Shuffled radar hurts the gated model **more** than it hurt R3 — −4.83 vs −3.49
overall, −8.67 vs −7.61 at night — and puts it below camera-only in 12 of 12
seed x split comparisons. Gating increases dependence on radar rather than
substituting for it. This is the result that makes the +0.61 reportable.

### The gate learned a spatial prior, not per-sample trust

The gate diagnostic was added to test whether the gate opens wider where cameras
degrade. It does not, and the sharper finding is that it is barely input-adaptive
at all: feeding the model **another scene's radar moves `gate_mean` by 0.0005**
(0.5373 -> 0.5378 overall, 0.5271 -> 0.5274 at night). A gate doing per-sample
sensor arbitration would close when the radar is wrong.

So the mechanism is a learned **static spatial prior** — where in the BEV grid
radar evidence is worth applying — not dynamic trust. The report must claim the
former; the latter is the claim this architecture invites and the evidence does
not support. Per-condition means (night 0.5392 vs day-clear 0.5486) do differ
reproducibly across all three seeds, but by ~0.01 on a statistic that sits close
to its 0.5 initialisation and is dominated by the ~99% of cells with no returns.
Visualising the per-sample gate map is the check that would settle it.

### Revised frozen config

`gated_fusion: true`, radar `channels: [0, 1, 4]`, `nsweeps: 5`,
`radar_encoder.inC: 3`, residual fusion with zero-init conv,
`freeze: [backbone, neck, decoder]`, 2000 steps, `init_from` the camera baseline.

---

## 2026-08-15 — Full scale, trained locally (W6)

The main table exists: fusion **45.95** vs matched control **40.74** on the real
`train` split, evaluated on the original 150-scene `val`. **+5.21 overall, +7.64
at night**, and +4.58 over the released camera checkpoint. Numbers and caveats in
`results/baseline.md`.

### Decisions

| Decision | Why | Rejected |
|---|---|---|
| Train locally; skip the rented GPU and the W5 download entirely | nuScenes trainval was already on disk (53 GB samples, 139 GB sweeps, all 850 label JSONs, radar caches at both sweep settings), so the plan's "hidden time sink" was already paid. Measured 5.62 it/s at batch 4 with the camera path frozen -- 20 min/epoch, both arms in an evening | Renting a cloud GPU and re-downloading trainval, which the plan assumed was necessary |
| Reuse the released camera checkpoint rather than retraining a baseline | The paper's budget is 50 epochs at batch 8 (= the config's 360,000 steps at batch 4). Locally that is ~100 h at best, and a 20%-budget from-scratch baseline would be *worse* than the released 41.37 -- lowering our own bar. Both arms share the init, so the delta is unaffected by whose checkpoint it is | Training the camera baseline from scratch, "for independence" |
| 28,000 steps (4 epochs), identical both arms | Stage 1 fits 591K parameters (7%) onto a converged model: adaptation, not pretraining. Generous enough that undertraining is not an objection, and only ~20 min more per arm than 3 epochs. OneCycle needs the budget up front, so a completed run cannot be extended -- it would have to be redone, and the control redone with it | Reusing the inherited `max_steps: 6460` (0.9 epochs at batch 4), or matching the paper's 360,000 |
| Still ran the matched control at full scale | W3 established that measuring against the released checkpoint alone overstates the gain, because Stage 1 also refreshes the head. R11 lands 0.63 below R2, reproducing that penalty at scale -- so the control is doing real work | Comparing R12 against R2 only, which would have inflated the result by ~0.6 |
| Re-ran the discriminator at full scale | The mini result was +2.55; this is +5.21. An effect that grew that much deserves the same test rather than inheriting the earlier verdict | Carrying over the mini-scale conclusion |

### The evaluation-split mistake

The first evaluation of both checkpoints ran on the `_clean` splits, because
`SPLITS` was still exported in the shell from the mini work and
`eval_conditions.sh` reads it as `${SPLITS:-...}`. Full-scale models train on the
real `train` split and must use the original splits.

Cost: nothing numerically (+0.08 control, +0.09 fusion when re-run) but the rows
were not comparable to R2 until corrected. The fix that matters is the second one:
`eval_conditions.sh` now prints `splits :` in its log header. An env-var override
does not appear on the command line, so it was invisible in provenance and only
discoverable by reading the split names in the body of the log.

### What the numbers say

**The gain roughly doubles with data** -- +2.55 at mini, +5.21 at full scale;
+5.01 to +7.64 at night. Consistent with the architecture: the camera path is
frozen, so the radar branch and head are the only things learning, and they are
what benefits from 90x more data.

**Shuffled radar erases all of it** and drops below camera-only on all four
splits (-6.60 overall, -9.80 at night), with more damage than at mini. A model
trained on 28,000 samples leans on radar harder, so corrupting it costs more.

### Known weaknesses of this result

Single seed. Checkpoints selected by best `val/metrics/mIoU` on the reporting
split -- consistent with every prior row, but the two arms peaked at different
steps (14,065 and 21,098 of 28,000), so the selection bias does not cleanly
cancel. Both inherit the released checkpoint's provenance on trust.

### Consequence for the efficiency claim

Measured convolutional cost: radar_encoder 4.49 + fusion 1.31 + gate 0.09 =
**5.90 GMAC**. The planned "+146K params = +1.8% overhead" line is misleading --
the radar branch runs three convs at full 200x200 BEV resolution, and dense
convolution does not exploit the grid being 98.8% empty. W7 must report measured
latency rather than a parameter count. If a lower number is wanted, encoding
radar at 100x100 and upsampling before fusion would cut the encoder ~4x on an
input that is almost all zeros.

> **Corrected in W7.** This section first read "~19% on top of the camera-only
> path", dividing 5.90 by decoder 19.01 + backbone 11.82 = 30.83 and silently
> omitting neck 19.76 and head 17.72 -- more than half the camera path. Against
> the full 68.31 GMAC the radar branch is **+8.6%**, and measured latency is
> **+7.3 to +8.1%**. The 19% overstated our own cost by a factor of two; the
> report must not use it.

### D5 validated (W5 exit)

D5 permits reusing the reproduction checkpoint as the baseline **"if your
reproduction checkpoint used the same schedule you'll use for fusion"**. That
condition is **not** met and should not be claimed: `effb4_224_480_2.ckpt` was
trained by the authors for 50 epochs at batch 8 with a cosine schedule and
nothing frozen; our Stage 1 is 4 epochs at batch 4, OneCycle-linear, camera path
frozen. Different schedule, different trainable set, different optimiser
trajectory.

What licenses the reuse instead is **R11**: a control given the identical
Stage-1 schedule from the identical initialisation, so R12 - R11 is
single-variable no matter how the shared starting point was produced. This is
strictly stronger than D5's escape clause, which would have compared fusion
against a checkpoint that never received the Stage-1 head refresh -- and R11
lands 0.63 below R2, so that refresh is worth about 0.6 IoU. Taking D5's
shortcut would have folded that penalty into the radar gain and overstated it.

W5's exit criterion ("full-scale baseline number is logged with the four-way
split") is met twice: R2 at 41.37 / 40.85 / 39.81 / 41.58 and R11 at
40.74 / 40.09 / 39.08 / 41.01, both on the original splits.

**Budget:** D5 capped rented compute at EUR 150 and assumed two rented full-scale
runs. Spent: **EUR 0**. nuScenes trainval was already on local disk and Stage 1
converges in under an hour of RTX 5070 time per arm, so the entire study --
mini development, four ablations, and both full-scale runs -- ran on one
consumer GPU. Worth one line in the report: it is a reproducibility claim, not
just a cost saving.

### Convergence evidence: 4 epochs was already generous

Validation IoU at each of the seven validation points (every half epoch):

| step | R11 control | R12 fusion |
|---|---|---|
| 3,515 | 40.60 | 43.89 |
| 7,031 | 40.56 | 44.96 |
| 10,548 | 40.61 | 44.77 |
| 14,064 | **40.74** | 45.91 |
| 17,581 | 40.73 | 45.41 |
| 21,097 | 40.74 | **45.95** |
| 24,614 | 40.68 | 45.72 |

The control is flat from half an epoch (0.18 total spread). Fusion reaches ~44.9
within one epoch and then oscillates in a 45.4-46.0 band with no trend. **More
training would buy nothing**, which also answers whether rented compute was worth
it: the constraint was never compute, it was convergence, and both arms converged.

Two consequences. Future full-scale runs can use 7,000-14,000 steps rather than
28,000, halving the cost of adding seeds. And the reported figures are maxima of
flat noisy bands -- honest central values are ~40.67 and ~45.6, giving a delta of
+4.9 to +5.2 however the checkpoint is selected, so the headline does not depend
on the selection rule.

## 2026-08-15 — The efficiency measurement (W7)

The plan promotes this from a footnote to a first-class deliverable, and it
earns the promotion: every number the project had been quoting about its own
cost was wrong. Parameters said +1.8%, the W6 arithmetic said +19%, and the
measurement says **+7.3 to +8.1%** across four runs.

| | camera (R11) | fusion (R12) | delta |
|---|---|---|---|
| latency p50 | 22.39 ms | 24.02 ms | **+1.62 ms (+7.3%)** |
| latency p99 | 23.22 ms | 24.94 ms | +1.72 ms (+7.4%) |
| peak memory | 360.6 MiB | 361.6 MiB | +1.0 MiB (+0.3%) |
| parameters | 8.32 M | 8.47 M | +1.8% |
| conv+linear | 68.31 GMAC | 74.21 GMAC | +8.6% |

`scripts/bench_latency.py`, artifact `results/bench_latency_20260815_1751.json`.

### Decisions

| Decision | Why | Rejected |
|---|---|---|
| Both arms in one process, interleaved A/B/A/B | Thermal drift and clock behaviour then hit both equally. A single A-then-B ordering hands the second arm a hotter GPU, worth 1-2% -- and the second arm is the one we want to look expensive | Two separate runs, differenced afterwards |
| Time real val samples, not random tensors | `gs_render`'s cost tracks how many Gaussians survive the opacity filter, which varies by scene (3583 at night, 4536 in rain). Noise input would misreport the one stage whose cost actually moves | Synthetic tensors of the right shape |
| Report P50 and P99, never a mean | The tail is what a deployment budgets for, and a mean hides it | Mean FPS, the field's habit |
| Report deltas and ratios only; no absolute FPS against the paper | Different GPU. Our 45.6 FPS vs the paper's 67.9 is hardware, not a reproduction failure -- putting them side by side would invent a regression | Quoting our FPS next to Table 3's |
| Measure peak memory in its own pass, one model on the GPU at a time | Both models resident during the timed loop puts ~33 MB of the other arm's weights in each arm's peak. The first attempt returned 393.8 MB for both -- equal and meaningless | Reading peak memory from the timed loop |
| Per-stage timing by CUDA events on forward hooks | Reads back after one synchronize per iteration, so instrumentation never serialises the stream mid-forward | `time.time()` around stages, which measures launch time, not GPU time |

### MACs mispredict latency, badly

The aggregate agrees (+8.6% MACs vs +7.4% measured) but the per-stage numbers do
not, and the disagreement is the interesting part:

| stage | GMAC | p50 | note |
|---|---|---|---|
| backbone | 11.83 | 12.78 ms | 17% of the MACs, 53% of the time |
| decoder | 19.01 | 2.00 ms | most arithmetic in the model, 8% of the time |
| radar_encoder | 4.49 | 0.51 ms | |
| gate | 0.09 | 0.50 ms | **1.6% of the branch's MACs, 44% of its time** |

The gate is one 3x3 conv producing a single channel, but it streams a
256x200x200 input to do it: bandwidth-bound, not compute-bound. Anyone costing
this architecture on paper would have priced the gate at nothing. This is the
argument for the whole exercise, and it belongs in the report.

### What the radar branch costs, decomposed

Radar modules 1.15 ms + concat/gate-multiply/residual 0.31 ms (plain tensor ops,
so no module and no hook) = 1.46 ms, against an arm-level delta of 1.62 ms. The
gap is the difference between a p50 of sums and a sum of p50s. **The arm-level
delta is the number to report** -- it is the only one that requires no
attribution assumptions.

The branch's cost is also *constant in the radar return count*: it is a dense
convolution over a grid that is 98.8% empty either way. A scene with three
returns costs exactly what a scene with three hundred costs.

### Cross-check against the paper

Table 3 reports 0.36 GiB for the camera-only model. We measure **360.6 MiB =
0.352 GiB** at batch 1 from an independent harness. That agreement is the only
external validation available for this tooling, and it lands. The FPS column does
not agree (45.6 vs 67.9) and should not be expected to: the paper names 2x RTX
4090 for training and no GPU at all for Table 3, and a 4090 is roughly 2x an RTX
5070 in fp32.

**The memory position survives fusion**: +1 MiB. GaussianLSS was chosen over
projection-based methods substantially for the 0.36 GiB figure (PointBEV: 1.26),
and the radar branch leaves that intact.

### Radar preprocessing, finally on the clock

Never measured before W7 -- the W2 cache made it free at training time, which is
exactly what hid it.

| path | p50 | p99 |
|---|---|---|
| 5-sweep accumulation, first touch off the external drive | 205 ms | 744 ms |
| 5-sweep accumulation, files in RAM | 8.97 ms | 11.58 ms |
| incremental, 1 sweep (deployment-shaped) | 2.12 ms | 2.63 ms |
| from the W2 cache | 0.67 ms | 0.92 ms |

The 205 ms is **I/O on this machine's external drive**, not arithmetic: the same
work takes 8.97 ms once the `.pcd` files are in the page cache. It is not a cost
of radar fusion and must not appear in the efficiency table. It does retroactively
justify the W2 cache -- 0.67 ms against 205 ms is 300x.

Within the warm number, accumulation is 95% (8.51 of 8.97 ms); rasterize plus
normalize is 0.44 ms. Accumulation is unoptimised devkit Python: 25 file opens,
per-sweep record lookups, `Quaternion` maths. None of that exists on a vehicle,
where sweeps arrive one per radar cycle into a rolling buffer and the pose comes
from the ego state estimator.

### The three regimes, and which one the report leads with

| assumption | per frame | vs camera-only |
|---|---|---|
| serial -- CPU then GPU, nothing overlaps | 24.02 + 2.12 ms | +17% |
| rolling buffer -- sweeps transformed on arrival, only rasterization at frame time | 24.02 + 0.44 ms | +10% |
| pipelined throughput -- frame N+1's preprocessing overlaps frame N's forward | 24.02 ms | +8% |

Lead with **+8% as the measured GPU cost**, state **+10% as the realistic
deployed cost**, and keep **+17% as a floor-of-effort bound**. Which one applies
is an implementation choice, not a property of the method, and saying so is more
defensible than quoting whichever flatters the result.

### The frontier claim, now that it can be priced

The paper prices its own two routes to more accuracy:

- resolution 224x480 -> 448x800: **+2.6 IoU** (38.0 -> 40.6) for **3.3x** the backbone pixels;
- projection-based (PointBEV): **+0.7 IoU** (38.0 -> 38.7) for **2.1x** the latency and **3.5x** the memory.

Ours: **+5.21 IoU for ~8% latency and +0.3% memory**, within our own protocol.
Both of the paper's routes cost multiples; this one costs single-digit percent.

Two constraints hold, both from W6 and neither negotiable: +5.21 is R12 over R11
on our protocol and **does not get added to the paper's 38.0**; and it is measured
after Stage-1 adaptation on both arms, so it describes what radar adds to this
architecture under our schedule.

### Known weaknesses

fp32 only -- the paper's FPS may be AMP, and a half-precision row would be the
more deployment-realistic comparison. Batch 1 and one GPU. Timed on the `val`
split only, so the claim that the camera path is cheaper at night (fewer
Gaussians) while the radar branch is flat is argued, not measured. The cold-disk
artifact `bench_latency_20260815_1723.json` carries a pre-commit SHA: it came
from an intermediate version of the script, and a genuine first-touch read cannot
be repeated while the page cache holds those sweeps.

### W7 status, from the project plan

The plan's exit criterion is "final numbers are frozen, including the latency
delta". The latency delta is done. Not done: the 3-seed finals, the checkpoint
fix they depend on (`ModelCheckpoint(filename='last', monitor='val/metrics/mIoU')`
saves the *best* model under a name that says otherwise, so no run in this repo
has ever written its final weights), and the range-stratified IoU that D3
promised in W1 and that nothing in `metrics.py` computes.

## 2026-08-15 — Stage 2a: unfreezing the decoder (wiring only)

No numbers yet. This entry records the reasoning and the wiring, so that when the
runs happen the decision is already on the record rather than reconstructed from
whichever way the result went.

### Why this is the next run

W6 concluded "more training would buy nothing", from curves that are flat on the
control from step 3,515 (0.18 IoU of total spread) and trendless on fusion in a
45.4-46.0 band from step 7,031. The corollary was not drawn at the time: if more
data and more steps buy nothing, the binding constraint is **capacity**, and
Stage 1 trains 591K of 8.47M parameters.

The W4 gate diagnostic points the same way. Feeding the model another scene's
radar moves `val/gate_mean` by 0.0005, which was read -- correctly -- as a static
spatial prior rather than per-sample trust. The unasked question is why it could
only learn a static prior: the decoder downstream is frozen to a distribution
that has never contained radar, so the fusion block's only degree of freedom is a
fixed reweighting of *where* radar evidence is injected. It cannot teach anything
downstream to read a radar-informed BEV map. That is a property of the freeze
list, not of gating.

The decoder is the natural first move on the merits, too: 19.01 of 68.31 GMAC
(the largest arithmetic block), directly downstream of the fusion point, and the
only stage with a 200 -> 25 -> 200 receptive field -- the machinery that would
propagate a handful of returns into vehicle-shaped regions. The W3 decision table
already named it: "training the decoder too -- defensible, and the obvious thing
to try in W4 if radar's gain plateaus". It has plateaued.

### Decisions

| Decision | Why | Rejected |
|---|---|---|
| Hold out 20 scenes from `train` for checkpoint selection, not from `val` | Stage 2a curves will not be flat, so selection-on-the-reporting-split stops cancelling in the delta. Carving the holdout out of `val` would mean reporting on 130 scenes and breaking comparability with R1-R13 *and* with every published number; taking it from `train` costs 2.9% of the fitting data, which W6's convergence curves say is nothing | Holding back ~20 val scenes; or keeping selection on `val` and stating the bias, which worked only because the curves were flat |
| Stratify the holdout by the D3 conditions | A selection set that happened to contain no night scenes would select checkpoints blind to the condition carrying this project's headline. `rain+night` is 13 of 700 scenes and rounds to a quota of zero, so small strata get a floor of 1 | Uniform random 20, which is unbiased in expectation and silent when it is not |
| Unfreeze the **decoder only**; backbone and neck stay frozen | `gs_render` sits downstream of the neck and upstream of the fusion point, so freezing both keeps `val/num_gaussians` bit-identical across arms -- the standing evidence that the camera path did not move. Unfreezing the neck forfeits that check for a component the fusion point cannot reach | Full unfreeze (D4's Stage 2 proper), which changes several things at once and costs the Gaussian identity check |
| Discriminative LR: base 1e-4, decoder 1e-5 | 3e-4 into 5.7M weights converged over 50 epochs is how the head-refresh penalty already measured at both scales (R4 -0.54, R11 -0.63 against R2) gets reproduced at ~10x the parameter count. A Stage 2a that damaged both arms would read as "unfreezing does not help" -- a wrong conclusion this project would otherwise write down, and one a matched control cannot catch, since both arms move together | A single LR for everything, which is what every run through W7 used and is correct only while the pretrained parts are frozen |
| Report Stage 1 and Stage 2a as separate rows, whatever happens | The delta may compress as the control improves. That is informative either way and retracts nothing: the Stage-1 rows are committed with their provenance | Replacing the headline with whichever number is larger |

### What was wired

- `scripts/make_selection_split.py` -> `train_fit` (680) + `train_sel` (20),
  committed like every other split, with `--check` for staleness.
- `data.train_split` config key; `train_dataloader` no longer hardcodes `'train'`.
- `lr_scale` config key and `ModelModule.param_groups`. Two assertions matter:
  scaling a frozen module raises (it would silently train Stage 1 while looking
  like Stage 2a), and OneCycleLR is handed a per-group `max_lr` list (a scalar
  gives every group the unscaled peak and undoes the mechanism -- the run still
  converges, and reports a number from a schedule the config says it did not use).
- `GaussianLSSStage2` / `GaussianLSSFusionStage2` experiments, differing only in
  radar. The control's freeze list is in its config now rather than passed on the
  command line as R11's was; a forgotten override is the cheapest way to lose the
  single-variable claim.
- `scripts/test_stage2_wiring.py`: 8 checks, no dataset or GPU needed.

### Three tests had been failing since W4

Found while running the suite, not by looking for them. All three are the same
failure mode -- a constant transcribed into a test that the W4 config freeze then
moved -- and all three are now read from the config, which is the rule
`65b4c07` established for the BEV grid:

- `test_fusion_wiring.py` built a 5-channel radar tensor after the frozen config
  moved to `channels: [0, 1, 4]`, so **every check in the file** died on a shape
  error rather than on anything it tests.
- its copy of the allowed-fresh-prefix list went stale when gated fusion added
  `gate.`; the list now lives in `common.py` as `FRESH_PREFIXES` and is imported
  by both.
- its expected Stage-1 trainable set omitted `gate`.

The suite was written in W3 as insurance against a wiring bug masquerading as
"radar did not help" (cut-line C2). It had been dead for a day, through the two
full-scale runs that produced the headline. Nothing in those runs depends on it
-- the checks pass now, on the same code -- but the insurance was not in force
when it was being relied on. Worth one line in the report's limitations: a test
that fails loudly on startup is not the same as a test that runs.

### Not done here

The runs themselves. Also unchanged from the W7 status: 3-seed finals,
range-stratified IoU (D3, promised in W1, still absent from `metrics.py`), and
the 448x800 resolution question -- which is cheap only if the upstream release
includes a checkpoint at that setting, and is worth as much for protocol
comparability with published work as for IoU.

## 2026-08-16 — Stage 2a ran: the delta grew, the hypothesis did not survive

Numbers in `results/baseline.md`. Fusion **46.44** vs matched control **40.33**
on `val`, **+6.11 overall and +9.09 at night**, against Stage 1's +5.21 / +7.64.

### What was predicted, and what happened

Three things were written down before the runs. Recording how each landed is the
point of writing them down.

| Prediction | Outcome |
|---|---|
| The delta may compress as the control improves | **Wrong, and in the useful direction.** The control *fell* 0.41; fusion rose 0.49; the delta grew by 0.90 |
| Capacity is the binding constraint, so unfreezing the decoder is the largest untested axis | **Mostly falsified.** 5.7M parameters, the largest arithmetic block in the model, directly downstream of the fusion point: worth **+0.49 IoU** to the fusion arm |
| If the frozen decoder confined the gate to a static spatial prior, `gate_mean` should become input-responsive once it trains | **Falsified.** Shuffled radar moves the gate 0.0004, against 0.0005 with the decoder frozen |

The capacity argument was reasonable and is now measured: the W6 curves were flat,
Stage 1 trains 591K of 8.47M parameters, and "more data buys nothing, so capacity
binds" is the natural corollary. It is simply not what this model does. Whatever
separates 46.44 from the 57.3 a related model reports on this base architecture,
the frozen decoder accounts for about half a point of it. The remaining
candidates are resolution and end-to-end backbone training -- and W8 priced
448x800 at 56 days locally, so neither is reachable here.

The gate result is the more interesting one. Two independent tests, with the
decoder frozen and unfrozen, both say the gate is a **static spatial prior** and
not per-sample sensor arbitration. The level moved a lot (0.549 -> 0.398, well off
its 0.5 initialisation) while the input-response stayed at zero. That is a
sharper claim than W4 could make alone, and it is the one the report should make.

### Decisions

| Decision | Why | Rejected |
|---|---|---|
| Report Stage 1 and Stage 2a as separate rows, and lead with Stage 1 | Stage 2a's +6.11 is the larger number, but it is one seed, continued from val-selected checkpoints, and buys its extra delta mostly by the control getting *worse*. Stage 1 is the cleaner claim and is already replicated | Replacing the headline with the bigger delta |
| Lead with `final.ckpt` | Selected by no metric. `best` is now honestly selected too (on `train_sel`), but its ranking did not transfer to `val`, so the un-selected checkpoint is the one that needs no explanation | Reporting only `best`, which is 0.3-0.7 lower on the delta anyway |
| Keep `train_sel` out of the results table entirely | It sits ~15 IoU above `val` for both arms: nuScenes scenes are consecutive segments of longer drives, so scenes held out of `train` share sessions and locations with the 680 fitted. Valid as a stopping signal, invalid as a generalisation estimate | Quoting 55.25 / 59.60 anywhere a reader might mistake them for results |
| Do not re-run W6 or the mini ablations for the BatchNorm bug below | It affects both arms, no learnable weight moved, and the mini rows validate once per epoch so they never triggered it. Re-running the full-scale pair to change nothing that has been measured is not a good use of the remaining weeks | Re-running everything "to be safe", or leaving the bug unfixed for future runs |

### The BatchNorm bug, found by chasing a statistic that should not have moved

`val/num_gaussians` reads 4407.9 for R11 and 4369.7 for R12. It should be
identical: it counts Gaussians surviving the opacity filter, opacities come from
the neck, and the neck is frozen in both arms.

Direct weight comparison against `effb4_224_480_2.ckpt`, all four full-scale
checkpoints:

```
learnable tensors moved in backbone+neck : 0 / 526   (R11, R12, R14, R15)
BatchNorm buffers moved                  : 172       (all four)
```

So freezing works for gradients and the single-variable claim is intact -- but
`requires_grad_(False)` does not stop BatchNorm running statistics, and only eval
mode does. `on_train_epoch_start` set the frozen modules to eval; lightning calls
`.train()` on the whole module again after **every validation loop**. With
`val_check_interval` 0.5 (W6) or 0.25 (Stage 2a), the frozen backbone and neck
spent most of training in train mode, and their statistics drifted -- differently
in the two arms, which is exactly why `num_gaussians` stopped agreeing.

Fixed by overriding `ModelModule.train`, so the invariant is restored on whichever
call lightning makes rather than on the ones known today. The test that was
supposed to catch this passed throughout: it simulated `train()` then
`on_train_epoch_start()`, which is the epoch boundary, and never the
validation-then-resume path. It now asserts both, with a negative control that
reproduces the bug (21 neck BatchNorms in train mode with the override bypassed,
0 with it).

Two lessons worth the report's limitations section. **A passing test proves only
that the sequence it simulates is safe** -- this one had been green since W3 while
the failure it existed to prevent was happening every half-epoch. And
`num_gaussians` was a *proxy* for "the camera path did not move"; it is sensitive
to BN drift, which is harmless, as well as to an unfrozen path, which is not. The
proxy has been replaced in `results/baseline.md` with the direct weight
comparison, which is what the claim was always about and which is cheaper to run.

## 2026-08-16 — Three seeds at full scale; the headline went down, and that is the result

`scripts/run_seeds_fullscale.sh 2025 2026 2027`, six runs in one five-hour pass on
the local RTX 5070. Fusion **45.29 ±0.02** vs matched control **40.71 ±0.04** on
the full 150-scene `val`: **+4.58 overall, +6.95 at night**. Numbers and per-seed
values in `results/baseline.md`.

The previous headline was +5.21. The new number is lower, tighter, and stronger,
and the arithmetic of *why* is the interesting part.

### Checkpoint selection was worth about 0.6 IoU, to one arm only

| | R11/R12 (1 seed) | R17/R18 (3 seeds) | change |
|---|---|---|---|
| control | 40.74 | 40.71 | **-0.03** |
| fusion | 45.95 | 45.29 | **-0.66** |

Three things differ between the two sets: selection split (`val` -> `train_sel`),
budget (28,000 -> 14,000 steps), and training data (700 -> 680 scenes). The last
two are applied identically to both arms and cannot produce a one-sided change.
The first can, and did.

W6 declared this bias and could not price it: checkpoints were kept by best
`val/metrics/mIoU` while validation ran on `val`, the reporting split, so "each
arm is the best of 8 measurements on the set it is reported on ... the bias does
not cleanly cancel in the delta". W6's own convergence table says why it cancels
so badly -- the fusion arm oscillated in a 45.4-46.0 band across its eight
validation points while the control sat flat within 0.18. **Maximising over eight
noisy measurements on the reporting split is worth ~0.6 IoU to a noisy arm and
nothing to a flat one.** The bias was never symmetric, so it was never going to
cancel.

That is the whole reason the selection split was carved out of `train` before
Stage 2a. It was built for a risk that Stage 2a turned out not to have (those
curves were flat too) and it paid for itself here instead, on the runs it was not
designed for.

### Decisions

| Decision | Why | Rejected |
|---|---|---|
| Make +4.58 the headline; keep R11/R12 as superseded rows | Three seeds, non-overlapping distributions, and no checkpoint selected on the reported split. It is the smaller number and the defensible one | Keeping +5.21 because it is larger, or quietly deleting R11/R12 |
| Report `final.ckpt` | Chosen by no metric at all. With selection moved to `train_sel` the `best` checkpoint is also honest, but "no selection anywhere" needs no explanation | Reporting `best`, which would re-open a question this section exists to close |
| Do not pool the new seeds with R11/R12 | They straddle the frozen-BatchNorm fix, so the frozen path behaves differently. Both arms of each set are affected identically, so each set is internally valid; averaging across them would not be | Presenting five runs as a five-seed result |
| Re-run the discriminator and re-render the qualitative figure on the new checkpoints | The README would otherwise quote a headline from one pair of checkpoints and evidence from another. ~15 min of GPU to keep one page internally consistent | Leaving the R12-era shuffle numbers next to an R18 headline |

### What the seeds bought beyond the number

Seed spread at full scale is **±0.02 overall and ±0.12 at night**, against ±0.36
and ±1.35 at mini scale. 90x more data leaves the seed far less to act on, and
the night figure -- the least stable number in this file since W3, and the one
carrying the project's central claim -- is finally tight. The worst fusion seed
beats the best control seed by 4.53 overall and 6.81 at night, so the two
distributions do not merely differ in mean; they do not touch.

The W5 exit criterion and D3's "3 seeds for the final table if budget allows" are
now both met at full scale, for EUR 0.
