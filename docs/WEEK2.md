# Week 2 — Radar preprocessing pipeline

A walkthrough of what week 2 built, where each piece lives, and why it is built
that way. This is the file to read to *understand the pipeline*; the numbers it
produced, each with its code SHA and raw log, are in `results/baseline.md`.

Week 2 produces no model code. Everything here is deterministic preprocessing,
which means every bug is findable before training starts — and finding them here
is the entire point, because the same bugs are invisible once a model is
involved.

---

## 1. The contract

Week 2 must produce, for every nuScenes keyframe, a tensor:

| property | value | fixed by |
|---|---|---|
| shape | `(5, 200, 200)` | `bev` block of [config/data/nuscenes.yaml](../GaussianLSS/config/data/nuscenes.yaml) |
| dtype | `float32` | — |
| extent | 100 m × 100 m, ego-centred | `bev.h_meters` / `bev.w_meters` |
| resolution | 0.5 m per cell | `h_meters / h` |
| frame | ego-lidar-**flat** (yaw-only) | matches the GT boxes |
| row axis | `x` forward, decreasing down the image | `get_view_matrix` |
| col axis | `y` left, decreasing rightward | `get_view_matrix` |
| channels | occupancy, RCS, vx_comp, vy_comp, sweep age | D1 in the project plan |
| empty cell | exactly `0` in every channel | no sentinel value |

It must arrive in the batch dict alongside `image` and `vehicle`, aligned with
`vehicle` **including under BEV augmentation**, and enabling it must not perturb
any camera-only tensor.

Everything below is an implementation of this contract, or a check on it.

---

## 2. Concepts you need to follow the code

### 2.1 Radar is extremely sparse

Measured on nuScenes (`scripts/inspect_radar.py`, W1):

| quantity | value |
|---|---|
| raw points per radar per sweep | ~120 |
| after the devkit's default filters | ~50 (42% kept; side radars only 18–29%) |
| per keyframe, 5 radars, 1 sweep | ~250 |
| per keyframe, 5 radars, 5 sweeps | ~1000–1250 |
| occupied cells, 200×200 grid, 1 sweep | ~0.37% |
| occupied cells, 200×200 grid, 5 sweeps | ~0.88–1.25% |
| LIDAR_TOP, for scale | ~34000 points per sweep |

At one sweep the grid is **99.6% empty**. This is why multi-sweep accumulation is
not a refinement but a requirement, and why the encoder in week 3 must be
designed for a nearly-empty input.

### 2.2 Coordinate frames, and why they are the hard part

A radar point starts in its **sensor** frame. To land on the BEV grid it must
reach the frame the GT labels live in. The chain:

```
sensor  --calibrated_sensor-->  ego(then)  --ego_pose-->  global
                                                             |
                              ego(now, yaw-only)  <----------+
```

Two properties make this error-prone:

- **Each of the five radars fires at a different time.** Their keyframe
  timestamps span **48.7 ms on average** (max 73.3 ms), during which the ego
  moves a mean of 0.165 m and up to **0.698 m**. If each radar accumulates into
  *its own* ego pose, the five sensors end up in five slightly different frames.
- **The GT is in a *flat* frame.** [nuscenes_dataset.py](../GaussianLSS/GaussianLSS/data/nuscenes_dataset.py)
  builds boxes with `get_pose(egolidar, flat=True)`, which zeroes pitch and roll.
  Radar must do the same or the two disagree whenever the car is not level.

Both were bugs in the first implementation. Both are fixed; see §3.1.

### 2.3 Ego-motion compensation ≠ object-motion compensation

Accumulating five sweeps means transforming five *past* ego poses into the
keyframe's. This removes the **ego's** motion, so static world structure
(barriers, walls, parked cars) stacks up crisply.

It does **not** remove other objects' motion, so a moving vehicle smears into a
short trail across the accumulated sweeps. That is not a bug — the trail's
direction and length encode the object's velocity, complementing the velocity
channels. Expect it in the overlays.

### 2.4 `vx_comp` / `vy_comp`, not `vx` / `vy`

nuScenes ships both raw and ego-motion-compensated radial velocities. We use the
compensated pair. Using the raw ones is the classic silent error: everything
runs, and the velocity channels encode *your own driving* rather than the
world's.

Supporting evidence beyond the naming: the raw fields are heavily quantised (54
and 9 unique values per keyframe, vs 241 for the compensated ones).

Velocity is also **radial only** — a single return measures the component along
the sensor's line of sight, so cross-traffic reads as near-stationary. 90% of
returns are under 0.5 m/s. Occupancy and RCS carry the signal there, not
velocity.

### 2.5 BEV augmentation moves the world, and radar has to move with it

`bev_aug_conf: [30., 20., 0., 20., 0., 0.]` draws, **per training sample**, a
random ego-frame jitter of ±30 m in x, ±20 m in y and ±20° of yaw. It is applied
forward to the camera extrinsics and inversely to the GT boxes, so both describe
the same fictional viewpoint. Validation always draws identity.

Radar is cached in the ego frame, so it is in the category of data that must
move. 30 m is nearly a third of the grid, and the offset differs every sample —
unaugmented radar against augmented GT gives the network nothing consistent to
learn, so its optimal strategy is to ignore the radar channels entirely. The
symptom would be "radar didn't help" after a full rented-GPU run.

### 2.6 Why the grid convention is the most expensive bug available

A transposed or flipped radar map trains happily and shows no error. The loss
decreases, the run completes, and the IoU is merely disappointing. Everything in
§5 exists because of this.

---

## 3. The pipeline, stage by stage

### 3.1 Accumulation — [scripts/radar_accumulate.py](../scripts/radar_accumulate.py)

| function | line | what it does |
|---|---|---|
| `sweep_to_ego` | 30 | the 4×4 sensor → ego-lidar-flat transform for one sweep |
| `load_sweep` | 70 | reads one `.pcd`, setting the filter mode explicitly |
| `accumulate_channel` | 87 | walks one radar back `nsweeps` via `sample_data['prev']` |
| `accumulate_sample` | 125 | all five radars, concatenated once |

**Why we do not use the devkit's `from_file_multisweep`.** It returns points in
`ref_chan`'s *sensor* frame rather than the ego frame, and it never rotates the
velocity channels — so velocities from different radars would not share a frame.
Both are silent errors. Reimplementing was the cheaper path, and it is what
surfaced the two frame bugs below.

Three things the code does that are easy to miss:

1. **One reference pose for all five radars**, taken from `LIDAR_TOP`
   ([line 104](../scripts/radar_accumulate.py#L104)). Previously each channel
   used its own, putting the five sensors in five frames.
2. **Yaw-only reference rotation** ([lines 60–65](../scripts/radar_accumulate.py#L60-L65)),
   matching `get_pose(flat=True)`. Measured impact on nuScenes: **none**. Radar
   `z` is identically 0, so a pitch θ changes in-plane range only by
   `x(1 − cos θ)` — 0.16 m at 50 m for the worst observed 4.59° pitch, under a
   third of a cell. Kept because agreeing with the GT frame by construction is
   free; recorded honestly as immaterial rather than claimed as an improvement.
3. **Velocities rotated by the transform's 3×3 block**
   ([line 113](../scripts/radar_accumulate.py#L113)) — they are vectors, not
   points.

Each point is tagged with its lag in seconds. Lag can be slightly negative
(≈ −0.03 s) because the radar keyframe fires just after the `LIDAR_TOP`
timestamp it is measured against.

### 3.2 Rasterization — [GaussianLSS/data/radar.py](../GaussianLSS/GaussianLSS/data/radar.py)

`rasterize` ([line 40](../GaussianLSS/GaussianLSS/data/radar.py#L40)) scatters
ego-frame points into `(5, H, W)`.

Aggregation when several returns share a cell:

| channel | rule | why |
|---|---|---|
| 0 occupancy | **count** | a cell hit by 5 sweeps is more trustworthy than one hit once; binary discards that |
| 1 RCS | **max** | the strongest reflector in the cell is the informative one |
| 2–3 velocity | **mean** | averaging noise across returns of the same object |
| 4 lag | **min** | the age of the freshest evidence |

Cell indexing is
`row = (x_max − x)/res`, `col = (y_max − y)/res`, chosen to match
`get_view_matrix` in [common.py](../GaussianLSS/GaussianLSS/data/common.py)
and the `draw_polygon(pts[1], pts[0])` call that renders the GT masks. Both axes
decrease with the metric coordinate: **x forward is up the image, y left is
left**.

Empty cells hold `0` in every channel. No sentinel is needed because channel 0
disambiguates "empty" from "present with value 0" — a property everything
downstream depends on, including normalization.

`rasterize` takes a **layout** (`DEVKIT` for the devkit's 18-row array, `CACHE`
for the 5-row cached form) rather than having two implementations. Two
rasterizers would be free to disagree about which axis is which.

This module lives in the **package**, not in `scripts/`, because the dataloader
imports it at training time — and on the rented box in week 5 the package is
installed while `scripts/` may not be on the path.

### 3.3 Precompute cache — [scripts/precompute_radar.py](../scripts/precompute_radar.py)

Accumulation is ~25 `.pcd` reads plus as many devkit lookups per keyframe, far
too slow to repeat in a dataloader worker every epoch. It runs once, offline.

```
<labels_dir>/<scene>/radar_<token>.npz    points (5, N) float32, times (N,)
<labels_dir>/radar_manifest.json          the params every file was built with
```

**Points are cached, not the rasterized grid.** The grid is a lossy projection:
caching it would force a full re-dump for each week-4 ablation (1 vs 5–7 sweeps,
velocity on/off), and would make BEV augmentation impossible, since a 20°
rotation cannot be correctly applied to an already-binned occupancy map.

Two implementation details worth knowing:

- **`RecordShim`** ([line 46](../scripts/precompute_radar.py#L46)). A full
  `NuScenes` instance is **8.2 GB resident** for trainval, so one per worker
  would need 66 GB at 8 workers on a 31 GB machine. Workers instead receive only
  the `sample_data` / `ego_pose` / `calibrated_sensor` records one scene reaches,
  built in the parent by `build_scene_index`
  ([line 64](../scripts/precompute_radar.py#L64)). `accumulate_sample` runs
  against the shim unchanged, so there is still one accumulation path. Measured
  true usage at 8 workers: **8.0 GB total** (PSS).
- **Failure isolation.** A scene that raises is reported at the end rather than
  killing an hours-long run, and the manifest records `failed_scenes` and
  `complete` so a partial cache is never mistaken for a finished one. Re-running
  retries only what failed.

The manifest records `nsweeps` and the git SHA. Building with a different
`nsweeps` into the same directory is **refused**, because a mixed cache is
silently wrong rather than broken.

**Built:** trainval, 850 scenes, **34149 keyframes, 0 failures, 582 MB, 5215 s**
at 8 workers. The job is I/O-bound on the external sweeps drive, not CPU-bound —
the mini run used 10 s of CPU across 97 s of wall clock.

### 3.4 Dataloader integration — [GaussianLSS/data/transforms.py](../GaussianLSS/GaussianLSS/data/transforms.py)

| piece | line | role |
|---|---|---|
| `radar` config block | [nuscenes.yaml:24](../GaussianLSS/config/data/nuscenes.yaml#L24) | `enabled` / `nsweeps` / `normalize` |
| `_init_radar` | [154](../GaussianLSS/GaussianLSS/data/transforms.py#L154) | validates the cache, sizes the grid |
| `get_radar` | [399](../GaussianLSS/GaussianLSS/data/transforms.py#L399) | load → augment → rasterize → normalize |
| call site | [464](../GaussianLSS/GaussianLSS/data/transforms.py#L464) | inside `if self.bev:`, after `bev_augm` is drawn |

**The config block lives under `data:`**, not at the top level, because
`common.py` forwards only `cfg.data` into the transform. A top-level block would
silently never arrive and radar would stay off regardless of what the config
said.

**`_init_radar` fails at construction**, not on the first batch: it raises if the
manifest is missing, incomplete, or built with a different `nsweeps`. It then
derives bounds and resolution from the `bev` config via `bounds_from_bev_config`,
refusing a non-centred grid or non-square cells.

**`get_radar` applies `bev_augm` to the points before binning**, in two parts:

- positions go through `_prepare_augmented_boxes`
  ([line 279](../GaussianLSS/GaussianLSS/data/transforms.py#L279)) — the *same
  helper the GT boxes use*, including its `[-1, -1, 1]` translation flip and
  translate-then-rotate order. Re-deriving that is a coin flip;
- velocities are rotated by the 3×3 block alone, since a free vector takes no
  translation. The GT path offers no template for this because a box corner has
  no direction.

`enabled: False` by default, so the camera-only baseline is bit-identical and
"the only difference is radar" is literally true.

### 3.5 Normalization — `normalize` in [radar.py:125](../GaussianLSS/GaussianLSS/data/radar.py#L125)

Measured over 1500 cached trainval keyframes, occupied cells only:

| channel | median | p99 | max | std |
|---|---|---|---|---|
| count | 1 | 6 | 16 | 1.11 |
| rcs (dBsm) | 5.0 | 27.5 | 52.0 | 7.27 |
| vx (m/s) | −0.02 | 7.9 | 22.8 | 1.64 |
| vy (m/s) | 0.00 | 1.8 | 20.5 | 0.57 |
| lag (s) | 0.11 | 0.34 | 0.49 | 0.11 |

Raw, the per-channel std spans **62×**, so RCS would dominate the first conv's
activations and lag would contribute almost nothing.

The scheme is **scaling only — deliberately no mean subtraction.** 99% of the
grid is empty and holds 0; subtracting a mean would give every empty cell a
constant non-zero value the encoder must learn to ignore, and would destroy
"0 means no return".

| channel | transform | why |
|---|---|---|
| count | `log1p(x) / 2` | evidence-like and long-tailed: 1→2 returns says more than 15→16 |
| rcs | `x / 20` | round number near the p99 of 27.5 |
| vx, vy | `x / 10` | shared scale, so the velocity *vector* is not distorted |
| lag | `x / (nsweeps × 0.1 s)` | scales with history length, so the week-4 sweeps ablation arms stay comparable in channel statistics |

Result: per-channel std **0.100–0.353**, a 3.5× spread.

---

## 4. What the model receives

```python
batch['image']    # (B, 6, 3, 224, 480)   six cameras
batch['radar']    # (B, 5, 200, 200)      this week's output
batch['vehicle']  # (B, 1, 200, 200)      GT, same grid
```

`radar` channels, after normalization: `[occupancy, rcs, vx_comp, vy_comp, lag]`.

---

## 5. How it is verified

The pipeline is deterministic, so every claim below is a measurement, not an
opinion. Run everything with:

```bash
python scripts/check_radar_loader.py           # 12 checks, exits non-zero on failure
```

### 5.1 Grid convention — [scripts/test_radar_grid.py](../scripts/test_radar_grid.py)

Deterministic, needs no nuScenes, runs in milliseconds, run first.

| check | line | what it pins down |
|---|---|---|
| `convention` | [72](../scripts/test_radar_grid.py#L72) | 9 probes must land on the cell **`get_view_matrix` would give** |
| `known` | [88](../scripts/test_radar_grid.py#L88) | expected indices derived independently from the physical convention |
| `aggregate` | [125](../scripts/test_radar_grid.py#L125) | count / max / mean / mean / min on four points sharing a cell |
| `bounds` | [148](../scripts/test_radar_grid.py#L148) | out-of-grid points dropped, interval half-open `[min, max)` |
| `normalize` | [163](../scripts/test_radar_grid.py#L163) | empty cells stay 0; signs and finiteness preserved |

`convention` compares the rasterizer against the *model's* grid rather than
against arithmetic derived by hand — so it fails if either side drifts. `known`
exists because two conventions drifting the same wrong way would still satisfy a
comparison between them.

**Mutation-tested.** Each classic bug was injected and confirmed caught:

| injected bug | caught by |
|---|---|
| x/y transposed | `convention`, `known` |
| rows flipped (forward↔backward) | `convention`, `known` |
| cols flipped (left↔right) | `convention`, `known` |
| resolution 0.5 → 1.0 | `convention`, `known` |
| RCS aggregation changed | `aggregate` |

Probe coordinates are fractions of the extent, and the grid is read from the
config, so the suite passes unmodified on a 128×128 / 64 m grid too.

### 5.2 Alignment against null baselines

A bare hit rate proves nothing: vehicles cover only ~2% of the grid, so anything
scores above zero. Every number is reported against nulls that share the radar's
range distribution — `rot180` (points rotated 180° about the ego) and `shuffle`
(uniform random cells, matched count).

**[scripts/check_radar_alignment.py](../scripts/check_radar_alignment.py)**, on
raw accumulated points, 20 keyframes of trainval:

| | inside GT | within 2 m |
|---|---|---|
| radar | **14.5%** | 22.2% |
| rot180 | 2.6% | 11.6% |
| shuffle | 1.8% | 6.8% |

Through the dataloader, per occupied cell, mini train:

| condition | inside GT | null |
|---|---|---|
| `augment_bev=False` | 15.5% | 1.8% |
| `augment_bev=True` | 14.6% | 1.7% |
| `augment_bev=True`, **radar not augmented** | **2.1%** | 1.8% |

The third row is the §2.5 bug, reproduced deliberately. It collapses to chance —
which is what makes the second row evidence rather than a hopeful number. A check
that cannot fail proves nothing, so this negative control ships as part of the
suite.

**Do not read 14.5% as an error rate.** Most radar returns come from barriers,
walls, poles and parked infrastructure rather than annotated vehicles, which is
why the median distance to a *vehicle* is 12.2 m. This is the sparsity-and-clutter
fact to quote when the fusion gain turns out small: the branch is being asked to
find vehicles in a signal that is mostly not vehicles.

### 5.3 Velocity rotation

Checked separately with a pure 30° yaw over 958 moving returns: mean velocity
direction rotates by **exactly 30.00°** relative to a positions-only control
(−27.27° vs +2.73°; the shared bias is common-mode, from returns entering and
leaving the grid under rotation, and cancels).

### 5.4 Invariants

- **Baseline untouched:** with radar enabled, every camera-only tensor is
  bit-identical and exactly one key is added.
- **Zeros preserved:** 3.18 M empty cells checked, **0** non-zero values in any
  channel after normalization; 99.29% of the grid still exactly zero.
- **Round-trip:** cached points rasterize identically to the live devkit path —
  occupancy bit-identical, all channels within 2.4e-7 (float32 rounding).

### 5.5 Overlays — [scripts/plot_radar_loader.py](../scripts/plot_radar_loader.py)

`results/figures/radar_loader_overlay.png` — 20 **augmented** training samples
straight from the dataloader, each titled with its jitter magnitude. The W1
overlay drew raw devkit returns; this draws what the model is actually fed,
because the augmented sample is the case that breaks silently and the
un-augmented one always looked fine.

Radar and GT still agree at 25–30 m of ego-frame translation. The long linear
runs of returns along walls and barriers, with vehicle clusters among them, are
what §5.2's percentages look like.

---

## 6. Upstream bugs fixed along the way

Five pre-existing defects in the inherited GaussianLSS dataloader, none
radar-related. They surfaced because the radar work needed loader configurations
the original author never used.

| where | bug |
|---|---|
| `data_module.py` | `num_workers=0` *set* `prefetch_factor=2`; torch rejects that pair, so single-process loading could not run |
| `transforms.py::get_cameras` | read `sample.cam_ids`, absent from every generated label JSON |
| `transforms.py::get_cameras` | returned no `extrinsics` when `split_intrin_extrin=False`, yet `__call__` immediately uses them |
| `transforms.py::__call__` | `bev_augm` fallback was float64 `np.eye(4)` while the augmenter returns float32 |
| `nuscenes_dataset_generated.py` | `training = (split == 'train')`, so any custom split ran **unaugmented** |

The middle three are one path: `augment_img=False` failed at three successive
points. Only the augmented path was ever exercised upstream.

The last one matters for week 3: the overfit test trains on a 10-sample subset,
and under the old rule that subset would have trained unaugmented — passing more
easily than it should, on exactly the test that must not lie. Augmentation is now
keyed on **stage**, not on what a split is called.

None of these change the augmented training path, so the W1 baseline numbers
stand.

---

## 7. Reproducing

```bash
# 0. sweeps live in a loop-mounted image on an external drive
udisksctl mount -b /dev/sdb1
bash /home/hamdy/nuscenes_setup/mount_sweeps.sh

# 1. build the cache (resumable; skips what exists)
python scripts/precompute_radar.py --version v1.0-trainval --workers 8

# 2. verify — 12 checks, non-zero exit on failure
python scripts/check_radar_loader.py

# 3. figures
python scripts/plot_radar_loader.py --samples 20
```

Enable radar in a run with `data.radar.enabled=True`.

Only `samples/RADAR_*` (keyframes) are local, so `nsweeps=1` works without the
mount and `nsweeps>1` does not — which makes a missing mount look like a sweeps
bug rather than a mount problem.

---

## 8. Known limitations

- **`z` is identically 0.** Radar reports no elevation, so the rasterization is
  genuinely 2D and all height reasoning comes from the camera branch.
- **Velocity is radial only.** Cross-traffic reads as near-stationary.
- **Position accuracy is metre-scale.** `x_rms`/`y_rms` are uncertainty *class
  indices* (19–24 observed), not metres, and must not be fed as continuous
  values.
- **~40% of returns fall outside the 50 m grid** and are dropped. Points are
  cached unclipped, so widening the extent needs no re-dump.
- **Default devkit filters, untested alternatives.** They keep ~42% of points.
  Loosening `dynprop` is a legitimate week-4 ablation axis; `accumulate_sample`
  already takes `filtered=`.
- **One seed, mini-scale evidence.** Everything above is preprocessing
  correctness, not a model result.

---

## 9. Exit criteria

> **Done when:** the dataloader yields aligned (camera, radar-BEV, GT) tensors
> and the overlays look right.

Met. `radar` arrives as `(B, 5, 200, 200)` beside `image` and `vehicle`, aligned
under augmentation, with the camera-only path bit-identical when radar is off.

Week 3 needs no further preprocessing work: radar encoder, concat fusion, 1×1
conv, then the overfit test.
