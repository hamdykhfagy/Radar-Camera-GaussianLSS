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
