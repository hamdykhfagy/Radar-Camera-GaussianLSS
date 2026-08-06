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
