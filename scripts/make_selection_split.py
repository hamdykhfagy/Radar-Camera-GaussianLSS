"""Split `train` into a fitting set and a checkpoint-selection set.

Every run in this repo so far selected its checkpoint on `val` -- the split it is
then reported on. Up to W7 that was survivable and stated rather than hidden:
`ModelCheckpoint` monitors val/metrics/mIoU, and the W6 convergence curves are
flat enough (0.18 IoU of spread on the control, a 45.4-46.0 band on fusion) that
"best epoch" and "any epoch" differ by ~0.3 and the honest central values give the
same delta. Selection bias needs a *bumpy* curve to bite.

Stage 2a unfreezes the decoder. Those curves will not be flat -- 5.7M newly
trainable parameters on a 4-epoch schedule is exactly the regime where validation
IoU oscillates -- and the two arms will not peak at the same step, so the bias
stops cancelling in the delta. Fixing it costs one script now and nothing later.

The fix is to hold out 20 scenes from `train`, not from `val`:

    train (700) = train_fit (680) + train_sel (20)

`train_sel` is never fitted and never reported; it exists only for
`ModelCheckpoint` to monitor. `val` stays at its full 150 scenes, so every number
in results/baseline.md, and every published number, remains comparable. Carving
the selection set out of `val` instead would have meant reporting on 130 scenes
and silently breaking comparability with R1-R13 and with the literature -- a
larger cost than the bias it removes.

Selection is stratified by the D3 conditions (rain / night / day-clear), because
a selection set that happened to contain no night scenes would choose checkpoints
blind to the condition that carries this project's headline. Strata smaller than
one scene's worth of quota get one anyway, for the same reason.

Set operations plus one read of scene.json: no devkit, no dataset, no network.

    python scripts/make_selection_split.py            # write the splits
    python scripts/make_selection_split.py --check    # verify, exit non-zero if stale

The generated files are committed, like every other split here, so a run is
reproducible without re-deriving them.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
PACKAGE = REPO / 'GaussianLSS'
sys.path.insert(0, str(PACKAGE))

from GaussianLSS.data import common as data_common  # noqa: E402

SPLITS = Path(data_common.__file__).parent / 'splits' / 'nuscenes'
SCENE_JSON = PACKAGE / 'data' / 'nuscenes' / 'v1.0-trainval' / 'scene.json'

SOURCE = 'train'
FIT = 'train_fit'
SEL = 'train_sel'

# 20 of 700 scenes: ~2.9% of the training data, which the W6 convergence curves
# say costs nothing measurable, and enough scenes (~800 samples) for mIoU to be
# a usable selection signal rather than noise.
N_SELECT = 20

# Fixed so the holdout is identical across seeds and across the two arms. A
# per-run permutation would make "control and fusion were selected on the same
# data" an assumption instead of a property. Same reasoning as RADAR_SHUFFLE_SEED
# in data/data_module.py.
SELECTION_SEED = 4243


def read(name):
    return [line for line in (SPLITS / f'{name}.txt').read_text().split('\n') if line]


def condition(description):
    """The D3 bucketing rule, verbatim from scripts/make_condition_splits.py.

    Kept as a 4-way key rather than that script's 3 buckets: rain and night
    overlap (13 scenes in `train`), and collapsing the overlap would let the
    stratification miss it entirely.
    """
    description = description.lower()
    rain = 'rain' in description          # counts 'after rain'; see DECISIONS.md
    night = 'night' in description
    if rain and night:
        return 'rain+night'
    if rain:
        return 'rain'
    if night:
        return 'night'
    return 'day_clear'


def quotas(sizes, n):
    """Largest-remainder allocation of `n` across strata, with a floor of 1.

    The floor is the point of the stratification: `rain+night` is 13 of 700
    scenes and would round to a quota of zero, which is the one outcome that
    would make the selection set unrepresentative in the direction this project
    cares about.
    """
    total = sum(sizes.values())
    exact = {k: n * v / total for k, v in sizes.items() if v}
    alloc = {k: max(1, int(v)) for k, v in exact.items()}

    # Floors and truncation both perturb the sum; settle it by remainder, taking
    # from the largest strata and giving to the closest-to-rounding-up ones.
    while sum(alloc.values()) > n:
        k = max((k for k in alloc if alloc[k] > 1), key=lambda k: alloc[k])
        alloc[k] -= 1
    while sum(alloc.values()) < n:
        k = max(exact, key=lambda k: exact[k] - alloc[k])
        alloc[k] += 1

    for k, size in sizes.items():
        assert alloc.get(k, 0) <= size, f'stratum {k} has {size} scenes, quota {alloc[k]}'
    return alloc


def select(scenes, descriptions):
    """The `train_sel` scene set: stratified, deterministic, order-independent."""
    strata = {}
    for scene in scenes:
        strata.setdefault(condition(descriptions[scene]), []).append(scene)

    alloc = quotas({k: len(v) for k, v in strata.items()}, N_SELECT)
    rng = np.random.default_rng(SELECTION_SEED)

    chosen = set()
    for name in sorted(strata):                    # sorted: dict order must not matter
        pool = sorted(strata[name])                # ditto for the split file's order
        picked = rng.choice(len(pool), size=alloc[name], replace=False)
        chosen |= {pool[i] for i in picked}

    assert len(chosen) == N_SELECT, f'selected {len(chosen)}, wanted {N_SELECT}'
    return chosen, strata, alloc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true',
                        help='verify the committed files match, do not write')
    parser.add_argument('--scene-json', type=Path, default=SCENE_JSON,
                        help=f'nuScenes scene.json (default: {SCENE_JSON})')
    args = parser.parse_args()

    train = read(SOURCE)
    val = set(read('val'))
    descriptions = {s['name']: s['description']
                    for s in json.loads(args.scene_json.read_text())}

    missing = [s for s in train if s not in descriptions]
    assert not missing, f'{len(missing)} train scenes absent from scene.json: {missing[:5]}'

    chosen, strata, alloc = select(train, descriptions)

    # Original order, so a diff against train.txt shows only removals -- the same
    # convention scripts/make_clean_splits.py uses.
    fit = [s for s in train if s not in chosen]
    sel = [s for s in train if s in chosen]

    # The invariants, asserted rather than trusted. The third is the one that
    # matters: the W3 contamination bug was exactly a split that was assumed
    # disjoint from `val` and was not.
    assert len(fit) + len(sel) == len(train), 'fit + sel does not reconstruct train'
    assert not (set(fit) & set(sel)), 'fit and sel overlap'
    assert not (set(sel) & val), 'selection scenes leak into val'
    assert not (set(fit) & val), 'fitting scenes leak into val'

    print(f'{SOURCE}: {len(train)} scenes -> {FIT} {len(fit)} + {SEL} {len(sel)}\n')
    print(f'  {"stratum":12s} {"train":>6s} {"sel":>4s} {"share":>7s}')
    for name in sorted(strata):
        n_sel = sum(1 for s in sel if condition(descriptions[s]) == name)
        print(f'  {name:12s} {len(strata[name]):6d} {n_sel:4d} '
              f'{100 * len(strata[name]) / len(train):6.1f}%')
    print()

    stale = []
    for name, scenes in ((FIT, fit), (SEL, sel)):
        target = SPLITS / f'{name}.txt'
        content = '\n'.join(scenes) + '\n'
        if args.check:
            if not target.exists() or target.read_text() != content:
                stale.append(target.name)
        else:
            target.write_text(content)

    if args.check:
        if stale:
            print(f'STALE: {", ".join(stale)}. Re-run without --check.')
            return 1
        print('All selection splits match.')
    else:
        print(f'Written to {SPLITS}')
        print(f'  selection scenes: {" ".join(sel)}')

    return 0


if __name__ == '__main__':
    sys.exit(main())
