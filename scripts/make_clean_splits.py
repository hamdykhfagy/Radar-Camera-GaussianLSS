"""Derive contamination-free val splits by removing the nuScenes-mini scenes.

nuScenes' mini splits are subsets of the full ones: `mini_train` scenes come from
`train` *and* `val`, and `mini_val` is a subset of `val`. Concretely, in this
release:

    mini_val   ∩ val = scene-0103, scene-0916
    mini_train ∩ val = scene-0553, scene-0796

So any model trained on nuScenes-mini (W3/W4 development, per D5) has seen four
scenes that the reported `val` split evaluates on -- two in training, two through
checkpoint selection. It is ~2.7% of the split and it affects a fusion model and
its control identically, so it barely moves a delta; but "trained on 2 of the 150
evaluated scenes" is not a footnote a reader should have to discover themselves.

This writes `*_clean` variants with those scenes removed, so mini-trained models
can be reported on data they have never seen. Full-scale models trained on the
real `train` split (W5/W6) are unaffected and should keep using the original
splits -- there is nothing to remove for them.

Set operations only: no devkit, no dataset, no network. Runs in milliseconds.

    python scripts/make_clean_splits.py            # write the splits
    python scripts/make_clean_splits.py --check    # verify, exit non-zero if stale

The generated files are committed, the same as every other split here, so an
evaluation is reproducible without re-deriving them.
"""
import argparse
import sys
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent.parent / 'GaussianLSS'
sys.path.insert(0, str(PACKAGE))

from GaussianLSS.data import common as data_common  # noqa: E402

SPLITS = Path(data_common.__file__).parent / 'splits' / 'nuscenes'

# Splits a mini-trained model must not be evaluated on unfiltered. Order matters
# only for the report; the overall split leads.
TO_CLEAN = ['val', 'val_rain', 'val_night', 'val_day_clear']

# Everything a nuScenes-mini run touches: mini_train is what it fits, mini_val is
# what selects its checkpoint. Both leak, in different ways, and both are removed.
CONTAMINATING = ['mini_train', 'mini_val']

SUFFIX = '_clean'


def read(name):
    return [line for line in (SPLITS / f'{name}.txt').read_text().split('\n') if line]


def contaminated():
    scenes = set()
    for name in CONTAMINATING:
        scenes |= set(read(name))
    return scenes


def clean(name, exclude):
    """Original order, minus the excluded scenes. Order is preserved so a diff
    against the source split shows only removals."""
    return [scene for scene in read(name) if scene not in exclude]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true',
                        help='verify the committed files match, do not write')
    args = parser.parse_args()

    exclude = contaminated()
    print(f'nuScenes-mini scenes ({len(exclude)}): {" ".join(sorted(exclude))}\n')

    stale = []
    for name in TO_CLEAN:
        original = read(name)
        kept = clean(name, exclude)
        removed = [s for s in original if s not in kept]
        target = SPLITS / f'{name}{SUFFIX}.txt'
        content = '\n'.join(kept) + '\n'

        note = f'removed {" ".join(removed)}' if removed else 'unchanged (no mini scenes)'
        print(f'  {name + SUFFIX:22s} {len(kept):3d} scenes  ({len(original)} - {len(removed)})  {note}')

        if args.check:
            if not target.exists() or target.read_text() != content:
                stale.append(target.name)
        else:
            target.write_text(content)

    if args.check:
        if stale:
            print(f'\nSTALE: {", ".join(stale)}. Re-run without --check.')
            return 1
        print('\nAll clean splits match.')
    else:
        print(f'\nWritten to {SPLITS}')

    return 0


if __name__ == '__main__':
    sys.exit(main())
