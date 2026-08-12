"""Explode a split into one split file per scene, for a per-scene IoU breakdown.

A condition bucket can be small enough that one or two scenes carry its whole
delta -- `val_night` is 15 scenes, and the W3 result leans on it. A bucket-level
number cannot distinguish "radar helps at night" from "radar helps in one
particular night scene", and the second would not survive the full-scale runs.

Rather than adding a per-scene metric to the eval path, this writes one
single-scene split file per scene so the existing harness can measure each one:

    python scripts/make_scene_splits.py val_night
    SPLITS="$(python scripts/make_scene_splits.py val_night --list)" \
        scripts/eval_conditions.sh <ckpt> <experiment>
    python scripts/make_scene_splits.py val_night --remove

The generated files are ephemeral -- 15 single-line splits are noise in a
directory whose other contents are protocol -- so `--remove` deletes them and
they are not committed. The script is committed; regenerate whenever needed.
"""
import argparse
import sys
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent.parent / 'GaussianLSS'
sys.path.insert(0, str(PACKAGE))

from GaussianLSS.data import common as data_common  # noqa: E402

SPLITS = Path(data_common.__file__).parent / 'splits' / 'nuscenes'

# Marks a file as generated, so --remove cannot delete a real protocol split.
PREFIX = 'scenesplit_'


def scenes(split):
    return [line for line in (SPLITS / f'{split}.txt').read_text().split('\n') if line]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('split', help='split to explode, e.g. val_night')
    parser.add_argument('--list', action='store_true',
                        help='print the generated split names, space-separated, and exit')
    parser.add_argument('--remove', action='store_true',
                        help='delete the generated files')
    args = parser.parse_args()

    names = [f'{PREFIX}{scene.replace("-", "_")}' for scene in scenes(args.split)]

    if args.list:
        print(' '.join(names))
        return 0

    if args.remove:
        for name in names:
            (SPLITS / f'{name}.txt').unlink(missing_ok=True)
        print(f'removed {len(names)} generated splits')
        return 0

    for scene, name in zip(scenes(args.split), names):
        (SPLITS / f'{name}.txt').write_text(f'{scene}\n')
    print(f'wrote {len(names)} single-scene splits from {args.split} to {SPLITS}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
