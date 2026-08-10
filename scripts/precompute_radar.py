"""W2 step 3: dump accumulated radar points to disk, one file per keyframe.

Accumulating five radars over five sweeps means ~25 .pcd reads and as many
devkit record lookups per keyframe -- far too slow to repeat inside a dataloader
worker every epoch. Do it once here.

**Points are cached, not the rasterized grid.** The grid is a lossy projection:
caching it would force a full re-dump for each W4 ablation (1 vs 5-7 sweeps,
velocity on/off), and would make BEV augmentation impossible, since augmentation
has to move the points *before* they are binned. Points keep both open.

Output, beside the existing gt_box_<token>.npz labels:

    <labels_dir>/<scene>/radar_<token>.npz    points (5, N) float32, times (N,)
    <labels_dir>/radar_manifest.json          the params every file was built with

Rows of `points` follow radar_accumulate.CACHE, not the devkit's 18-row layout.
Pass layout=CACHE when rasterizing them.

    python scripts/precompute_radar.py --version v1.0-mini
    python scripts/precompute_radar.py --version v1.0-trainval --workers 8

Needs the sweeps image mounted when nsweeps > 1; see DECISIONS.md.
"""
import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from nuscenes.nuscenes import NuScenes

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))

from radar_accumulate import CACHE_ROWS, accumulate_sample  # noqa: E402

MANIFEST = 'radar_manifest.json'

# One NuScenes per worker process. Loading trainval costs ~30 s, so it must not
# happen per scene.
_NUSC = None


def _worker_init(version, dataroot):
    global _NUSC
    _NUSC = NuScenes(version=version, dataroot=dataroot, verbose=False)


def dump_scene(scene_token, labels_dir, nsweeps, overwrite):
    """Write every keyframe of one scene. Returns (written, skipped, points)."""
    nusc = _NUSC
    scene = nusc.get('scene', scene_token)
    scene_dir = Path(labels_dir) / scene['name']
    scene_dir.mkdir(parents=True, exist_ok=True)

    written = skipped = total_points = 0
    sample_token = scene['first_sample_token']
    while sample_token:
        sample = nusc.get('sample', sample_token)
        out = scene_dir / f'radar_{sample_token}.npz'
        if out.exists() and not overwrite:
            skipped += 1
        else:
            points, times = accumulate_sample(nusc, sample, nsweeps=nsweeps)
            # float32 halves the file and is well past radar's real precision,
            # which is metre-scale (see DECISIONS.md).
            np.savez_compressed(
                out,
                points=points[CACHE_ROWS].astype(np.float32),
                times=times.astype(np.float32),
            )
            written += 1
            total_points += points.shape[1]
        sample_token = sample['next']

    return scene['name'], written, skipped, total_points


def git_sha():
    """Provenance: which code produced this cache."""
    try:
        return subprocess.check_output(
            ['git', 'rev-parse', '--short', 'HEAD'], cwd=REPO, text=True).strip()
    except Exception:
        return 'unknown'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--version', default='v1.0-mini')
    parser.add_argument('--dataroot', default=str(REPO / 'GaussianLSS/data/nuscenes'))
    parser.add_argument('--labels-dir', default=str(REPO / 'GaussianLSS/data/nuscenes/labels'))
    parser.add_argument('--nsweeps', type=int, default=5)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--overwrite', action='store_true',
                        help='rebuild files that already exist')
    parser.add_argument('--limit', type=int, default=None,
                        help='process only the first N scenes (smoke test)')
    args = parser.parse_args()

    labels_dir = Path(args.labels_dir)
    labels_dir.mkdir(parents=True, exist_ok=True)

    # A cache built with different nsweeps is silently wrong rather than broken,
    # so refuse to mix rather than leaving it for step 4 to notice.
    manifest_path = labels_dir / MANIFEST
    if manifest_path.exists() and not args.overwrite:
        old = json.loads(manifest_path.read_text())
        if old.get('nsweeps') != args.nsweeps:
            parser.error(
                f'existing cache was built with nsweeps={old.get("nsweeps")}, '
                f'you asked for {args.nsweeps}. Re-run with --overwrite to rebuild.')

    nusc = NuScenes(version=args.version, dataroot=args.dataroot, verbose=False)
    scene_tokens = [s['token'] for s in nusc.scene]
    if args.limit:
        scene_tokens = scene_tokens[:args.limit]
    del nusc   # workers load their own; keep one copy per process, not two

    print(f'{args.version} | {len(scene_tokens)} scenes | nsweeps={args.nsweeps} | '
          f'workers={args.workers} | -> {labels_dir}')

    fn = partial(dump_scene, labels_dir=str(labels_dir),
                 nsweeps=args.nsweeps, overwrite=args.overwrite)
    started = datetime.now(timezone.utc)

    totals = [0, 0, 0]
    with Pool(args.workers, initializer=_worker_init,
              initargs=(args.version, args.dataroot)) as pool:
        for i, (name, written, skipped, points) in enumerate(pool.imap_unordered(fn, scene_tokens), 1):
            for j, v in enumerate((written, skipped, points)):
                totals[j] += v
            print(f'[{i:>4}/{len(scene_tokens)}] {name:<12} '
                  f'{written:>3} written {skipped:>3} skipped', flush=True)

    written, skipped, points = totals
    elapsed = (datetime.now(timezone.utc) - started).total_seconds()
    size = sum(f.stat().st_size for f in labels_dir.glob('*/radar_*.npz'))

    manifest_path.write_text(json.dumps({
        'version': args.version,
        'nsweeps': args.nsweeps,
        'layout': 'CACHE',           # radar_accumulate.CACHE row order
        'rows': ['x', 'y', 'rcs', 'vx_comp', 'vy_comp'],
        'frame': 'ego-lidar-flat',
        'filtered': True,
        'scenes': len(scene_tokens),
        'keyframes': written + skipped,
        'git_sha': git_sha(),
        'built_utc': started.isoformat(timespec='seconds'),
    }, indent=2) + '\n')

    print(f'\n{written} written, {skipped} skipped in {elapsed:.0f}s | '
          f'{points / max(written, 1):.0f} points/keyframe | '
          f'{size / 1e6:.0f} MB on disk')
    print(f'manifest: {manifest_path}')


if __name__ == '__main__':
    main()
