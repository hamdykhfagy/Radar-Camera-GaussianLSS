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
import traceback
from datetime import datetime, timezone
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from nuscenes.nuscenes import NuScenes

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))

from radar_accumulate import CACHE_ROWS, RADARS, accumulate_sample  # noqa: E402

MANIFEST = 'radar_manifest.json'


class RecordShim:
    """The three record tables accumulate_sample actually reads, and nothing else.

    A full NuScenes instance is 8.2 GB resident for trainval, so handing one to
    every worker is not an option on a 31 GB box. Workers get this instead: the
    records reachable from one scene, a few MB. accumulate_sample runs against it
    unchanged, so there is no second accumulation path to drift from the verified
    one.
    """

    def __init__(self, dataroot, tables):
        self.dataroot = dataroot
        self.tables = tables

    def get(self, table, token):
        return self.tables[table][token]


def build_scene_index(nusc, scene_token, nsweeps):
    """Collect every record one scene's accumulation will touch.

    Pure record lookups, no file I/O -- this is the cheap half of the work, and
    doing it in the parent is what keeps the workers small.
    """
    tables = {'sample_data': {}, 'ego_pose': {}, 'calibrated_sensor': {}}

    def take(sd_token):
        sd = nusc.get('sample_data', sd_token)
        tables['sample_data'][sd_token] = sd
        tables['ego_pose'][sd['ego_pose_token']] = nusc.get('ego_pose', sd['ego_pose_token'])
        cs = sd['calibrated_sensor_token']
        tables['calibrated_sensor'][cs] = nusc.get('calibrated_sensor', cs)
        return sd

    scene = nusc.get('scene', scene_token)
    samples = []
    sample_token = scene['first_sample_token']
    while sample_token:
        sample = nusc.get('sample', sample_token)
        samples.append(sample)
        take(sample['data']['LIDAR_TOP'])      # the reference ego pose
        for channel in RADARS:
            sd_token = sample['data'][channel]
            for _ in range(nsweeps):
                sd = take(sd_token)
                if sd['prev'] == '':
                    break
                sd_token = sd['prev']
        sample_token = sample['next']

    return scene['name'], samples, tables


def dump_scene(task, labels_dir, dataroot, nsweeps, overwrite):
    """Write every keyframe of one scene. Returns (name, written, skipped, points, error)."""
    scene_name, samples, tables = task
    try:
        return _dump_scene(scene_name, samples, tables, labels_dir, dataroot, nsweeps, overwrite)
    except Exception:
        # One unreadable .pcd must not kill an hours-long trainval dump; the
        # scene is reported at the end and --overwrite is not needed to retry,
        # since nothing was written for it.
        return scene_name, 0, 0, 0, traceback.format_exc(limit=3)


def _dump_scene(scene_name, samples, tables, labels_dir, dataroot, nsweeps, overwrite):
    nusc = RecordShim(dataroot, tables)
    scene_dir = Path(labels_dir) / scene_name
    scene_dir.mkdir(parents=True, exist_ok=True)

    written = skipped = total_points = 0
    for sample in samples:
        out = scene_dir / f'radar_{sample["token"]}.npz'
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

    return scene_name, written, skipped, total_points, None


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

    print(f'{args.version} | {len(scene_tokens)} scenes | nsweeps={args.nsweeps} | '
          f'workers={args.workers} | -> {labels_dir}', flush=True)

    fn = partial(dump_scene, labels_dir=str(labels_dir), dataroot=args.dataroot,
                 nsweeps=args.nsweeps, overwrite=args.overwrite)
    started = datetime.now(timezone.utc)

    totals = [0, 0, 0]
    failures = []
    done = 0
    # Scene indexes are built in the parent, a chunk at a time: Pool.imap drains
    # its whole input eagerly, so feeding it a generator would build all 850
    # indexes up front and undo the memory saving.
    chunk_size = max(args.workers * 2, 1)
    with Pool(args.workers) as pool:
        for start in range(0, len(scene_tokens), chunk_size):
            tasks = [build_scene_index(nusc, t, args.nsweeps)
                     for t in scene_tokens[start:start + chunk_size]]
            for name, written, skipped, points, error in pool.imap_unordered(fn, tasks):
                done += 1
                if error:
                    failures.append((name, error))
                    print(f'[{done:>4}/{len(scene_tokens)}] {name:<12} FAILED', flush=True)
                    continue
                for j, v in enumerate((written, skipped, points)):
                    totals[j] += v
                print(f'[{done:>4}/{len(scene_tokens)}] {name:<12} '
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
        # Named so a partial cache is never mistaken for a complete one. Re-run
        # the same command to retry: finished scenes skip, failed ones had
        # nothing written.
        'failed_scenes': [name for name, _ in failures],
        'complete': not failures,
    }, indent=2) + '\n')

    print(f'\n{written} written, {skipped} skipped in {elapsed:.0f}s | '
          f'{points / max(written, 1):.0f} points/keyframe | '
          f'{size / 1e6:.0f} MB on disk')
    print(f'manifest: {manifest_path}')

    if failures:
        print(f'\n{len(failures)} scene(s) FAILED -- re-run the same command to retry:')
        for name, error in failures:
            print(f'\n--- {name} ---\n{error}')
        sys.exit(1)


if __name__ == '__main__':
    main()
