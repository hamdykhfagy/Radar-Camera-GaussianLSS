#!/usr/bin/env python
"""Explore raw nuScenes radar sweeps (W1): how many points, what the channels
mean, how much the devkit's default filters throw away.

The numbers this prints drive the W2 accumulation design -- if a single sweep
carries ~60 usable points, multi-sweep accumulation is not optional.

    python scripts/inspect_radar.py --n 5
    python scripts/inspect_radar.py --version v1.0-trainval --n 20
"""
import argparse
import os.path as osp

import numpy as np
from nuscenes.nuscenes import NuScenes
from nuscenes.utils.data_classes import RadarPointCloud

RADARS = [
    'RADAR_FRONT',
    'RADAR_FRONT_LEFT',
    'RADAR_FRONT_RIGHT',
    'RADAR_BACK_LEFT',
    'RADAR_BACK_RIGHT',
]

# The 18 channels of a nuScenes radar .pcd, in file order. Kept here rather than
# read from RadarPointCloud so the meanings stay next to the numbers.
CHANNELS = [
    ('x',                'position, sensor frame, metres'),
    ('y',                'position, sensor frame, metres'),
    ('z',                'always 0 -- radar gives no elevation'),
    ('dyn_prop',         '0-7 moving/stationary classification'),
    ('id',               'per-sweep cluster id, not a track id'),
    ('rcs',              'radar cross-section, dBsm'),
    ('vx',               'raw radial velocity x'),
    ('vy',               'raw radial velocity y'),
    ('vx_comp',          'ego-motion compensated vx  <- use this one'),
    ('vy_comp',          'ego-motion compensated vy  <- use this one'),
    ('is_quality_valid', 'cluster validity state; not filtered by default'),
    ('ambig_state',      '3 = unambiguous doppler; default filter keeps only 3'),
    ('x_rms',            'position uncertainty x'),
    ('y_rms',            'position uncertainty y'),
    ('invalid_state',    '0 = valid'),
    ('pdh0',             'false-alarm probability class, 0 = 25%'),
    ('vx_rms',           'velocity uncertainty x'),
    ('vy_rms',           'velocity uncertainty y'),
]


def load(nusc, sample, channel, filtered):
    """Return the (18, N) point array for one radar of one keyframe."""
    if filtered:
        RadarPointCloud.default_filters()
    else:
        RadarPointCloud.disable_filters()
    path = osp.join(nusc.dataroot, nusc.get('sample_data', sample['data'][channel])['filename'])
    return RadarPointCloud.from_file(path).points

def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--dataroot', default='GaussianLSS/data/nuscenes')
    p.add_argument('--version', default='v1.0-mini')
    p.add_argument('--n', type=int, default=5, help='number of keyframes to inspect')
    args = p.parse_args()

    nusc = NuScenes(version=args.version, dataroot=args.dataroot, verbose=False)
    samples = nusc.sample[:args.n]

    print(f'\n{args.version}  |  {len(nusc.sample)} keyframes total, inspecting {len(samples)}\n')

    print('channels of a radar .pcd')
    print('-' * 62)
    for i, (name, meaning) in enumerate(CHANNELS):
        print(f'  {i:2d}  {name:<17} {meaning}')

    print('\npoints per keyframe  (raw = filters off, kept = devkit default filters)')
    print('-' * 62)
    print(f'  {"sample":<8} {"radar":<20} {"raw":>6} {"kept":>6} {"%":>6}')
    raw_tot, kept_tot = [], []
    for s_i, sample in enumerate(samples):
        for ch in RADARS:
            raw = load(nusc, sample, ch, filtered=False).shape[1]
            kept = load(nusc, sample, ch, filtered=True).shape[1]
            raw_tot.append(raw)
            kept_tot.append(kept)
            pct = 100 * kept / raw if raw else 0.0
            print(f'  {s_i:<8} {ch:<20} {raw:>6} {kept:>6} {pct:>5.0f}%')
        print()

    raw_tot, kept_tot = np.array(raw_tot), np.array(kept_tot)
    print(f'  per-radar mean : {raw_tot.mean():.1f} raw -> {kept_tot.mean():.1f} kept')
    print(f'  all 5 radars   : {5 * raw_tot.mean():.1f} raw -> {5 * kept_tot.mean():.1f} kept per keyframe')
    print(f'  (LIDAR_TOP, for scale: ~34000 points per sweep)')

    # Value ranges over the first keyframe, all radars, filters ON -- this is
    # what the model would actually see.
    pts = np.hstack([load(nusc, samples[0], ch, filtered=True) for ch in RADARS])
    print(f'\nvalue ranges over keyframe 0, filtered, all radars (N={pts.shape[1]})')
    print('-' * 62)
    print(f'  {"channel":<17} {"min":>10} {"max":>10} {"mean":>10} {"#unique":>9}')
    for i, (name, _) in enumerate(CHANNELS):
        v = pts[i]
        print(f'  {name:<17} {v.min():>10.2f} {v.max():>10.2f} {v.mean():>10.2f} {len(np.unique(v)):>9}')

    r = np.linalg.norm(pts[:2], axis=0)
    print(f'\n  range from sensor : {r.min():.1f} - {r.max():.1f} m, median {np.median(r):.1f} m')
    speed = np.linalg.norm(pts[8:10], axis=0)
    print(f'  |v_comp|          : {speed.min():.1f} - {speed.max():.1f} m/s, '
          f'{(speed < 0.5).mean() * 100:.0f}% below 0.5 (static)')


if __name__ == '__main__':
    main()
