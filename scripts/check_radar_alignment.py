"""W2 step 2: does the rasterized radar actually land on vehicles?

The overlay plots in plot_radar_bev.py are a visual argument. This is the
numeric one: for each radar return, how far is it from the nearest GT vehicle
footprint, measured on the same BEV grid the model trains on?

A hit rate alone proves nothing -- vehicles cover a few percent of the grid, so
even garbage scores above zero. Every number is therefore reported against two
nulls that share the radar's range distribution:

    rot180  the same points rotated 180 deg about the ego origin
    shuffle the same points assigned to random occupied-grid positions

If the real radar does not clearly beat both, the transform chain is wrong.

GT comes from the repo's own LoadDataTransform, not a reimplementation here, so
this checks the radar against the exact tensor the loss will see.

Needs the sweeps image mounted when nsweeps > 1; see docs/WEEK2.md §7.

    python scripts/check_radar_alignment.py --nsamples 20
    python scripts/check_radar_alignment.py --nsamples 20 --no-flat   # pre-fix
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from nuscenes.nuscenes import NuScenes
from scipy.ndimage import distance_transform_edt

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / 'GaussianLSS'))

from GaussianLSS.data.radar import grid_from_config  # noqa: E402
from GaussianLSS.data.transforms import LoadDataTransform, Sample  # noqa: E402
from radar_accumulate import X, Y, accumulate_sample  # noqa: E402


def load_gt_records(labels_dir, scenes):
    """token -> label record, by reading the scene JSONs only.

    Deliberately does not rasterize: on trainval that would be ~34k masks built
    to score 20 keyframes. build_gt_mask() does the work for chosen tokens only.
    """
    records = {}
    for scene in scenes:
        path = Path(labels_dir) / f'{scene}.json'
        if not path.exists():
            continue
        for record in json.loads(path.read_text()):
            records[record['token']] = record
    return records


def build_gt_mask(transform, record):
    """(200, 200) bool vehicle mask, built by the repo's own code.

    get_bev_from_gtbbox is called directly rather than through __call__, which
    would insist on loading six images per keyframe to reach the same mask.
    Identity bev_augm: this is the un-augmented GT, and radar augmentation is a
    separate concern (W2 step 5) that would only confuse the measurement here.
    """
    bev, _, _, _ = transform.get_bev_from_gtbbox(Sample(**record), np.eye(4), mode='vehicle')
    return bev[0].numpy() > 0.5


def distance_to_gt(mask, resolution):
    """Metres from every cell to the nearest vehicle cell. 0 inside a vehicle."""
    if not mask.any():
        return None
    return distance_transform_edt(~mask) * resolution


def point_cells(points, bounds, resolution, shape):
    """Ego-frame points -> (row, col), dropping anything off-grid.

    Same convention as rasterize(); if these two ever disagree the whole
    measurement is meaningless, so it is deliberately the identical arithmetic.
    """
    x_min, x_max, y_min, y_max = bounds
    H, W = shape
    inside = ((points[X] >= x_min) & (points[X] < x_max)
              & (points[Y] >= y_min) & (points[Y] < y_max))
    p = points[:, inside]
    row = np.clip(((x_max - p[X]) / resolution).astype(np.int64), 0, H - 1)
    col = np.clip(((y_max - p[Y]) / resolution).astype(np.int64), 0, W - 1)
    return row, col


def summarize(dist, tolerance):
    """Hit rate, near rate and median distance for one set of sampled cells."""
    if dist.size == 0:
        return None
    return {
        'n': dist.size,
        'hit': float((dist == 0).mean()),
        'near': float((dist <= tolerance).mean()),
        'median': float(np.median(dist)),
    }


def evaluate_sample(nusc, sample, mask, args, rng):
    """Real radar plus both nulls, scored against one keyframe's GT mask."""
    bounds = (-args.extent, args.extent, -args.extent, args.extent)
    dist_map = distance_to_gt(mask, args.resolution)
    if dist_map is None:
        return None   # no vehicles in view; distances would be undefined

    points, _ = accumulate_sample(nusc, sample, nsweeps=args.nsweeps, flat=args.flat)

    rotated = points.copy()
    rotated[[X, Y]] *= -1

    rows = {}
    for name, pts in (('radar', points), ('rot180', rotated)):
        r, c = point_cells(pts, bounds, args.resolution, mask.shape)
        rows[name] = summarize(dist_map[r, c], args.tolerance)

    # Shuffle null: same number of cells, drawn uniformly over the grid. Keeps
    # the count honest without inheriting the radar's spatial structure.
    n = rows['radar']['n'] if rows['radar'] else 0
    flat_idx = rng.integers(0, dist_map.size, size=n)
    rows['shuffle'] = summarize(dist_map.ravel()[flat_idx], args.tolerance)

    rows['_vehicle_frac'] = float(mask.mean())
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--version', default='v1.0-trainval')
    parser.add_argument('--dataroot', default=str(REPO / 'GaussianLSS/data/nuscenes'))
    parser.add_argument('--labels-dir', default=str(REPO / 'GaussianLSS/data/nuscenes/labels'))
    parser.add_argument('--nsamples', type=int, default=20)
    parser.add_argument('--nsweeps', type=int, default=5)
    # Default to the model's own grid rather than a transcribed constant; the
    # overrides exist for probing, not for normal use.
    default_bounds, default_resolution = grid_from_config()
    parser.add_argument('--extent', type=float, default=default_bounds[1],
                        help='half-extent in metres (default: from the data config)')
    parser.add_argument('--resolution', type=float, default=default_resolution,
                        help='metres per cell (default: from the data config)')
    parser.add_argument('--tolerance', type=float, default=2.0,
                        help='metres; radar position error is metre-scale, so "near" matters as much as "inside"')
    parser.add_argument('--no-flat', dest='flat', action='store_false',
                        help='use the full ego rotation (the pre-fix behaviour)')
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()

    nusc = NuScenes(version=args.version, dataroot=args.dataroot, verbose=False)
    rng = np.random.default_rng(args.seed)

    scenes = sorted({s['name'] for s in nusc.scene})
    records = load_gt_records(args.labels_dir, scenes)
    transform = LoadDataTransform(
        args.dataroot, args.labels_dir, image_config=None, image_data=False,
        augment_img=False, augment_bev=False, training=False,
        bev=True, vehicle=True,
    )

    # Spread the budget across scenes rather than taking a contiguous run, so
    # one unusual scene cannot carry the result.
    candidates = [s for s in nusc.sample if s['token'] in records]
    step = max(1, len(candidates) // args.nsamples)
    chosen = candidates[::step][:args.nsamples]

    print(f'{args.version} | {len(chosen)} keyframes | nsweeps={args.nsweeps} | '
          f'flat={args.flat} | tolerance={args.tolerance} m\n')
    header = f'{"scene":<12} {"N":>5} {"veh%":>5} | {"radar hit/near":>16} {"rot180":>14} {"shuffle":>14}'
    print(header)
    print('-' * len(header))

    totals = {k: [] for k in ('radar', 'rot180', 'shuffle')}
    for sample in chosen:
        scene = nusc.get('scene', sample['scene_token'])['name']
        mask = build_gt_mask(transform, records[sample['token']])
        rows = evaluate_sample(nusc, sample, mask, args, rng)
        if rows is None:
            print(f'{scene:<12} {"-":>5} {"-":>5} | no vehicles in view, skipped')
            continue
        for k in totals:
            totals[k].append(rows[k])
        fmt = lambda r: f'{r["hit"]:6.1%}/{r["near"]:6.1%}'  # noqa: E731
        print(f'{scene:<12} {rows["radar"]["n"]:>5} {rows["_vehicle_frac"]:>5.1%} | '
              f'{fmt(rows["radar"]):>16} {fmt(rows["rot180"]):>14} {fmt(rows["shuffle"]):>14}')

    print()
    if not totals['radar']:
        print('nothing scored -- no keyframe had a vehicle in view')
        return
    print(f'{"":<12} {"points":>7} {"inside GT":>10} {"within tol":>11} {"median d":>10}')
    for name, rows in totals.items():
        # Pool the points rather than averaging per-sample rates, so keyframes
        # with more returns weigh more -- that is the quantity the model sees.
        n = sum(r['n'] for r in rows)
        hit = sum(r['hit'] * r['n'] for r in rows) / n
        near = sum(r['near'] * r['n'] for r in rows) / n
        median = float(np.median([r['median'] for r in rows]))
        print(f'{name:<12} {n:>7} {hit:>10.1%} {near:>11.1%} {median:>9.1f}m')

    print('\nRead this as: radar must beat both nulls on "inside GT" and "within tol".')


if __name__ == '__main__':
    main()
