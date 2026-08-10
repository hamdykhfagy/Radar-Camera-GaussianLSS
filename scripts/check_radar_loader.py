"""W2 step 7: end-to-end verification of the radar branch through the dataloader.

Every check that mattered while building W2, in one place, so a regression is one
command away rather than a re-derivation. Run this after touching anything in
the radar path -- accumulation, the cache format, rasterize, normalize, or the
augmentation wiring.

    python scripts/check_radar_loader.py                 # mini
    python scripts/check_radar_loader.py --version v1.0-trainval --batches 20

Exits non-zero if any check fails, so it can gate a commit.

Checks, in order of what they would catch:

  shape     the batch carries radar as (B, 5, H, W) float32, all finite
  baseline  camera-only tensors are bit-identical with radar enabled -- the
            claim the whole ablation rests on
  zeros     empty cells hold 0 in every channel after normalization; the channel
            set has no sentinel value and depends on this
  scale     per-channel spread is comparable, so no channel dominates the encoder
  align     radar lands on GT vehicles far more often than a matched null, with
            augmentation both off and on
  control   with the augmentation deliberately removed from the radar path only,
            alignment must collapse to the null. A check that cannot fail proves
            nothing, and this is the bug that would otherwise cost a full run.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from scipy.ndimage import distance_transform_edt

REPO = Path(__file__).resolve().parent.parent
PACKAGE = REPO / 'GaussianLSS'
sys.path.insert(0, str(PACKAGE))

from GaussianLSS.data.data_module import DataModule  # noqa: E402
from GaussianLSS.data.transforms import LoadDataTransform  # noqa: E402
from test_radar_grid import run_all as grid_checks  # noqa: E402

TOLERANCE_M = 2.0


def build_config(args, **data_overrides):
    with initialize_config_dir(config_dir=str(PACKAGE / 'config'), version_base="1.3"):
        cfg = compose(config_name='config', overrides=['+experiment=GaussianLSS'])
    OmegaConf.set_struct(cfg, False)
    cfg.data.version = args.version
    cfg.data.dataset_dir = str(PACKAGE / 'data/nuscenes')
    cfg.data.labels_dir = str(PACKAGE / 'data/nuscenes/labels')
    cfg.loader.num_workers = 0
    cfg.loader.train_batch_size = args.batch_size
    cfg.loader.val_batch_size = args.batch_size
    # Image augmentation is irrelevant here and only adds cost; BEV augmentation
    # is the thing under test.
    cfg.data.augment_img = False
    for key, value in data_overrides.items():
        cfg.data[key] = value
    return cfg


def loader(cfg, stage):
    dm = DataModule(cfg.data.dataset, cfg.data, cfg.loader)
    return (dm.train_dataloader(shuffle=False) if stage == 'train'
            else dm.val_dataloader())


def batches(dl, n):
    for i, b in enumerate(dl):
        if i >= n:
            return
        yield b


def alignment(dl, n, rng):
    """Occupied radar cells that fall inside / near a GT vehicle, vs a null.

    The null draws the same number of cells uniformly at random, so it measures
    what the hit rate would be with no spatial relationship at all -- necessary,
    because vehicles cover only ~2% of the grid and any bare rate looks large.
    """
    hit = near = total = null_hit = null_near = 0
    jitter = 0.0
    for b in batches(dl, n):
        jitter = max(jitter, float(np.abs(b['bev_augm'].numpy() - np.eye(4)).max()))
        for radar, vehicle in zip(b['radar'][:, 0].numpy(), b['vehicle'][:, 0].numpy()):
            mask = vehicle > 0.5
            if not mask.any():
                continue
            dist = distance_transform_edt(~mask) * 0.5
            occupied = radar != 0
            count = int(occupied.sum())
            if not count:
                continue
            total += count
            hit += float((dist[occupied] == 0).sum())
            near += float((dist[occupied] <= TOLERANCE_M).sum())
            idx = rng.integers(0, dist.size, count)
            null_hit += float((dist.ravel()[idx] == 0).sum())
            null_near += float((dist.ravel()[idx] <= TOLERANCE_M).sum())
    return dict(cells=total, hit=hit / total, near=near / total,
                null_hit=null_hit / total, null_near=null_near / total, jitter=jitter)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--version', default='v1.0-mini')
    parser.add_argument('--batches', type=int, default=10)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    failures = []

    def check(name, ok, detail):
        print(f'  [{"PASS" if ok else "FAIL"}] {name:9} {detail}')
        if not ok:
            failures.append(name)

    print(f'{args.version} | {args.batches} batches x {args.batch_size} | radar loader checks\n')

    # --- grid convention, before any data is touched -------------------------
    # Cheap, deterministic, and localizes an axis error instead of just reporting
    # that alignment is poor. Run first so a transposed grid is named as such.
    failures.extend(grid_checks())

    # --- shape, dtype, finiteness -------------------------------------------
    cfg_on = build_config(args, radar={'enabled': True, 'nsweeps': 5, 'normalize': True})
    first = next(iter(loader(cfg_on, 'train')))
    radar = first['radar']
    ok = (radar.ndim == 4 and radar.shape[1] == 5
          and radar.shape[2:] == first['vehicle'].shape[2:]
          and radar.dtype == torch.float32 and torch.isfinite(radar).all())
    check('shape', ok, f'{tuple(radar.shape)} {radar.dtype}, grid matches vehicle, all finite')

    # --- the baseline must not move -----------------------------------------
    cfg_off = build_config(args, radar={'enabled': False, 'nsweeps': 5, 'normalize': True})
    a = next(iter(loader(cfg_off, 'val')))
    b = next(iter(loader(build_config(args, radar={'enabled': True, 'nsweeps': 5,
                                                   'normalize': True}), 'val')))
    differing = [k for k in a if not (torch.equal(a[k], b[k]) if torch.is_tensor(a[k])
                                      else np.array_equal(np.asarray(a[k]), np.asarray(b[k])))]
    check('baseline', set(b) - set(a) == {'radar'} and not differing,
          'radar adds exactly one key; every camera-only tensor bit-identical')

    # --- empty cells stay zero, and channels are comparably scaled ----------
    empty_total = nonzero_at_empty = 0
    per_channel = [[] for _ in range(5)]
    for batch in batches(loader(cfg_on, 'train'), args.batches):
        r = batch['radar'].numpy()
        empty = r[:, 0] == 0
        empty_total += int(empty.sum())
        for k in range(5):
            nonzero_at_empty += int((r[:, k][empty] != 0).sum())
            per_channel[k].append(r[:, k][~empty])
    check('zeros', nonzero_at_empty == 0,
          f'{empty_total} empty cells, {nonzero_at_empty} non-zero values across all channels')

    stds = [float(np.concatenate(c).std()) for c in per_channel]
    spread = max(stds) / min(stds)
    check('scale', spread < 10,
          'per-channel std ' + '/'.join(f'{s:.2f}' for s in stds) + f', spread {spread:.1f}x')

    # --- alignment, augmentation off then on --------------------------------
    off = alignment(loader(build_config(args, augment_bev=False,
                                        radar={'enabled': True, 'nsweeps': 5, 'normalize': True}),
                           'train'), args.batches, rng)
    check('align', off['hit'] > 4 * off['null_hit'],
          f"aug off: {off['hit']:.1%} inside GT vs {off['null_hit']:.1%} null "
          f"({off['hit']/off['null_hit']:.1f}x), {off['cells']} cells")

    on = alignment(loader(build_config(args, augment_bev=True,
                                       radar={'enabled': True, 'nsweeps': 5, 'normalize': True}),
                          'train'), args.batches, rng)
    check('align', on['hit'] > 4 * on['null_hit'] and on['jitter'] > 1.0,
          f"aug on : {on['hit']:.1%} inside GT vs {on['null_hit']:.1%} null "
          f"({on['hit']/on['null_hit']:.1f}x), max|bev_augm-I| {on['jitter']:.1f} m")

    # --- negative control ----------------------------------------------------
    # Feed get_radar an identity while the GT still gets the real bev_augm: the
    # exact bug W2 step 5 fixes. If this does NOT collapse, the check above is
    # measuring nothing.
    original = LoadDataTransform.get_radar
    LoadDataTransform.get_radar = (
        lambda self, sample, bev_augm: original(self, sample, np.eye(4, dtype=np.float32)))
    try:
        broken = alignment(loader(build_config(args, augment_bev=True,
                                               radar={'enabled': True, 'nsweeps': 5,
                                                      'normalize': True}), 'train'),
                           args.batches, rng)
    finally:
        LoadDataTransform.get_radar = original
    check('control', broken['hit'] < 2 * broken['null_hit'],
          f"radar un-augmented: {broken['hit']:.1%} vs {broken['null_hit']:.1%} null "
          f"({broken['hit']/broken['null_hit']:.1f}x) -- collapses, so 'align' is meaningful")

    print()
    if failures:
        print(f'{len(failures)} check(s) FAILED: {", ".join(failures)}')
        sys.exit(1)
    print('all checks passed')


if __name__ == '__main__':
    main()
