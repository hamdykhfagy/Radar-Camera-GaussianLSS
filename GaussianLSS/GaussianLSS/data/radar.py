"""Radar BEV rasterization -- the grid convention, shared by every consumer.

This lives in the package rather than in scripts/ because the dataloader reads
it at training time: the package must not depend on the repo's scripts
directory, which is not importable from an installed GaussianLSS (and, on the
rented box in W5, may not be on the path at all).

Accumulation stays in scripts/radar_accumulate.py -- it needs the nuscenes
devkit and only ever runs offline, in scripts/precompute_radar.py.

One rasterizer, one row-layout table. A second implementation of either would
be free to disagree about which axis is which, and a transposed radar grid is
invisible in the loss.
"""
from collections import namedtuple
from pathlib import Path

import numpy as np

MANIFEST = 'radar_manifest.json'

# config/data/nuscenes.yaml, relative to this file: <pkg_root>/GaussianLSS/data/radar.py
DATA_CONFIG = Path(__file__).resolve().parents[2] / 'config' / 'data' / 'nuscenes.yaml'

# Row indices into the (18, N) devkit radar array. See scripts/inspect_radar.py.
X, Y, Z = 0, 1, 2
RCS = 5
VX_COMP, VY_COMP = 8, 9

# Which row holds what. The devkit's 18-row array and the 5-row cache written by
# scripts/precompute_radar.py carry the same quantities at different offsets, so
# rasterize() takes the layout rather than growing a second implementation that
# could drift from this one.
Layout = namedtuple('Layout', 'x y rcs vx vy')
DEVKIT = Layout(x=X, y=Y, rcs=RCS, vx=VX_COMP, vy=VY_COMP)
CACHE = Layout(x=0, y=1, rcs=2, vx=3, vy=4)
CACHE_ROWS = [X, Y, RCS, VX_COMP, VY_COMP]   # devkit rows to keep, in CACHE order


def rasterize(points, times, bounds, resolution, layout=DEVKIT):
    """Scatter ego-frame points into a BEV feature grid (the D1 channel set).

    Args:
        points: (R, N) ego frame, rows addressed via `layout`.
        times: (N,)
        bounds: (x_min, x_max, y_min, y_max) in metres, from the GaussianLSS
            config -- read it, do not hardcode.
        resolution: metres per cell.
        layout: which row holds x/y/rcs/vx/vy. DEVKIT for the raw (18, N)
            devkit array, CACHE for the (5, N) form on disk.

    Channels emitted:
        0 occupancy   - count of returns in the cell
        1 rcs         - max over points in cell
        2 vx_comp     - mean
        3 vy_comp     - mean
        4 time_lag    - min (age of the freshest return in the cell)

    Points outside bounds are dropped. Empty cells hold 0 in every channel;
    channel 0 disambiguates "empty" from "present with value 0", so no sentinel
    is needed (see DECISIONS.md).

    Returns:
        (C, H, W) float32.
    """
    x_min, x_max, y_min, y_max = bounds
    # h/h_meters go with x, w/w_meters with y -- see get_view_matrix.
    H = int(round((x_max - x_min) / resolution))
    W = int(round((y_max - y_min) / resolution))

    inside = ((points[layout.x] >= x_min) & (points[layout.x] < x_max)
              & (points[layout.y] >= y_min) & (points[layout.y] < y_max))
    points, times = points[:, inside], times[inside]

    # Must match the GaussianLSS BEV label layout, or the radar map is
    # transposed relative to the GT. data/common.py get_view_matrix gives
    #     col = w/2 - sw*y ,  row = h/2 - sh*x
    # and data/transforms.py draws with draw_polygon(pts[1], pts[0]), i.e. rows
    # first. Both axes decrease with the metric coordinate: x forward is up the
    # image, y left is left.
    row = ((x_max - points[layout.x]) / resolution).astype(np.int64)
    col = ((y_max - points[layout.y]) / resolution).astype(np.int64)
    np.clip(row, 0, H - 1, out=row)
    np.clip(col, 0, W - 1, out=col)
    flat = row * W + col
    n_cells = H * W

    # bincount handles the many-points-one-cell case that plain assignment
    # silently drops.
    count = np.bincount(flat, minlength=n_cells).astype(np.float32)
    occupied = count > 0
    safe = np.where(occupied, count, 1.0)   # avoid 0/0; empties overwritten below

    def mean_of(row_idx):
        total = np.bincount(flat, weights=points[row_idx], minlength=n_cells)
        return (total / safe) * occupied

    # max RCS: start below the physical floor (inspect_radar.py saw -4 dBsm) so
    # negative-RCS cells are not clamped to 0 and mistaken for empty.
    rcs = np.full(n_cells, -np.inf)
    np.maximum.at(rcs, flat, points[layout.rcs])
    rcs = np.where(occupied, rcs, 0.0)

    # min time lag: age of the freshest return in the cell.
    lag = np.full(n_cells, np.inf)
    np.minimum.at(lag, flat, times)
    lag = np.where(occupied, lag, 0.0)

    bev = np.stack([count, rcs, mean_of(layout.vx), mean_of(layout.vy), lag])
    return bev.reshape(-1, H, W).astype(np.float32)


# Per-channel scales, chosen so a typical occupied cell lands near O(1). Measured
# over 1500 cached keyframes of v1.0-trainval at nsweeps=5, occupied cells only:
#
#   count  69% are 1, p99 6, max 16      rcs  median 5, p99 27.5, range [-5, 52] dBsm
#   vx     p1 -5.4, p99 7.9, std 1.6     vy   p99 1.8, std 0.6
#   lag    median 0.11, max 0.49 s       90% of returns are under 0.5 m/s
RCS_SCALE = 20.0            # dBsm
VELOCITY_SCALE = 10.0       # m/s
COUNT_SCALE = 2.0           # divides log1p(count), whose p99 is 1.95
SWEEP_PERIOD = 0.1          # s; measured 0.49 s of lag across 5 sweeps


def normalize(bev, nsweeps):
    """Scale the raw channels to comparable magnitudes for the encoder.

    Scaling only -- deliberately no mean subtraction. 99% of the grid is empty,
    and empty cells hold 0 in every channel; subtracting a mean would give all of
    them a constant non-zero value that the encoder has to learn to ignore, and
    would destroy the property that 0 means "no return" (see DECISIONS.md).

    log1p on the count channel because it is evidence-like and long-tailed: the
    step from 1 return to 2 says far more than 15 to 16.

    Lag is scaled by nsweeps, not a constant, so its distribution stays
    comparable across the W4 sweep-count ablation instead of shrinking as
    history shortens.

    Args:
        bev: (C, H, W) float32 from rasterize(), in physical units.
        nsweeps: sweeps the cache was built with; sets the lag scale.

    Returns:
        (C, H, W) float32. Empty cells remain exactly 0 in every channel.
    """
    out = np.empty_like(bev)
    out[0] = np.log1p(bev[0]) / COUNT_SCALE
    out[1] = bev[1] / RCS_SCALE
    out[2] = bev[2] / VELOCITY_SCALE
    out[3] = bev[3] / VELOCITY_SCALE
    out[4] = bev[4] / (nsweeps * SWEEP_PERIOD)
    return out


def bev_config(path=DATA_CONFIG):
    """The `bev` block from the data config, for code outside the Hydra app.

    Scripts must not transcribe the extent and resolution. A copied constant
    that drifts from the model's grid is the most expensive bug available in
    this part of the project: every verification tool would keep passing while
    measuring a different grid than the one being trained on.

    The dataloader gets `bev` handed to it by Hydra and does not need this; it
    exists so the standalone scripts read the same numbers.
    """
    import yaml

    if not path.exists():
        raise FileNotFoundError(f'data config not found at {path}')
    config = yaml.safe_load(path.read_text())
    if 'bev' not in config:
        raise KeyError(f'{path} has no `bev:` block')
    return config['bev']


def grid_from_config(path=DATA_CONFIG):
    """(bounds, resolution) for the model's BEV grid. See bev_config()."""
    return bounds_from_bev_config(bev_config(path))


def bounds_from_bev_config(bev):
    """(bounds, resolution) for the grid described by the data config's `bev` block.

    Derived from the same numbers get_view_matrix uses, so the radar channels and
    the GT labels cannot disagree about extent or resolution.
    """
    # Duck-typed rather than isinstance(dict): the data config arrives as an
    # OmegaConf DictConfig, and LoadDataTransform's `bev` defaults to a bool when
    # no block is passed.
    if isinstance(bev, bool) or not hasattr(bev, 'get'):
        raise TypeError(
            f'radar needs the bev config block to size its grid, got {type(bev).__name__}. '
            'Check that the data config still carries a `bev:` block.')

    h, w = bev['h'], bev['w']
    h_meters, w_meters = bev['h_meters'], bev['w_meters']

    # rasterize() maps row from x and col from y about a centred origin. A
    # non-zero offset shifts the GT grid but not the radar one, so refuse it
    # rather than emitting a quietly misaligned map.
    if bev.get('offset', 0.0) != 0.0:
        raise NotImplementedError(
            f"radar rasterization assumes a centred BEV grid, but bev.offset is {bev['offset']}.")

    resolution = h_meters / h
    if not np.isclose(resolution, w_meters / w):
        raise ValueError(
            f'radar rasterization assumes square cells, but the bev config gives '
            f'{h_meters / h} m along x and {w_meters / w} m along y.')

    return (-h_meters / 2, h_meters / 2, -w_meters / 2, w_meters / 2), resolution
