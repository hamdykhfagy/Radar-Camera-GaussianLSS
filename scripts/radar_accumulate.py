"""
W2: multi-sweep radar accumulation with ego-motion compensation.
"""
import argparse
import os.path as osp
from collections import namedtuple

import numpy as np
from nuscenes.nuscenes import NuScenes, Quaternion
from nuscenes.utils.data_classes import RadarPointCloud

RADARS = [
    'RADAR_FRONT',
    'RADAR_FRONT_LEFT',
    'RADAR_FRONT_RIGHT',
    'RADAR_BACK_LEFT',
    'RADAR_BACK_RIGHT',
]

# Row indices into the (18, N) radar array. See inspect_radar.py for meanings.
X, Y, Z = 0, 1, 2
RCS = 5
VX_COMP, VY_COMP = 8, 9

# Which row holds what. The devkit's 18-row array and the 5-row cache written by
# precompute_radar.py carry the same quantities at different offsets, so
# rasterize() takes the layout rather than growing a second implementation that
# could drift from this one.
Layout = namedtuple('Layout', 'x y rcs vx vy')
DEVKIT = Layout(x=X, y=Y, rcs=RCS, vx=VX_COMP, vy=VY_COMP)
CACHE = Layout(x=0, y=1, rcs=2, vx=3, vy=4)
CACHE_ROWS = [X, Y, RCS, VX_COMP, VY_COMP]   # devkit rows to keep, in CACHE order


def sweep_to_ego(nusc, sd_token, ref_ego_pose, flat=True):
    """Build the 4x4 transform from one sweep's sensor frame to the keyframe ego frame.

    Chain: sensor -> ego(then) -> global -> ego(now).
    Note this stops at ego, unlike the devkit, which continues into ref_chan's
    sensor frame.

    Args:
        nusc: NuScenes instance.
        sd_token: sample_data token of the sweep being transformed.
        ref_ego_pose: the keyframe's LIDAR_TOP ego_pose record. Used yaw-only,
            so the target frame is ego-lidar-flat -- the frame the GT is in.
        flat: drop pitch/roll from the reference pose. Only set False to
            reproduce the pre-fix behaviour in check_radar_alignment.py.

    Returns:
        (4, 4) float64.
    """
    calibrated_sensor = nusc.get('calibrated_sensor', nusc.get('sample_data', sd_token)['calibrated_sensor_token'])
    ego_pose = nusc.get('ego_pose', nusc.get('sample_data', sd_token)['ego_pose_token'])
    cs_record = calibrated_sensor
    sensor2ego = np.eye(4)
    sensor2ego[:3, :3] = Quaternion(cs_record['rotation']).rotation_matrix
    sensor2ego[:3, 3] = np.array(cs_record['translation'])
    ego2global = np.eye(4)
    ego2global[:3, :3] = Quaternion(ego_pose['rotation']).rotation_matrix
    ego2global[:3, 3] = np.array(ego_pose['translation'])
    # Yaw-only, matching data/common.py::get_pose(flat=True): the GT boxes are
    # built in the ego-lidar-*flat* frame, so pitch and roll must be dropped here
    # too or radar and GT diverge whenever the ego is not level.
    if flat:
        ref_yaw = Quaternion(ref_ego_pose['rotation']).yaw_pitch_roll[0]
        ref_rotation = Quaternion(scalar=np.cos(ref_yaw / 2), vector=[0, 0, np.sin(ref_yaw / 2)]).rotation_matrix
    else:
        ref_rotation = Quaternion(ref_ego_pose['rotation']).rotation_matrix
    global2ego = np.eye(4)
    global2ego[:3, :3] = ref_rotation.T
    global2ego[:3, 3] = -global2ego[:3, :3] @ np.array(ref_ego_pose['translation'])
    return global2ego @ ego2global @ sensor2ego

def load_sweep(nusc, sd_token, filtered=True):
    """Load one radar .pcd.

    Set the filter mode explicitly here -- RadarPointCloud filter state is a
    sticky class-level global.

    Returns:
        (18, N) float64 in sensor frame.
    """
    """Return the (18, N) point array for one radar of one keyframe."""
    if filtered:
        RadarPointCloud.default_filters()
    else:
        RadarPointCloud.disable_filters()
    path = osp.join(nusc.dataroot, nusc.get('sample_data', sd_token)['filename'])
    return RadarPointCloud.from_file(path).points

def accumulate_channel(nusc, sample, channel, nsweeps=5, filtered=True, flat=True):
    """Walk `channel` back nsweeps via sample_data['prev'], transform each into
    the keyframe ego frame, and stack.

    Two things the devkit does not do for you:
      - rotate VX_COMP/VY_COMP by the transform's 3x3 block, so velocities from
        different radars share a frame;
      - stop at the ego frame rather than ref_chan's sensor frame.

    Stop early when 'prev' is '' (start of scene), so N varies per keyframe.

    Returns:
        points: (18, N) in ego frame.
        times:  (N,) seconds before the keyframe, >= 0.
    """
    accumulated_points = []
    accumulated_times = []
    ref_ego_pose = nusc.get('ego_pose', nusc.get('sample_data', sample['data']['LIDAR_TOP'])['ego_pose_token'])
    sd_token = sample['data'][channel]
    for sweep in range(nsweeps):    
        points = load_sweep(nusc, sd_token, filtered=filtered)
        # Transform points to ego frame
        transform = sweep_to_ego(nusc, sd_token, ref_ego_pose, flat=flat)
        points[:3, :] = transform[:3, :3] @ points[:3, :] + transform[:3, 3:4]
        # Rotate velocities to ego frame
        v3 = np.pad(points[VX_COMP:VY_COMP+1, :], ((0, 1), (0, 0)))
        points[VX_COMP:VY_COMP+1, :] = (transform[:3, :3] @ v3)[:2, :]
        # Compute time lag
        sample_data = nusc.get('sample_data', sd_token)
        time_before_kf = (sample['timestamp'] - sample_data['timestamp']) / 1e6 # convert to seconds
 
        accumulated_points.append(points)
        accumulated_times.append(np.full(points.shape[1], time_before_kf))
        if sample_data['prev'] == '':
            break
        sd_token = sample_data['prev']
    return np.hstack(accumulated_points), np.hstack(accumulated_times)

def accumulate_sample(nusc, sample, nsweeps=5, filtered=True, flat=True):
    """accumulate_channel over all five radars, concatenated once at the end.

    Returns:
        points: (18, N) in ego frame.
        times:  (N,)
    """
    all_points = []
    all_times = []
    for channel in RADARS:
        points, times = accumulate_channel(nusc, sample, channel, nsweeps=nsweeps, filtered=filtered, flat=flat)
        all_points.append(points)
        all_times.append(times)
    return np.hstack(all_points), np.hstack(all_times)


def rasterize(points, times, bounds, resolution, layout=DEVKIT):
    """Scatter ego-frame points into a BEV feature grid (the D1 channel set).

    Args:
        points: (R, N) ego frame, rows addressed via `layout`.
        times: (N,)
        layout: which row holds x/y/rcs/vx/vy. DEVKIT for the raw (18, N)
            devkit array, CACHE for the (5, N) form on disk.
        bounds: (x_min, x_max, y_min, y_max) in metres, from the GaussianLSS
            config -- read it, do not hardcode.
        resolution: metres per cell.

    Channels to emit (decide the final set in DECISIONS.md):
        0 occupancy   - count or binary hit
        1 rcs         - max or mean over points in cell
        2 vx_comp     - mean
        3 vy_comp     - mean
        4 time_lag    - min (age of the freshest return in the cell)

    Drop points outside bounds. Decide and record what an empty cell holds
    (0 vs -1) -- it changes what the network can distinguish.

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


def main():
    """Print shapes and occupancy rate for a few keyframes -- proves the pipeline
    runs before the overlay proves it is correct."""
    version = 'v1.0-trainval'
    dataroot = 'GaussianLSS/data/nuscenes'

    
    nusc = NuScenes(version=version, dataroot=dataroot, verbose=False)
    samples = nusc.sample[:5]
    for s_i, sample in enumerate(samples):
        points, times = accumulate_sample(nusc, sample, nsweeps=5, filtered=True)
        bev = rasterize(points, times, (-50.0, 50.0, -50.0, 50.0), 0.5)
        occ = bev[0]
        print(f'sample {s_i} | N={points.shape[1]:5d} | '
            f'occ {(occ > 0).sum():5d} cells ({(occ > 0).mean():.2%}), '
            f'max/cell {occ.max():.0f} | '
            f'x [{points[X].min():6.1f},{points[X].max():6.1f}] '
            f'y [{points[Y].min():6.1f},{points[Y].max():6.1f}] | '
            f'lag {times.max():.2f}s | {len(np.unique(times))} sweeps')



if __name__ == '__main__':
    main()
