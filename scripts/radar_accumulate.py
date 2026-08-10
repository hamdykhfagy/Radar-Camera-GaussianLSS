"""
W2: multi-sweep radar accumulation with ego-motion compensation.
"""
import os.path as osp
import sys
from pathlib import Path

import numpy as np
from nuscenes.nuscenes import NuScenes, Quaternion
from nuscenes.utils.data_classes import RadarPointCloud

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'GaussianLSS'))

# The grid convention lives in the package, because the dataloader needs it at
# training time. Re-exported here so the scripts can keep importing one module.
from GaussianLSS.data.radar import (  # noqa: E402,F401
    CACHE, CACHE_ROWS, DEVKIT, RCS, VX_COMP, VY_COMP, X, Y, Z, Layout,
    grid_from_config, rasterize,
)

RADARS = [
    'RADAR_FRONT',
    'RADAR_FRONT_LEFT',
    'RADAR_FRONT_RIGHT',
    'RADAR_BACK_LEFT',
    'RADAR_BACK_RIGHT',
]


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

def main():
    """Print shapes and occupancy rate for a few keyframes -- proves the pipeline
    runs before the overlay proves it is correct."""
    version = 'v1.0-trainval'
    dataroot = 'GaussianLSS/data/nuscenes'

    
    nusc = NuScenes(version=version, dataroot=dataroot, verbose=False)
    samples = nusc.sample[:5]
    for s_i, sample in enumerate(samples):
        points, times = accumulate_sample(nusc, sample, nsweeps=5, filtered=True)
        bev = rasterize(points, times, *grid_from_config())
        occ = bev[0]
        print(f'sample {s_i} | N={points.shape[1]:5d} | '
            f'occ {(occ > 0).sum():5d} cells ({(occ > 0).mean():.2%}), '
            f'max/cell {occ.max():.0f} | '
            f'x [{points[X].min():6.1f},{points[X].max():6.1f}] '
            f'y [{points[Y].min():6.1f},{points[Y].max():6.1f}] | '
            f'lag {times.max():.2f}s | {len(np.unique(times))} sweeps')



if __name__ == '__main__':
    main()
