"""
W1 sanity check: raw radar returns overlaid on GT vehicle boxes, in BEV.
"""
import argparse
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from nuscenes.nuscenes import NuScenes
from pyquaternion import Quaternion

from radar_accumulate import accumulate_sample, rasterize, X, Y, VX_COMP, VY_COMP
from GaussianLSS.data.radar import grid_from_config

# Below this the return is ego-motion-compensated to a standstill; ~90% of
# points sit here (see inspect_radar.py), so arrows are drawn only above it.
MOVING_MPS = 0.5

# Laid out so the two rows read as one sweep around the car: the front row runs
# left to right, the back row runs right to left (i.e. continuing around).
CAMERA_RING = ['CAM_FRONT_LEFT', 'CAM_FRONT', 'CAM_FRONT_RIGHT',
               'CAM_BACK_RIGHT', 'CAM_BACK', 'CAM_BACK_LEFT']

# BEV grid read from config/data/nuscenes.yaml, never transcribed -- a copied
# constant that drifts from the model's grid would make this plot lie.
BOUNDS, RESOLUTION = grid_from_config()


def gt_vehicle_footprints(nusc, sample, ref_pose):
    """GT vehicle boxes as (4, 2) BEV footprints in the reference ego frame."""
    t = np.array(ref_pose['translation'])
    q_inv = Quaternion(ref_pose['rotation']).inverse

    footprints = []
    for ann_token in sample['anns']:
        box = nusc.get_box(ann_token)
        if not box.name.startswith('vehicle'):
            continue
        box.translate(-t)          # global -> ego translation
        box.rotate(q_inv)          # global -> ego rotation
        # corners() indices 0,1,5,4 walk the footprint rectangle in order.
        footprints.append(box.corners()[:2, [0, 1, 5, 4]].T)
    return footprints


def draw_surround_cameras(nusc, sample, axes):
    """The six cameras laid out as a 360 ring: front row left->right, back row
    reversed so the two rows read as one continuous sweep around the car."""
    for ax_c, cam in zip(axes, CAMERA_RING):
        sd = nusc.get('sample_data', sample['data'][cam])
        ax_c.imshow(plt.imread(os.path.join(nusc.dataroot, sd['filename'])))
        ax_c.set_title(cam.replace('CAM_', ''), fontsize=9)
        ax_c.axis('off')


def plot_sample(nusc, sample, nsweeps, out_path, cameras=False):
    # One reference frame for the whole figure. LIDAR_TOP's ego_pose is the
    # nuScenes convention for "the ego frame at this keyframe".
    ref_sd = nusc.get('sample_data', sample['data']['LIDAR_TOP'])
    ref_pose = nusc.get('ego_pose', ref_sd['ego_pose_token'])

    points, times = accumulate_sample(nusc, sample, nsweeps=nsweeps)
    footprints = gt_vehicle_footprints(nusc, sample, ref_pose)

    x_min, x_max, y_min, y_max = BOUNDS
    inside = ((points[X] > x_min) & (points[X] < x_max)
              & (points[Y] > y_min) & (points[Y] < y_max))

    if cameras:
        fig = plt.figure(figsize=(15, 13))
        gs = fig.add_gridspec(3, 6, height_ratios=[3.2, 1, 1],
                              hspace=0.3, wspace=0.6,
                              left=0.06, right=0.97, top=0.94, bottom=0.03)
        ax = fig.add_subplot(gs[0, :3])
        ax_g = fig.add_subplot(gs[0, 3:])
        cam_axes = [fig.add_subplot(gs[1 + i // 3, (i % 3) * 2:(i % 3) * 2 + 2])
                    for i in range(6)]
        draw_surround_cameras(nusc, sample, cam_axes)
    else:
        fig, (ax, ax_g) = plt.subplots(1, 2, figsize=(15, 7.5))

    # -- left: raw points, continuous metres ------------------------------
    for fp in footprints:
        ax.fill(-fp[:, 1], fp[:, 0], facecolor='0.85', edgecolor='0.4', lw=1.0, zorder=1)

    sc = ax.scatter(-points[Y][inside], points[X][inside], c=times[inside],
                    cmap='viridis_r', s=14, zorder=2)
    if nsweeps > 1:
        fig.colorbar(sc, ax=ax, label='seconds before keyframe', shrink=0.8)

    # Velocity arrows, in plot axes: horizontal is -y, vertical is x.
    speed = np.linalg.norm(points[[VX_COMP, VY_COMP]], axis=0)
    moving = inside & (speed > MOVING_MPS)
    ax.quiver(-points[Y][moving], points[X][moving],
              -points[VY_COMP][moving], points[VX_COMP][moving],
              angles='xy', scale_units='xy', scale=1.0,  # 1 m/s drawn as 1 m
              width=0.004, color='crimson', zorder=4)

    ax.plot(0, 0, marker='^', color='crimson', markersize=12, zorder=3)  # ego
    ax.set_title(f'points  |  {inside.sum()}/{points.shape[1]} in grid  |  '
                 f'{len(footprints)} vehicles  |  {moving.sum()} moving')

    # -- right: the same thing after rasterization ------------------------
    bev = rasterize(points, times, BOUNDS, RESOLUTION)
    occ = bev[0]
    # occ already uses the GaussianLSS label layout -- row 0 is x_max (top),
    # col 0 is y_max (left) -- which is exactly what imshow draws by default.
    ax_g.imshow(np.ma.masked_equal(occ, 0), origin='upper', cmap='plasma_r',
                extent=(y_max, y_min, x_min, x_max), interpolation='nearest')
    for fp in footprints:
        ax_g.fill(-fp[:, 1], fp[:, 0], facecolor='none', edgecolor='crimson', lw=1.0)
    ax_g.set_title(f'occupancy grid  |  {(occ > 0).sum()} cells '
                   f'({(occ > 0).mean():.2%})  |  max count {occ.max():.0f}')

    for a in (ax, ax_g):
        a.set_xlim(y_max, y_min)        # +y is left, so flip to put left on left
        a.set_ylim(x_min, x_max)
        a.set_aspect('equal')
        a.set_xlabel('y  [m]   (left +)')
        a.set_ylabel('x  [m]   (forward +)')
        a.grid(alpha=0.3)

    fig.suptitle(f'{sample["token"][:8]}  |  nsweeps={nsweeps}')
    if not cameras:
        fig.tight_layout()   # gridspec spacing is set explicitly in camera mode
    fig.savefig(out_path, dpi=110)
    plt.close(fig)
    return inside.sum(), points.shape[1], len(footprints)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--dataroot', default='GaussianLSS/data/nuscenes')
    p.add_argument('--version', default='v1.0-mini')
    p.add_argument('--n', type=int, default=5)
    p.add_argument('--nsweeps', type=int, default=1, help='1 = raw keyframe only')
    p.add_argument('--out', default='results/figures')
    p.add_argument('--cameras', action='store_true',
                   help='add the six surround-view camera images below the BEV panels')
    args = p.parse_args()

    os.makedirs(args.out, exist_ok=True)
    nusc = NuScenes(version=args.version, dataroot=args.dataroot, verbose=False)

    # Spread the samples across scenes rather than taking 5 consecutive
    # keyframes from one clip -- consecutive frames look nearly identical.
    step = max(1, len(nusc.sample) // args.n)
    for i in range(args.n):
        sample = nusc.sample[i * step]
        out_path = os.path.join(args.out, f'radar_bev_{i:02d}_sweeps{args.nsweeps}.png')
        n_in, n_tot, n_veh = plot_sample(nusc, sample, args.nsweeps, out_path,
                                         cameras=args.cameras)
        print(f'{out_path}  {n_in:5d}/{n_tot:5d} points in grid  {n_veh:3d} vehicles')


if __name__ == '__main__':
    main()
