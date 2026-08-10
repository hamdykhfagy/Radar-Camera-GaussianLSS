"""W2 step 7: radar-vs-GT overlays taken from the dataloader, with augmentation on.

The W1 overlay (plot_radar_bev.py) draws raw returns straight from the devkit.
This one draws exactly what the model will be fed -- cached, augmented,
rasterized, normalized -- because the augmented training sample is the case that
can silently break, and the un-augmented one always looked fine.

Each panel is one training sample: GT vehicle footprints in grey, radar
occupancy in colour, ego at the centre facing up. Radar should sit on and around
the grey shapes. The per-panel jitter is the size of the random ego-frame
translation that both were moved by; the two agreeing at 20-30 m of jitter is
the evidence that matters.

    python scripts/plot_radar_loader.py --samples 20
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from hydra import compose, initialize_config_dir
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from omegaconf import OmegaConf
from scipy.ndimage import binary_dilation

REPO = Path(__file__).resolve().parent.parent
PACKAGE = REPO / 'GaussianLSS'
sys.path.insert(0, str(PACKAGE))

from GaussianLSS.data.data_module import DataModule  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--version', default='v1.0-mini')
    parser.add_argument('--samples', type=int, default=20)
    parser.add_argument('--no-augment', dest='augment', action='store_false',
                        help='draw the un-augmented case instead')
    parser.add_argument('--out', default=str(REPO / 'results/figures/radar_loader_overlay.png'))
    args = parser.parse_args()

    with initialize_config_dir(config_dir=str(PACKAGE / 'config'), version_base="1.3"):
        cfg = compose(config_name='config', overrides=['+experiment=GaussianLSS'])
    OmegaConf.set_struct(cfg, False)
    cfg.data.version = args.version
    cfg.data.dataset_dir = str(PACKAGE / 'data/nuscenes')
    cfg.data.labels_dir = str(PACKAGE / 'data/nuscenes/labels')
    cfg.data.augment_img = False
    cfg.data.augment_bev = args.augment
    cfg.data.radar = {'enabled': True, 'nsweeps': 5, 'normalize': True}
    cfg.loader.num_workers = 0
    cfg.loader.train_batch_size = 4

    dm = DataModule(cfg.data.dataset, cfg.data, cfg.loader)
    loader = dm.train_dataloader(shuffle=False)

    panels = []
    for batch in loader:
        jitter = np.abs(batch['bev_augm'].numpy() - np.eye(4)).max(axis=(1, 2))
        for i in range(batch['radar'].shape[0]):
            panels.append((batch['radar'][i, 0].numpy(),
                           batch['vehicle'][i, 0].numpy(),
                           float(jitter[i])))
            if len(panels) >= args.samples:
                break
        if len(panels) >= args.samples:
            break

    cols = 5
    rows = int(np.ceil(len(panels) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.1 * cols, 3.2 * rows))
    for ax, (radar, vehicle, jitter) in zip(np.ravel(axes), panels):
        ax.set_facecolor('white')
        ax.imshow(np.ma.masked_where(vehicle <= 0.5, vehicle),
                  cmap=ListedColormap(['#9aa0a6']), vmin=0, vmax=1, interpolation='nearest')
        # A radar return occupies a single 0.5 m cell, which is roughly invisible
        # at this figure size -- dilate purely for legibility.
        occupied = binary_dilation(radar != 0, iterations=1)
        ax.imshow(np.ma.masked_where(~occupied, occupied),
                  cmap=ListedColormap(['#d81b60']), vmin=0, vmax=1, interpolation='nearest')
        # Ego sits at the grid centre, facing up the image (+x). See get_view_matrix.
        h, w = vehicle.shape
        ax.plot(w / 2, h / 2, marker='^', color='black', markersize=7)
        ax.set_title(f'jitter {jitter:.1f} m', fontsize=9)
        ax.set_xticks([]); ax.set_yticks([])
    for ax in np.ravel(axes)[len(panels):]:
        ax.axis('off')

    state = 'augmented' if args.augment else 'un-augmented'
    fig.suptitle(f'Radar occupancy over GT vehicles -- {state} training samples, {args.version}',
                 fontsize=13)
    fig.legend(handles=[Patch(color='#9aa0a6', label='GT vehicle'),
                        Patch(color='#d81b60', label='radar return (dilated 1 cell)')],
               loc='lower center', ncol=2, frameon=False, fontsize=10)
    fig.tight_layout(rect=[0, 0.02 + 0.01 * rows, 1, 1])
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=110, bbox_inches='tight')
    print(f'{len(panels)} panels -> {args.out}')


if __name__ == '__main__':
    main()
