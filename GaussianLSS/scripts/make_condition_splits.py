import hydra
import json

from pathlib import Path
from GaussianLSS.common import setup_config
from GaussianLSS.data.common import get_split
from GaussianLSS.data import common as data_common

SPLITS_DIR = Path(data_common.__file__).parent / 'splits' / 'nuscenes'  # just a consistent way to get the splits dir, the same as data_common.get_split retrieves from


def setup(cfg):
    # Don't change these
    project_root = Path(hydra.utils.get_original_cwd())
    cfg.data.dataset_dir = project_root / cfg.data.dataset_dir


def load_scene_descriptions(scenes):
    scene_descriptions = {}
    for scene in scenes:
        scene_descriptions[scene['name']] = scene['description'].lower()
    return scene_descriptions


def bucket_scenes(val_split, scene_descriptions):
    rain = []
    night = []
    day_clear = []

    for scene in val_split:
        scene_is_rainy = False
        scene_is_night = False
        description = scene_descriptions[scene]
        if 'rain' in description:  # counts 'after rain' scenes as rain; see DECISIONS.md
            rain.append(scene)
            scene_is_rainy = True
        if 'night' in description:
            night.append(scene)
            scene_is_night = True
        if not scene_is_rainy and not scene_is_night:
            day_clear.append(scene)

    return {'rain': rain, 'night': night, 'day_clear': day_clear}


@hydra.main(version_base="1.3", config_path=str(Path.cwd() / 'config'), config_name='config.yaml')
def main(cfg):
    """
    input: cfg.data.dataset_dir and cfg.data.version locate scene.json; the base
        split follows from the version ('val', or 'mini_val' on v1.0-mini).
    output: up to three files in GaussianLSS/data/splits/nuscenes/ (resolved
        relative to the package, not the working directory), named
        {split}_rain.txt, {split}_night.txt, {split}_day_clear.txt.
    invariant: every bucket is a subset of the base split; rain and night may
        overlap; day-clear is exactly the complement of their union, so the
        three together reconstruct the base split.
    """
    setup_config(cfg, setup)

    split = 'val'
    if cfg.data.version == 'v1.0-mini':
        split = f'mini_{split}'
    val_split = get_split(split, 'nuscenes')
    scenes = json.loads((cfg.data.dataset_dir / cfg.data.version / 'scene.json').read_text())
    scene_descriptions = load_scene_descriptions(scenes)

    if len(val_split) == 0:
        raise ValueError(f'No scenes found in split {split}')

    for scene in val_split:
        if scene not in scene_descriptions:
            raise ValueError(f'Scene {scene} not found in {cfg.data.version}/scene.json')

    val_splits = bucket_scenes(val_split, scene_descriptions)
    print(f'Split {split}: {len(val_split)} scenes')

    for split_name, split_scenes in val_splits.items():
        print(f'  {split_name}: {len(split_scenes)} scenes')
        for scene in split_scenes[:3]:
            print(f'    {scene}: {scene_descriptions[scene]}')

    for split_name, split_scenes in val_splits.items():
        if len(split_scenes) == 0:
            print(f'Warning: No scenes found for split {split_name}')
            continue
        split_file = SPLITS_DIR / f'{split}_{split_name}.txt'
        split_file.write_text('\n'.join(split_scenes) + '\n')
        print(f'Wrote {len(split_scenes)} scenes to {split_file}')


if __name__ == '__main__':
    main()
