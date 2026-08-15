import torch
import pytorch_lightning as pl
import numpy as np

from . import get_dataset_module_by_name

# Fixed so the permutation is identical across R3's three seeds — a moving
# permutation would confound seed variance with donor variance.
RADAR_SHUFFLE_SEED = 4242

class DataModule(pl.LightningDataModule):
    def __init__(self, dataset: str, data_config: dict, loader_config: dict):
        super().__init__()
        self.get_data = get_dataset_module_by_name(dataset).get_data

        self.data_config = data_config
        self.loader_config = loader_config

    def get_split(self, split, *, stage='val', loader=True, shuffle=False):
        # stage, not the split's name, decides whether augmentation is on: a
        # custom train split (an overfit subset, an ablation slice) is still
        # training.
        datasets = self.get_data(split=split, stage=stage, **self.data_config)

        # Before the `loader` early-return: the qualitative/notebook paths build
        # their own DataLoader from these datasets, and installing the donor map
        # only on the loader branch would let them run an "ablation" that
        # silently served unshuffled radar.
        radar = self.data_config.get('radar', {})
        if radar.get('ablate', 'none') != 'none':
            assert radar.get('enabled'), f"radar.ablate={radar['ablate']!r} set but radar.enabled is False"
            assert stage == 'val', f"radar.ablate={radar['ablate']!r} is val-only, got {stage!r}"
            assert radar['ablate'] in ('shuffle', 'zero'), f"unknown radar.ablate={radar['ablate']!r}"

        if radar.get('ablate', 'none') == 'shuffle':
            # A derangement needs somewhere to send each scene, so a one-scene
            # split has no valid permutation and would spin here forever.
            assert len(datasets) > 1, f"radar.ablate='shuffle' needs >1 scene, split {split!r} has {len(datasets)}"

            rng = np.random.default_rng(RADAR_SHUFFLE_SEED)
            order = rng.permutation(len(datasets))
            while any(order == np.arange(len(datasets))):      # no scene donates to itself
                order = rng.permutation(len(datasets))

            donor = {}
            for d, k in zip(datasets, order):
                src = datasets[k].samples
                for j, s in enumerate(d.samples):
                    donor[s['token']] = (src[j % len(src)]['scene'], src[j % len(src)]['token'])

            # get_data builds one LoadDataTransform shared by every scene, so
            # this reaches all of them.
            datasets[0].transform.radar_donor = donor

        if not loader:
            return datasets

        dataset = torch.utils.data.ConcatDataset(datasets)

        loader_config = dict(self.loader_config)

        # torch rejects a non-None prefetch_factor when there is no worker to
        # prefetch with, so num_workers=0 needs it cleared, not set.
        if loader_config['num_workers'] == 0:
            loader_config['prefetch_factor'] = None

        batch_size = loader_config[f"{stage}_batch_size"]
        del loader_config["train_batch_size"]
        del loader_config["val_batch_size"]

        return torch.utils.data.DataLoader(dataset, shuffle=shuffle, batch_size=batch_size, **loader_config)

    def train_dataloader(self, shuffle=True):
        # Read from config, never hardcoded -- the same rule the BEV grid follows.
        # Stage 2a fits on `train_fit` and monitors `train_sel`, so that no
        # checkpoint is selected on the split it is reported on; leaving 'train'
        # literal here would have made that a two-line patch every time instead
        # of a config key. See scripts/make_selection_split.py.
        return self.get_split(self.data_config.get('train_split', 'train'),
                              stage='train', loader=True, shuffle=shuffle)

    def val_dataloader(self, shuffle=False):
        return self.get_split(self.data_config.get('val_split', 'val'), stage='val', loader=True, shuffle=shuffle)
