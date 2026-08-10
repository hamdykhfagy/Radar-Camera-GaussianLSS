import torch
import pytorch_lightning as pl

from . import get_dataset_module_by_name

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
        return self.get_split('train', stage='train', loader=True, shuffle=shuffle)

    def val_dataloader(self, shuffle=False):
        return self.get_split(self.data_config.get('val_split', 'val'), stage='val', loader=True, shuffle=shuffle)
