import torch

from hydra.utils import instantiate
from omegaconf import OmegaConf, DictConfig
from torchmetrics import MetricCollection
from pathlib import Path

from .model.model_module import ModelModule
from .data.data_module import DataModule
from .losses import MultipleLoss

from collections.abc import Callable
from typing import Tuple, Dict, Optional


# Parameter prefixes that a camera-only checkpoint legitimately does not carry:
# the radar branch, which is freshly initialised by construction. 'gate.' joined
# the list for the W4 gated-fusion row. Keep it minimal -- it is what stops a
# prefix rename from silently loading nothing. Exported because
# scripts/test_fusion_wiring.py asserts against it, and a second copy of this
# list went stale the moment W4 added to it.
FRESH_PREFIXES = ('radar_encoder.', 'fusion.', 'gate.')


def setup_config(cfg: DictConfig, override: Optional[Callable] = None):
    OmegaConf.set_struct(cfg, False)

    if override is not None:
        override(cfg)

    OmegaConf.resolve(cfg)
    OmegaConf.set_struct(cfg, True)

    save_dir = Path(cfg.experiment.save_dir)
    save_dir.mkdir(parents=False, exist_ok=True)

def setup_network(cfg: DictConfig):
    return instantiate(cfg.model)


def setup_model_module(cfg: DictConfig) -> ModelModule:
    backbone = setup_network(cfg)
    loss_func = MultipleLoss(instantiate(cfg.loss))
    metrics = MetricCollection({k: v for k, v in instantiate(cfg.metrics).items()}, compute_groups=False)

    model_module = ModelModule(backbone, loss_func, metrics,
                               cfg.optimizer, cfg.scheduler,
                               cfg=cfg,
                               val_only=cfg.val_only,
                               freeze=cfg.freeze,
                               lr_scale=cfg.get('lr_scale'))

    return model_module


def setup_data_module(cfg: DictConfig) -> DataModule:
    return DataModule(cfg.data.dataset, cfg.data, cfg.loader)


def setup_viz(cfg: DictConfig) -> Callable:
    return instantiate(cfg.visualization)


def setup_experiment(cfg: DictConfig) -> Tuple[ModelModule, DataModule, Callable]:
    # The radar channel list (data config) and the encoder's input width (model
    # config) are separate Hydra groups. Disagreement is a shape error at best
    # and 2000 wasted steps at worst, so check it before anything is built.
    radar = cfg.data.get('radar', {})
    if radar.get('enabled') and cfg.model.get('radar_encoder') is not None:
        n = len(radar.get('channels', [0, 1, 2, 3, 4]))
        assert n == cfg.model.radar_encoder.inC, (
            f"radar.channels selects {n} channels but radar_encoder.inC={cfg.model.radar_encoder.inC}")

    # data.image.h/w reaches the model (backbone input size, and img_h/img_w in
    # get_pixel_coords_3d); img_params.final_dim reaches the loader. Switching
    # resolution means changing both, and changing only one is silent: the
    # backbone is fully convolutional so it accepts any size, and
    # get_pixel_coords_3d then spreads the feature grid over the *old* pixel
    # extent, unprojecting every ray at the wrong scale. No shape error, no
    # warning, just a worse number. `data/img_params=scale_0_5` on its own is
    # exactly this mistake.
    final_h, final_w = cfg.data.img_params.final_dim
    assert (final_h, final_w) == (cfg.data.image.h, cfg.data.image.w), (
        f"img_params.final_dim is {[final_h, final_w]} but data.image is "
        f"[{cfg.data.image.h}, {cfg.data.image.w}] -- set both, e.g. "
        f"data/img_params=scale_0_5 data.image.h={final_h} data.image.w={final_w}")

    model_module = setup_model_module(cfg)
    data_module = setup_data_module(cfg)
    viz_fn = setup_viz(cfg)

    return model_module, data_module, viz_fn


def load_backbone(checkpoint_path: str, prefix: str = 'backbone', device=torch.device('cpu'), backbone=None):
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    state_dict = remove_prefix(checkpoint['state_dict'], prefix)

    if backbone is None:
        cfg = DictConfig(checkpoint['hyper_parameters'])
        cfg = OmegaConf.to_object(checkpoint['hyper_parameters'])
        cfg = DictConfig(cfg)
        backbone = setup_network(cfg)

    del_key = []
    for k in state_dict:
        if 'loss_func' in k and 'weight' in k:
            del_key.append(k)
    for k in del_key:
        del state_dict[k]
        
    backbone.load_state_dict(state_dict)

    return backbone

def init_from_checkpoint(backbone, checkpoint_path, device=torch.device('cpu')):
    """Load camera-path weights into an already-built (possibly fusion) model.

    Unlike load_backbone, this fills the model you pass in rather than rebuilding
    one from the checkpoint's config -- the checkpoint predates the radar branch
    and its config would construct a camera-only model.
    """
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    state_dict = remove_prefix(checkpoint['state_dict'], 'backbone')
    for k in [k for k in state_dict if 'loss_func' in k and 'weight' in k]:
        del state_dict[k]

    missing, unexpected = backbone.load_state_dict(state_dict, strict=False)

    allowed = FRESH_PREFIXES
    unexpected = [k for k in unexpected if not k.startswith(allowed)]
    bad_missing = [k for k in missing if not k.startswith(allowed)]
    if unexpected or bad_missing:
        raise RuntimeError(
            f'checkpoint does not match the model.\n'
            f'  missing (not radar/fusion): {bad_missing[:10]}\n'
            f'  unexpected: {unexpected[:10]}')
    return missing


def remove_prefix(state_dict: Dict, prefix: str) -> Dict:
    result = dict()

    for k, v in state_dict.items():
        tokens = k.split('.')

        if tokens[0] == prefix:
            tokens = tokens[1:]

        key = '.'.join(tokens)
        result[key] = v

    return result