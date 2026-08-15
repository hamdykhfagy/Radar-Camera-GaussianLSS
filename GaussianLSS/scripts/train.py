from pathlib import Path

import logging
import pytorch_lightning as pl
import hydra

from pytorch_lightning.strategies.ddp import DDPStrategy
from pytorch_lightning.callbacks import LearningRateMonitor, ModelCheckpoint, ModelSummary

from GaussianLSS.common import init_from_checkpoint, setup_config, setup_experiment, load_backbone
from GaussianLSS.callbacks.visualization_callback import VisualizationCallback
import torch
from omegaconf import OmegaConf

# os.environ['CUDA_LAUNCH_BLOCKING'] = '1'
log = logging.getLogger(__name__)

CONFIG_PATH = Path.cwd() / 'config'
CONFIG_NAME = 'config.yaml'

logging.getLogger('shapely').setLevel(logging.WARNING)

def maybe_resume_training(experiment):
    save_dir = Path(experiment.save_dir).resolve() 
    checkpoints = list(save_dir.glob(f'**/{experiment.uuid}/checkpoints/*.ckpt'))

    log.info(f'Searching {save_dir}.')

    if not checkpoints:
        return None

    log.info(f'Found {checkpoints[-1]}.')
    
    return checkpoints[-1]


@hydra.main(version_base="1.3", config_path=str(CONFIG_PATH), config_name=CONFIG_NAME)
def main(cfg):
    torch.set_float32_matmul_precision('high')
    setup_config(cfg)
    if cfg.experiment.get("seed"):
        pl.seed_everything(cfg.experiment.seed, workers=True)
    Path(cfg.experiment.save_dir).mkdir(exist_ok=True, parents=False)

    # Create and load model/data
    model_module, data_module, viz_fn = setup_experiment(cfg)

    # Optionally load model
    ckpt_path = maybe_resume_training(cfg.experiment)

    if ckpt_path is not None:
        model_module.backbone = load_backbone(ckpt_path)
    elif cfg.init_from is not None:
        fresh = init_from_checkpoint(model_module.backbone, cfg.init_from)
        log.info(f'Initialised from {cfg.init_from}: freshly initialised {sorted(fresh)}')
    
    # Loggers and callbacks
    logger = pl.loggers.WandbLogger(project=cfg.experiment.project,
                                    save_dir=cfg.experiment.save_dir,
                                    id=cfg.experiment.uuid,
                                    # resume="never",
                                    )
    # Two checkpoints, honestly named (W7).
    #
    # Until now this was a single callback writing `last.ckpt` while monitoring
    # val/metrics/mIoU -- so the file every doc, repro command and provenance row
    # calls "last" was in fact the *best* one, and no run in this repo has ever
    # saved the weights training actually ended with. Worse, it is selected on
    # val/metrics/mIoU, which is also the reporting split: R11 and R12 peaked at
    # different steps (14,065 and 21,098 of 28,000), so that selection advantage
    # does not cancel in the delta.
    #
    # `best.ckpt` keeps the old behaviour for continuity with R1-R13.
    # `final.ckpt` is the end-of-training state, chosen by no metric at all, and
    # is what the seed table should report -- the convergence curves are flat
    # enough (0.18 IoU of spread on the control) that it costs ~0.3 IoU and
    # removes the objection entirely.
    best_ckpt = ModelCheckpoint(
        save_weights_only=True,
        filename='best',
        monitor='val/metrics/mIoU',
        mode='max',
    )
    final_ckpt = ModelCheckpoint(save_weights_only=True, save_top_k=0, save_last=True)
    final_ckpt.CHECKPOINT_NAME_LAST = 'final'

    callbacks = [
        ModelSummary(max_depth=2),
        LearningRateMonitor(logging_interval='epoch'),
        best_ckpt,
        final_ckpt,

        VisualizationCallback(viz_fn, cfg.experiment.log_image_interval)
    ]

    # Traind
    trainer = pl.Trainer(logger=logger,
                         callbacks=callbacks,
                         strategy=DDPStrategy(),
                         **cfg.trainer)
    if trainer.global_rank == 0:
        cfg = OmegaConf.to_container(cfg, resolve=True)
        logger.experiment.config.update(cfg)
        
    trainer.fit(model_module, datamodule=data_module, ckpt_path=ckpt_path)


if __name__ == '__main__':
    main()
