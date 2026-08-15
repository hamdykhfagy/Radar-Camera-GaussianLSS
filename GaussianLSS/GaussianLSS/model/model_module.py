import torch
import pytorch_lightning as pl
import torch.distributed as dist
import json

class ModelModule(pl.LightningModule):
    def __init__(self, backbone, loss_func, metrics, optimizer_args, scheduler_args=None, cfg=None, val_only=False, freeze = (), lr_scale=None):
        super().__init__()

        self.save_hyperparameters(
            cfg,
            ignore=['loss_func', 'metrics', 'scheduler_args','val_only'],
            logger=False,
        )
        
        self.backbone = backbone
        self.frozen = [getattr(self.backbone, layer) for layer in freeze]
        for freeze_layer in self.frozen:
            freeze_layer.requires_grad_(False)
        self.loss_func = loss_func
        self.metrics = metrics
        self.val_only = val_only
        self.optimizer_args = optimizer_args
        self.scheduler_args = scheduler_args
        self.lr_scale = dict(lr_scale) if lr_scale else {}

    def forward(self, batch):
        return self.backbone(batch)

    def shared_step(self, batch, prefix='', on_step=False, return_output=True):
        pred = self(batch)
        loss, loss_details, weights = self.loss_func(pred, batch)
        if self.metrics is not None:
            if prefix == 'train':
                if not self.val_only:
                    self.metrics.update(pred, batch)
           
            else:
                self.metrics.update(pred, batch)
                
        if self.trainer is not None:
            self.log(f'{prefix}/loss', loss.detach(), on_step=on_step, on_epoch=True, logger=True)
            self.log_dict({f'{prefix}/loss/{k}': v.detach() for k, v in loss_details.items()},
                          on_step=on_step, on_epoch=True,logger=True)
            if self.training and weights:
                self.log_dict({f'{prefix}/weights/{k}': v.detach() for k, v in weights.items()},
                        on_step=on_step, on_epoch=True,logger=True)

            if 'num_gaussians' in pred:
                self.log(f'{prefix}/num_gaussians', pred['num_gaussians'], on_step=on_step, on_epoch=True, logger=True)

            # Follows num_gaussians: the model reports it, this logs it. Read
            # per condition split at eval, it answers whether the gate opens
            # wider at night -- i.e. whether the model learned *when* to trust
            # radar, not merely that it does. Absent unless gated_fusion=true.
            if 'gate_mean' in pred:
                self.log(f'{prefix}/gate_mean', pred['gate_mean'], on_step=on_step, on_epoch=True, logger=True)
            
        # Used for visualizations
        if return_output:
            return {'loss': loss, 'batch': batch, 'pred': pred}

        return {'loss': loss}

    def training_step(self, batch, batch_idx):
        return self.shared_step(batch, 'train', on_step = True,
                                return_output = batch_idx % self.hparams.experiment.log_image_interval == 0)

    def validation_step(self, batch, batch_idx):
        return self.shared_step(batch, 'val', on_step = False,
                                return_output = batch_idx % self.hparams.experiment.log_image_interval == 0)

    def on_validation_start(self) -> None:
        if not self.val_only:
            self._log_epoch_metrics('train')
        # self._enable_dataloader_shuffle(self.trainer.val_dataloaders)

    def on_validation_epoch_end(self): # validation_epoch_end
        self._log_epoch_metrics('val')

    def _log_epoch_metrics(self, prefix: str):
        """
        lightning is a little odd - it goes

        on_train_start
        ... does all the training steps ...
        on_validation_start
        ... does all the validation steps ...
        on_validation_epoch_end
        on_train_epoch_end
        """ 
        metrics = self.metrics.compute()
        ious = list()
        for key, value in metrics.items():
            if isinstance(value, dict):
                for subkey, val in value.items():
                    # print(f'{prefix}/metrics/{key}{subkey}: {val}')
                    self.log(f'{prefix}/metrics/{key}{subkey}', val, on_epoch=True, logger=True)
            else:
                # mIoU averages the headline per-class IoUs only. IoUMetric also
                # emits 'IoU_<key>@<threshold>' rows; folding those in would
                # average a class with three views of itself.
                if key.startswith('IoU_') and '@' not in key:
                    ious.append(value)
                self.log(f'{prefix}/metrics/{key}', value, on_epoch=True, logger=True)

        self.log(f'{prefix}/metrics/mIoU', torch.stack(ious).mean(), on_epoch=True, logger=True)
        self.metrics.reset()


    def _enable_dataloader_shuffle(self, dataloaders):
        """
        HACK for https://github.com/PyTorchLightning/pytorch-lightning/issues/11054
        """
        for v in dataloaders:
            v.sampler.shuffle = True
            v.sampler.set_epoch(self.current_epoch)

    def param_groups(self):
        """AdamW parameter groups, and the per-group peak LR OneCycle needs.

        Without `lr_scale` this is one group at optimizer.lr -- bit-for-bit what
        every run through W7 did, so R1-R13 stay reproducible.

        With it, the named submodules of the backbone train at `lr * scale`.
        Stage 2a is the reason: unfreezing the decoder hands 3e-4 to 5.7M weights
        that have been converged for 50 epochs, and the head-refresh penalty
        already measured at both scales (R4 0.54 below R2, R11 0.63 below R2) is
        what that does to a converged component on a short schedule -- at ~10x
        the parameter count. A Stage 2a that damaged both arms would read as
        "unfreezing does not help" when it was an LR bug, and both arms moving
        together is exactly the failure a matched control cannot catch.

        Returns (groups, max_lrs) with the unscaled group first.
        """
        base_lr = self.optimizer_args['lr']

        groups, max_lrs, claimed = [], [], {}
        for name, factor in self.lr_scale.items():
            module = getattr(self.backbone, name, None)
            assert module is not None, (
                f"lr_scale names '{name}', which is not a submodule of the model "
                f"(have: {[k for k, _ in self.backbone.named_children()]})")

            params = [p for p in module.parameters() if p.requires_grad]
            # A frozen module in lr_scale is always a mistake and a silent one:
            # the group would be empty, the scale would apply to nothing, and the
            # run would look like Stage 2a while training exactly Stage 1.
            assert params, (
                f"lr_scale scales '{name}' but none of its parameters require "
                f"grad -- it is in the freeze list, so the scale would do nothing")

            for p in params:
                other = claimed.get(id(p))
                assert other is None, (
                    f"'{name}' and '{other}' share parameters; lr_scale groups "
                    f"must be disjoint, so do not scale a module and its parent")
                claimed[id(p)] = name

            groups.append({'params': params, 'lr': base_lr * factor})
            max_lrs.append(base_lr * factor)

        rest = [p for p in self.backbone.parameters()
                if p.requires_grad and id(p) not in claimed]
        rest += [p for p in self.loss_func.parameters() if p.requires_grad]
        assert rest, 'every trainable parameter is in an lr_scale group'

        return [{'params': rest, 'lr': base_lr}] + groups, [base_lr] + max_lrs

    def configure_optimizers(self, disable_scheduler=False):
        groups, max_lrs = self.param_groups()

        optimizer = torch.optim.AdamW(groups, **self.optimizer_args)

        if disable_scheduler or self.scheduler_args is None:
            scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda lr: 1)
        else:
            scheduler_args = dict(self.scheduler_args)
            if len(groups) > 1:
                # OneCycleLR takes max_lr per group; a scalar would silently give
                # every group the unscaled peak and undo the whole mechanism.
                scheduler_args['max_lr'] = max_lrs
            scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, **scheduler_args)

        return [optimizer], [{'scheduler': scheduler, 'interval': 'step'}]

    def train(self, mode=True):
        """Keep frozen submodules in eval mode on every path lightning uses.

        `requires_grad_(False)` stops gradients, not BatchNorm running statistics
        -- those update whenever the module is in train mode, with no gradient
        and no warning. `on_train_epoch_start` was the guard against that, but it
        only fires at epoch boundaries, and lightning calls `.train()` on the
        whole module again after *every* validation loop. With
        val_check_interval 0.5 (W6) or 0.25 (Stage 2a), the frozen backbone and
        neck were therefore back in train mode for most of training.

        Measured on the four full-scale checkpoints: **zero** learnable tensors
        in backbone or neck moved -- freezing worked, and the single-variable
        claim holds -- but 172 BatchNorm buffers did, and they moved *differently*
        in the two arms. That is why `val/num_gaussians`, which W3 used as
        evidence that the camera path had not moved, reads 4407.9 for R11 and
        4369.7 for R12 instead of one shared number.

        Overriding `train` rather than adding another hook is deliberate: it
        catches whichever call lightning makes, including ones added by a future
        version, instead of enumerating the ones known today.
        """
        super().train(mode)
        if mode:
            for freeze_layer in self.frozen:
                freeze_layer.eval()
        return self

    def on_train_epoch_start(self):
        for freeze_layer in self.frozen:
            freeze_layer.eval()
        fusion = getattr(self.backbone, 'fusion', None)
        if fusion is not None:
            # The conv sees cat([camera, radar]) on the input axis, so splitting the
            # weight norm in half separates "radar is being used" from "camera
            # features are being rescaled". Only the radar half answers the question
            # the ablation is about.
            camera, radar = fusion.weight.chunk(2, dim=1)
            self.log('fusion/w_norm_camera', camera.norm(), on_epoch=True, logger=True)
            self.log('fusion/w_norm_radar', radar.norm(), on_epoch=True, logger=True)

        gate = getattr(self.backbone, 'gate', None)
        if gate is not None:
            self.log('fusion/gate_w_norm', gate.weight.norm(), on_epoch=True, logger=True)
            self.log('fusion/gate_bias', gate.bias.mean(), on_epoch=True, logger=True)

    def on_before_optimizer_step(self, optimizer):
        fusion = getattr(self.backbone, 'fusion', None)
        if fusion is not None and fusion.weight.grad is not None:
            self.log('fusion/grad_norm', fusion.weight.grad.norm())
