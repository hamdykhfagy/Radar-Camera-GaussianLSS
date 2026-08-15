"""W3: mechanical assertions on the radar fusion wiring. No dataset required.

The fusion model is the camera-only model plus a branch that must contribute
*nothing* at initialisation (D2: zero-init 1x1 conv on a residual) and must be
standing on the baseline's pretrained weights (D4 Stage 1). Both properties are
invisible at training time: a fusion branch that quietly destroys the camera
features still trains, and a checkpoint that silently failed to load still
trains -- both just produce a worse number, days later, with no indication that
the cause was wiring rather than radar being unhelpful. Since "radar did not
help" is a result this project is prepared to report (cut-line C2), a wiring bug
that masquerades as that result is the single most expensive failure available
this week.

These checks run on synthetic tensors in seconds. Run them after touching
GaussianLSS.forward, RadarEncoder, the freeze list, or init_from_checkpoint.

    python scripts/test_fusion_wiring.py

Requires CUDA: the Gaussian rasteriser has no CPU implementation.

A note on tolerances. The rasteriser accumulates with atomics, so two forward
passes over identical input are not bit-identical. Every comparison here is
therefore made against that run-to-run noise, measured on the spot, rather than
against a hardcoded epsilon that would need re-tuning on the rented A100 in W5.
Each equality test is paired with a negative control, so a test cannot pass by
comparing two things that are trivially equal.
"""
import sys
from pathlib import Path

import torch
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from omegaconf import OmegaConf

REPO = Path(__file__).resolve().parent.parent
PACKAGE = REPO / 'GaussianLSS'
sys.path.insert(0, str(PACKAGE))

from GaussianLSS.common import (FRESH_PREFIXES, init_from_checkpoint,  # noqa: E402
                                load_backbone, setup_model_module)

CONFIG_DIR = PACKAGE / 'config'
CHECKPOINT = PACKAGE / 'checkpoints' / 'effb4_224_480_2.ckpt'

# Small but honest: 6 cameras is what the model always sees, and the BEV grid is
# fixed at 200x200 by the rasteriser regardless.
BATCH, CAMERAS = 1, 6
SEED = 2025


def config(experiment):
    """Compose a config the way scripts/train.py would, minus the hydra runtime."""
    with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base='1.3'):
        cfg = compose('config.yaml', overrides=[
            f'+experiment={experiment}',
            # ${hydra:runtime.cwd} is unresolvable outside a hydra job; nothing
            # under test reads save_dir, so any concrete path will do.
            f'experiment.save_dir={REPO}/logs',
        ])
    OmegaConf.set_struct(cfg, False)
    OmegaConf.resolve(cfg)
    OmegaConf.set_struct(cfg, True)
    return cfg


def make_batch(cfg, device, radar='random'):
    """A synthetic batch with the keys GaussianLSS.forward reads.

    The values are meaningless -- these tests compare models to each other on
    identical input, so only the shapes and the invertibility of lidar2img
    matter. Using real data here would make the suite depend on nuScenes being
    present and would not test anything extra.
    """
    g = torch.Generator(device='cpu').manual_seed(SEED)
    h, w = cfg.data.image.h, cfg.data.image.w

    # A plain pinhole with identity extrinsics. get_pixel_coords_3d inverts
    # this, so it has to be non-singular; beyond that its content is irrelevant.
    lidar2img = torch.eye(4)
    lidar2img[0, 0] = lidar2img[1, 1] = 400.0     # focal
    lidar2img[0, 2], lidar2img[1, 2] = w / 2, h / 2

    batch = {
        'image': torch.rand((BATCH, CAMERAS, 3, h, w), generator=g),
        'lidar2img': lidar2img.repeat(BATCH, CAMERAS, 1, 1),
    }
    # Channel count from the config, never transcribed -- the same rule the BEV
    # grid follows. This read 5 until the W4 freeze moved the frozen config to
    # channels [0, 1, 4] and inC 3, which left every check in this file failing
    # on a shape error rather than on anything it was written to test.
    shape = (BATCH, len(cfg.data.radar.channels), cfg.data.bev.h, cfg.data.bev.w)
    if radar == 'random':
        batch['radar'] = torch.rand(shape, generator=g)
    elif radar == 'zeros':
        batch['radar'] = torch.zeros(shape)
    else:
        raise ValueError(radar)

    return {k: v.to(device) for k, v in batch.items()}


@torch.no_grad()
def predict(model, batch):
    """Concatenated logits over every head output, for comparison."""
    return torch.cat([v.flatten() for _, v in sorted(model(batch).items())
                      if isinstance(v, torch.Tensor) and v.dim() == 4])


def max_abs_diff(a, b):
    return (a - b).abs().max().item()


def rasteriser_noise(model, batch):
    """Run-to-run difference on identical input: the floor for every comparison.

    The rasteriser is not deterministic, so this is not zero, and asserting
    bit-equality anywhere below would produce a flaky suite.
    """
    return max_abs_diff(predict(model, batch), predict(model, batch))


def check_fusion_is_identity_at_init(device):
    """D2: at initialisation the fusion model must equal the camera-only model.

    The zero-init 1x1 conv on a residual (x + fusion(cat(x, r))) makes the radar
    branch contribute exactly zero at step 0, so Stage 1 starts from the
    baseline's behaviour rather than from a shock to a pretrained decoder that
    has never seen a perturbed BEV map.

    Tested three ways on one model, so no weight-copying can confound it:
    against a different radar input, and against routing around fusion
    entirely. A plain `x = fusion(cat(...))` without the residual would pass a
    naive version of the first check -- both outputs would be zero -- so the
    negative control below asserts the output is not degenerate.
    """
    cfg = config('GaussianLSSFusion')
    model = instantiate(cfg.model).to(device).eval()

    assert model.radar_encoder is not None, 'fusion config built a model with no radar branch'
    assert model.fusion.weight.abs().sum() == 0, 'fusion conv weight is not zero-initialised'
    assert model.fusion.bias.abs().sum() == 0, 'fusion conv bias is not zero-initialised'

    zeros = make_batch(cfg, device, radar='zeros')
    random = make_batch(cfg, device, radar='random')

    noise = rasteriser_noise(model, zeros)
    baseline = predict(model, zeros)

    # 1. Radar input must not reach the output at all.
    drift = max_abs_diff(baseline, predict(model, random))
    assert drift <= noise, (
        f'radar changed the output at init by {drift:.3e} (rasteriser noise {noise:.3e}). '
        'The fusion conv is not zero, or the residual is missing.')

    # 2. And that must be because fusion is a no-op, not because the model is
    #    dead. Detaching the radar branch routes around fusion entirely.
    model.radar_encoder = None
    camera_only = predict(model, random)
    drift = max_abs_diff(baseline, camera_only)
    assert drift <= noise, (
        f'fusion path and camera-only path differ by {drift:.3e} at init '
        f'(rasteriser noise {noise:.3e})')

    # 3. Negative control: the outputs above are real, not a uniform zero map
    #    that would make every comparison pass vacuously.
    assert camera_only.std() > 1e-4, (
        'model output is degenerate, so the equality checks above prove nothing')

    print(f'  fusion is identity at init          (noise floor {noise:.2e})')


def check_init_from_checkpoint(device):
    """D4 Stage 1: the fusion model must actually inherit the baseline weights.

    init_from_checkpoint fills an already-built model with strict=False, because
    the camera-only checkpoint has no radar_encoder.* or fusion.* keys. That
    same leniency would let a prefix mismatch load *nothing* and train on a
    frozen random backbone, so this asserts the load was total: the fusion model
    must produce the baseline's output, and the only freshly initialised
    parameters must be the radar branch.
    """
    if not CHECKPOINT.exists():
        print(f'  SKIP init_from: no checkpoint at {CHECKPOINT}')
        return

    cfg = config('GaussianLSSFusion')
    fusion = instantiate(cfg.model)
    fresh = init_from_checkpoint(fusion, CHECKPOINT)
    fusion = fusion.to(device).eval()

    # Everything not loaded must be the radar branch -- and the radar branch
    # must be in there, or `fresh` being empty would pass this vacuously.
    #
    # FRESH_PREFIXES is imported, not copied: the copy that used to live here
    # went stale the moment W4 added `gate.`, and failed the whole suite on a
    # legitimate model. Sharing the constant keeps the check pointed at what it
    # is for -- a *camera-path* key that failed to load.
    assert fresh, 'nothing was left uninitialised, so the radar branch is missing from the model'
    for key in fresh:
        assert key.startswith(FRESH_PREFIXES), \
            f'camera-path parameter {key} was not loaded from the checkpoint'

    baseline = load_backbone(CHECKPOINT).to(device).eval()
    batch = make_batch(cfg, device, radar='random')

    noise = rasteriser_noise(baseline, batch)
    drift = max_abs_diff(predict(baseline, batch), predict(fusion, batch))
    assert drift <= noise, (
        f'fusion model differs from the baseline it was initialised from by {drift:.3e} '
        f'(rasteriser noise {noise:.3e}). Weights did not transfer cleanly.')

    # Negative control: an untrained fusion model must NOT match the baseline.
    # Without this, a bug that made predict() return a constant would pass.
    untrained = instantiate(cfg.model).to(device).eval()
    drift = max_abs_diff(predict(baseline, batch), predict(untrained, batch))
    assert drift > noise, (
        'a randomly initialised model matches the pretrained baseline, so the '
        'comparison above is not measuring anything')

    print(f'  init_from inherits the baseline     ({len(fresh)} fresh radar/fusion tensors)')


def check_stage1_freezing():
    """D4 Stage 1: exactly radar encoder + fusion conv + head may train.

    configure_optimizers filters on requires_grad, so this set *is* what the
    optimizer will update. Asserting the module split rather than a parameter
    count keeps the test meaningful when the encoder width changes in W4.
    """
    cfg = config('GaussianLSSFusion')
    assert list(cfg.freeze) == ['backbone', 'neck', 'decoder'], \
        f'unexpected freeze list: {cfg.freeze}'

    model = setup_model_module(cfg).backbone

    # The gate is part of the fusion block when W4's gated_fusion is on, and
    # absent from the model entirely when it is off -- so the expected set is
    # read from the config rather than transcribed, for the same reason the
    # radar channel count above is.
    expected = {'radar_encoder', 'fusion', 'head'}
    if cfg.model.get('gated_fusion'):
        expected.add('gate')

    trainable = {name for name, module in model.named_children()
                 if any(p.requires_grad for p in module.parameters())}
    assert trainable == expected, \
        f'Stage 1 should train {sorted(expected)}, but trains {sorted(trainable)}'

    total = sum(p.numel() for p in model.parameters())
    frozen = sum(p.numel() for p in model.parameters() if not p.requires_grad)
    assert frozen > total / 2, 'most of the model should be frozen in Stage 1'

    print(f'  Stage-1 freezing is exact           '
          f'({(total - frozen) / 1e6:.2f}M of {total / 1e6:.2f}M trainable)')


def check_frozen_batchnorm_stays_eval():
    """requires_grad=False does not stop BatchNorm updating its running stats.

    Lightning calls .train() on the whole module at the start of every epoch,
    which would put the frozen camera path back into training mode and let its
    running mean/var drift for a full epoch -- silently, since no gradient is
    involved. ModelModule.on_train_epoch_start exists to undo that; this asserts
    it does, by simulating the sequence Lightning performs.
    """
    cfg = config('GaussianLSSFusion')
    module = setup_model_module(cfg)

    def assert_frozen_bn_in_eval(when):
        for name in cfg.freeze:
            for submodule in getattr(module.backbone, name).modules():
                if isinstance(submodule, torch.nn.modules.batchnorm._BatchNorm):
                    assert not submodule.training, (
                        f'{when}: frozen {name} has a BatchNorm in training mode; '
                        f'running stats will drift')

    module.train()                      # what Lightning does each epoch
    module.on_train_epoch_start()       # what we do about it
    assert_frozen_bn_in_eval('epoch start')

    # The path this test used to miss. Lightning calls .train() again after
    # *every* validation loop, and on_train_epoch_start does not fire again
    # until the next epoch -- so with val_check_interval < 1.0 the frozen path
    # was in train mode for most of training, and 172 BatchNorm buffers drifted
    # in each of the four full-scale runs before this was caught. Asserting the
    # epoch-start sequence alone is what let that through.
    module.eval()                       # lightning, entering validation
    module.train()                      # lightning, leaving it -- no hook after
    assert_frozen_bn_in_eval('after a mid-epoch validation')

    assert module.backbone.radar_encoder.training, \
        'the radar encoder must stay in training mode -- its BatchNorm has to learn'

    print('  frozen BatchNorms stay in eval mode')


def main():
    if not torch.cuda.is_available():
        print('CUDA is required: the Gaussian rasteriser has no CPU path.')
        return 1

    device = torch.device('cuda')
    torch.manual_seed(SEED)

    print('W3 fusion wiring:')
    check_fusion_is_identity_at_init(device)
    check_init_from_checkpoint(device)
    check_stage1_freezing()
    check_frozen_batchnorm_stays_eval()
    print('All fusion wiring checks passed.')
    return 0


if __name__ == '__main__':
    sys.exit(main())
