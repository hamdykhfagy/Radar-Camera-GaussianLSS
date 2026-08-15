"""W8: mechanical assertions on the Stage 2a wiring. No dataset, no GPU.

Stage 2a changes two things that fail silently.

**The selection split.** `train_fit` / `train_sel` only do their job if they
partition `train` exactly and touch nothing in `val`. A split file that quietly
lost a scene trains a slightly different model; one that overlapped `val` would
reintroduce, deliberately, the contamination W3 spent a day removing. Both look
like a normal run.

**The LR groups.** `lr_scale: {decoder: 0.1}` is only real if the decoder ends up
in its own parameter group *and* OneCycleLR gets a per-group max_lr. Miss the
second half and every group silently peaks at the unscaled LR -- the run trains,
converges, and produces a number that the config says came from a schedule it did
not use. The failure this guards is a Stage 2a that damaged both arms through an
LR bug and read as "unfreezing the decoder does not help", which is a conclusion
this project would otherwise write down.

Every positive check is paired with a negative control, so none can pass by
comparing two things that are trivially equal.

    python scripts/test_stage2_wiring.py

Run after touching configure_optimizers, the freeze/lr_scale keys, the Stage-2
experiment files, or the split generator.
"""
import sys
from pathlib import Path

import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

REPO = Path(__file__).resolve().parent.parent
PACKAGE = REPO / 'GaussianLSS'
sys.path.insert(0, str(PACKAGE))

from GaussianLSS.common import setup_model_module        # noqa: E402
from GaussianLSS.data import common as data_common       # noqa: E402

CONFIG_DIR = PACKAGE / 'config'
SPLITS = Path(data_common.__file__).parent / 'splits' / 'nuscenes'

STAGE1 = {'camera': 'GaussianLSS', 'fusion': 'GaussianLSSFusion'}
STAGE2 = {'camera': 'GaussianLSSStage2', 'fusion': 'GaussianLSSFusionStage2'}


def config(experiment, overrides=()):
    """Compose a config the way scripts/train.py would, minus the hydra runtime."""
    with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base='1.3'):
        cfg = compose('config.yaml', overrides=[
            f'+experiment={experiment}',
            f'experiment.save_dir={REPO}/logs',
            *overrides,
        ])
    OmegaConf.set_struct(cfg, False)
    OmegaConf.resolve(cfg)
    OmegaConf.set_struct(cfg, True)
    return cfg


def read(name):
    return [line for line in (SPLITS / f'{name}.txt').read_text().split('\n') if line]


def check_selection_split_partitions_train():
    """train_fit + train_sel == train, exactly, and neither meets val."""
    train, fit, sel, val = (read(n) for n in ('train', 'train_fit', 'train_sel', 'val'))

    assert set(fit) | set(sel) == set(train), 'train_fit + train_sel != train'
    assert not set(fit) & set(sel), 'train_fit and train_sel overlap'
    assert len(fit) + len(sel) == len(train), 'a scene is duplicated within a split'
    assert not set(sel) & set(val), 'selection scenes leak into val'
    assert not set(fit) & set(val), 'fitting scenes leak into val'

    # The reporting split is untouched. This is the property that keeps every row
    # in results/baseline.md, and every published number, comparable.
    assert len(val) == 150, f'val is {len(val)} scenes, expected 150'

    # Negative control: the mini splits *do* intersect val (that was the W3 bug),
    # so a set-intersection check that cannot fail would show up here.
    assert set(read('mini_train')) & set(val), (
        'mini_train no longer intersects val -- the disjointness checks above are '
        'no longer proving anything')

    print(f'  train {len(train)} = train_fit {len(fit)} + train_sel {len(sel)}, '
          f'val {len(val)} untouched')


def check_selection_split_is_stratified():
    """Every D3 condition appears in the 20 held-out scenes.

    A selection set with no night scenes would pick checkpoints blind to the
    condition that carries this project's headline.
    """
    sel = set(read('train_sel'))
    # Condition membership is derived from the committed val-side lists where
    # possible; for train scenes it comes from the generator, so re-derive it
    # the same way the generator does rather than trusting a second source.
    sys.path.insert(0, str(REPO / 'scripts'))
    import json
    from make_selection_split import condition, SCENE_JSON, N_SELECT

    assert len(sel) == N_SELECT, f'train_sel has {len(sel)} scenes, expected {N_SELECT}'

    descriptions = {s['name']: s['description']
                    for s in json.loads(SCENE_JSON.read_text())}
    buckets = {}
    for scene in sel:
        buckets.setdefault(condition(descriptions[scene]), []).append(scene)

    for name in ('day_clear', 'rain', 'night', 'rain+night'):
        assert buckets.get(name), f'no {name} scene in train_sel'

    print('  strata present: ' + ', '.join(
        f'{k} {len(v)}' for k, v in sorted(buckets.items())))


def groups_of(cfg):
    """(module name or None) -> lr, for each parameter group the model builds."""
    model = setup_model_module(cfg)
    groups, max_lrs = model.param_groups()

    named = {id(p): n for n, m in model.backbone.named_children()
             for p in m.parameters()}
    labelled = []
    for group in groups:
        owners = {named.get(id(p)) for p in group['params']}
        labelled.append((owners, group['lr']))
    return model, groups, max_lrs, labelled


def check_stage1_is_a_single_group():
    """No lr_scale means one group at optimizer.lr -- R1-R13 stay reproducible."""
    for arm, experiment in STAGE1.items():
        cfg = config(experiment)
        assert not cfg.get('lr_scale'), f'{experiment} sets lr_scale'

        model, groups, max_lrs, _ = groups_of(cfg)
        assert len(groups) == 1, f'{experiment} built {len(groups)} groups, expected 1'
        assert groups[0]['lr'] == cfg.optimizer.lr
        assert max_lrs == [cfg.optimizer.lr]

        # And the scheduler is handed a scalar, exactly as before this change.
        _, scheduler = model.configure_optimizers()
        peak = scheduler[0]['scheduler'].optimizer.param_groups[0]['max_lr']
        assert peak == cfg.optimizer.lr, f'{experiment} peak lr {peak}'
        print(f'  {arm:7s} {experiment:24s} 1 group @ {groups[0]["lr"]:.1e}')


def check_stage2_isolates_the_decoder():
    """The decoder trains at lr * scale; everything else trainable at lr."""
    for arm, experiment in STAGE2.items():
        cfg = config(experiment)
        scale = OmegaConf.to_object(cfg.lr_scale)
        assert set(scale) == {'decoder'}, f'{experiment} scales {sorted(scale)}'

        model, groups, max_lrs, labelled = groups_of(cfg)
        assert len(groups) == 2, f'{experiment} built {len(groups)} groups, expected 2'

        (rest_owners, rest_lr), (dec_owners, dec_lr) = labelled
        assert dec_owners == {'decoder'}, f'scaled group holds {dec_owners}'
        assert 'decoder' not in rest_owners, 'decoder parameters in both groups'
        assert rest_lr == cfg.optimizer.lr
        assert abs(dec_lr - cfg.optimizer.lr * scale['decoder']) < 1e-12

        # Nothing trainable was dropped on the floor: the groups partition the
        # trainable set. A parameter missing from every group simply never
        # updates, which no metric would reveal.
        grouped = {id(p) for g in groups for p in g['params']}
        trainable = {id(p) for p in model.backbone.parameters() if p.requires_grad}
        assert trainable <= grouped, f'{len(trainable - grouped)} trainable params ungrouped'
        assert sum(len(g['params']) for g in groups) == len(grouped), 'a param is in two groups'

        # The radar branch must be in the *unscaled* group: it is the freshly
        # initialised part and the whole reason the base LR stays where it is.
        if arm == 'fusion':
            assert {'radar_encoder', 'fusion', 'gate'} <= rest_owners, (
                f'radar branch not in the unscaled group: {rest_owners}')

        print(f'  {arm:7s} {experiment:24s} rest @ {rest_lr:.1e}, decoder @ {dec_lr:.1e}')


def check_scheduler_gets_per_group_peaks():
    """OneCycleLR peaks per group -- the half of the mechanism that fails silently."""
    cfg = config(STAGE2['fusion'])
    model = setup_model_module(cfg)
    _, scheduler = model.configure_optimizers()
    peaks = [g['max_lr'] for g in scheduler[0]['scheduler'].optimizer.param_groups]

    assert len(peaks) == 2, f'{len(peaks)} peaks for 2 groups'
    assert peaks[1] < peaks[0], f'decoder peak {peaks[1]} not below base {peaks[0]}'
    assert abs(peaks[1] / peaks[0] - cfg.lr_scale.decoder) < 1e-9, (
        f'peak ratio {peaks[1] / peaks[0]} != lr_scale {cfg.lr_scale.decoder}')

    # Negative control: this is the bug being guarded against. Passing the scalar
    # max_lr that the config carries gives both groups the same peak -- so the
    # assertion above is discriminating, not decorative.
    optimizer = torch.optim.AdamW(model.param_groups()[0], **cfg.optimizer)
    naive = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, **{**cfg.scheduler, 'max_lr': cfg.optimizer.lr})
    naive_peaks = [g['max_lr'] for g in naive.optimizer.param_groups]
    assert naive_peaks[0] == naive_peaks[1], 'the negative control did not reproduce the bug'

    print(f'  peaks {peaks[0]:.1e} / {peaks[1]:.1e} (scalar max_lr would give '
          f'{naive_peaks[0]:.1e} / {naive_peaks[1]:.1e})')


def check_lr_scale_rejects_nonsense():
    """A scale on a frozen or non-existent module raises, rather than doing nothing."""
    frozen = config(STAGE2['fusion'], overrides=['+lr_scale.backbone=0.1'])
    try:
        setup_model_module(frozen).param_groups()
    except AssertionError as e:
        assert 'freeze list' in str(e), f'wrong error for a frozen module: {e}'
    else:
        raise AssertionError('scaling a frozen module was accepted')

    unknown = config(STAGE2['fusion'], overrides=['+lr_scale.encoder=0.1'])
    try:
        setup_model_module(unknown).param_groups()
    except AssertionError as e:
        assert 'not a submodule' in str(e), f'wrong error for an unknown module: {e}'
    else:
        raise AssertionError('scaling a non-existent module was accepted')

    print('  frozen and unknown module names both rejected')


def check_the_two_arms_differ_only_by_radar():
    """Stage 2a control and fusion share every training knob.

    The single-variable claim is what R4 and R11 exist to protect. It is one
    forgotten override away from being false, and the resulting number would look
    entirely ordinary.
    """
    camera, fusion = (config(STAGE2[a]) for a in ('camera', 'fusion'))

    for key in ('freeze', 'lr_scale', 'optimizer'):
        assert OmegaConf.to_object(camera[key]) == OmegaConf.to_object(fusion[key]), \
            f'arms differ on {key}'
    assert camera.val_only == fusion.val_only, 'arms differ on val_only'
    for key in ('max_steps', 'val_check_interval', 'precision', 'gradient_clip_val'):
        assert camera.trainer[key] == fusion.trainer[key], f'arms differ on trainer.{key}'
    for key in ('train_split', 'val_split', 'augment_img', 'augment_bev', 'version'):
        assert camera.data[key] == fusion.data[key], f'arms differ on data.{key}'
    assert camera.experiment.seed == fusion.experiment.seed
    assert camera.loader.train_batch_size == fusion.loader.train_batch_size

    assert not camera.data.radar.enabled and fusion.data.radar.enabled, \
        'radar is not the variable that differs'
    assert camera.data.train_split == 'train_fit' and camera.data.val_split == 'train_sel', \
        f'selection splits not wired: {camera.data.train_split}/{camera.data.val_split}'
    assert list(camera.freeze) == ['backbone', 'neck'], \
        f'Stage 2a freeze is {list(camera.freeze)}, decoder must be trainable'

    print(f'  identical schedule, radar {camera.data.radar.enabled} vs '
          f'{fusion.data.radar.enabled}, fit/select {camera.data.train_split}/'
          f'{camera.data.val_split}')


def check_frozen_set_preserves_the_gaussian_check():
    """backbone and neck stay frozen, so val/num_gaussians stays comparable.

    Identical num_gaussians across arms is the standing evidence that the camera
    path did not move. gs_render is downstream of the neck, so unfreezing the
    neck would forfeit it -- for a component the fusion point cannot reach.
    """
    model = setup_model_module(config(STAGE2['fusion']))
    trainable = {n: any(p.requires_grad for p in m.parameters())
                 for n, m in model.backbone.named_children()
                 if any(True for _ in m.parameters())}

    for name in ('backbone', 'neck'):
        assert not trainable[name], f'{name} is trainable in Stage 2a'
    for name in ('decoder', 'head', 'radar_encoder', 'fusion'):
        assert trainable[name], f'{name} is frozen in Stage 2a'

    print('  frozen: backbone, neck | trainable: ' +
          ', '.join(n for n, t in trainable.items() if t))


def main():
    checks = [
        ('selection split partitions train', check_selection_split_partitions_train),
        ('selection split is stratified', check_selection_split_is_stratified),
        ('stage 1 is a single LR group', check_stage1_is_a_single_group),
        ('stage 2a isolates the decoder', check_stage2_isolates_the_decoder),
        ('scheduler gets per-group peaks', check_scheduler_gets_per_group_peaks),
        ('lr_scale rejects nonsense', check_lr_scale_rejects_nonsense),
        ('arms differ only by radar', check_the_two_arms_differ_only_by_radar),
        ('freeze preserves the gaussian check', check_frozen_set_preserves_the_gaussian_check),
    ]

    failed = []
    for name, check in checks:
        print(f'{name}:')
        try:
            check()
        except Exception as e:
            failed.append(name)
            print(f'  FAILED: {type(e).__name__}: {e}')

    print()
    if failed:
        print(f'{len(failed)} of {len(checks)} checks FAILED: {", ".join(failed)}')
        return 1
    print(f'all {len(checks)} checks passed')
    return 0


if __name__ == '__main__':
    sys.exit(main())
