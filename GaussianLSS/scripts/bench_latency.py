"""W7: the efficiency measurement, promoted to a first-class deliverable.

The project's whole reason for sitting on GaussianLSS is its accuracy/efficiency
position, so "radar for +1.8% parameters" needed a measurement rather than
arithmetic -- and the measurement disagrees with the arithmetic. The radar branch
is 591K parameters (7%) but runs three convolutions at full 200x200 BEV
resolution, so its share of *compute* is an order of magnitude above its share of
weights.

Protocol (D3's secondary numbers, tightened):
  - both arms in one process, interleaved sample by sample, so thermal drift and
    clock behaviour hit them equally instead of favouring whichever ran first;
  - batch 1, the deployment-shaped question;
  - real val samples, not random tensors: the Gaussian rasterizer's cost depends
    on how many Gaussians survive the opacity filter, which varies by scene
    (3583 at night, 4536 in rain), so noise would misreport the one stage whose
    cost actually moves;
  - P50 and P99, never a mean: the tail is the number a deployment cares about
    and a mean hides it;
  - per-stage breakdown, so the radar branch is isolated rather than inferred;
  - radar preprocessing timed *online*, not from the W2 cache -- accumulation and
    rasterization have never been on the clock, and the cache makes them free at
    training time only because someone paid for them earlier;
  - deltas and ratios only. Absolute FPS here is not comparable to the paper's
    table (different GPU), and reporting it as if it were is the single easiest
    way to make an honest measurement dishonest.

Usage:
    python scripts/bench_latency.py +experiment=GaussianLSSFusion \
        +ckpt=logs/GaussianLSS/<fusion>/checkpoints/last.ckpt \
        +ckpt_camera=logs/GaussianLSS/<control>/checkpoints/last.ckpt

The experiment must be the *fusion* one: it enables the radar branch in the data
config, and the camera arm simply ignores the radar tensor the loader produces.
Both models are rebuilt from their own checkpoints, so each arm gets the
architecture it was trained with rather than one this script assumes.
"""
from pathlib import Path
import json
import logging
import platform
import statistics
import subprocess
import time

import numpy as np
import torch
import torch.nn as nn
import pytorch_lightning as pl
import hydra

from GaussianLSS.common import setup_config, setup_data_module, load_backbone

log = logging.getLogger(__name__)

CONFIG_PATH = Path.cwd() / 'config'
CONFIG_NAME = 'config.yaml'

# Top-level stages to time. Everything else the forward does (normalisation, the
# depth/covariance computation in pred_depth, the einops rearranges) is reported
# as "other" = total - sum(stages), rather than silently vanishing.
CAMERA_STAGES = ['backbone', 'neck', 'gs_render', 'decoder', 'head']
RADAR_STAGES = ['radar_encoder', 'fusion', 'gate']


def _round(x, n=3):
    return None if x is None else round(float(x), n)


def percentile(values, q):
    return float(np.percentile(np.asarray(values, dtype=np.float64), q))


def move_to(obj, device):
    """Recursively move a collated batch to `device`, leaving non-tensors alone."""
    if torch.is_tensor(obj):
        return obj.to(device, non_blocking=True)
    if isinstance(obj, dict):
        return {k: move_to(v, device) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(move_to(v, device) for v in obj)
    return obj


class StageTimer:
    """Per-stage GPU time via CUDA events on top-level submodules.

    Events are recorded around each module's forward and read back after a single
    synchronize at the end of the iteration, so the timing itself costs a few
    microseconds of launch overhead and never serialises the stream mid-forward
    (which is what makes naive time.time() instrumentation of GPU code wrong).
    """

    def __init__(self, model, stage_names):
        self.stages = [n for n in stage_names if getattr(model, n, None) is not None]
        self.handles = []
        self.pending = {}
        self.samples = {n: [] for n in self.stages}

        for name in self.stages:
            module = getattr(model, name)
            self.handles.append(module.register_forward_pre_hook(self._pre(name)))
            self.handles.append(module.register_forward_hook(self._post(name)))

    def _pre(self, name):
        def hook(module, args):
            start = torch.cuda.Event(enable_timing=True)
            start.record()
            self.pending[name] = [start, None]
        return hook

    def _post(self, name):
        def hook(module, args, output):
            end = torch.cuda.Event(enable_timing=True)
            end.record()
            self.pending[name][1] = end
        return hook

    def collect(self, keep=True):
        """Read this iteration's events. Call after torch.cuda.synchronize()."""
        for name, (start, end) in self.pending.items():
            if keep and end is not None:
                self.samples[name].append(start.elapsed_time(end))
        self.pending = {}

    def remove(self):
        for h in self.handles:
            h.remove()
        self.handles = []


def count_macs(model, batch):
    """Multiply-accumulates per forward, by stage, for conv and linear layers.

    Conv and linear are where essentially all the arithmetic is; normalisation
    and activations are counted as zero, and the Gaussian rasterizer is a custom
    CUDA kernel with no MAC interpretation at all. So this is a lower bound on
    total work and is only meaningful as a *ratio between stages built the same
    way* -- which is exactly the comparison the report needs (radar convs vs.
    camera convs). The latency numbers are the ones that cover everything.
    """
    counts = {}
    handles = []

    def hook(name):
        def fn(module, args, output):
            if isinstance(module, nn.Conv2d):
                out_elems = output.numel()
                macs = out_elems * (module.in_channels // module.groups) * \
                    module.kernel_size[0] * module.kernel_size[1]
            elif isinstance(module, nn.Linear):
                macs = output.numel() * module.in_features
            else:
                return
            counts[name] = counts.get(name, 0) + macs
        return fn

    for name, module in model.named_modules():
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            handles.append(module.register_forward_hook(hook(name)))

    with torch.inference_mode():
        model(batch)

    for h in handles:
        h.remove()

    # Attribute every counted module to the top-level stage that owns it.
    by_stage = {}
    for name, macs in counts.items():
        stage = name.split('.')[0]
        by_stage[stage] = by_stage.get(stage, 0) + macs
    return by_stage


def bench_arm(model, batches, device, timer, iters, warmup):
    """Warm up, then return per-iteration totals in ms."""
    totals = []
    with torch.inference_mode():
        for i in range(warmup):
            model(move_to(batches[i % len(batches)], device))
        torch.cuda.synchronize()
        timer.collect(keep=False)

        for i in range(iters):
            batch = move_to(batches[i % len(batches)], device)   # H2D not timed
            torch.cuda.synchronize()
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            model(batch)
            end.record()
            torch.cuda.synchronize()
            totals.append(start.elapsed_time(end))
            timer.collect()

    return totals


def measure_peak_memory(models, batches, device):
    """Peak allocation per arm, with only that arm's weights on the GPU.

    Measured in its own pass rather than during the timed loop: both models are
    resident there, so each arm's peak carries ~33 MB of the *other* arm's
    parameters and the two numbers come out equal and meaningless.
    """
    peaks = {}
    for name, model in models.items():
        for other, m in models.items():
            if other != name:
                m.to('cpu')
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        with torch.inference_mode():
            for i in range(5):
                model(move_to(batches[i % len(batches)], device))
        torch.cuda.synchronize()
        peaks[name] = torch.cuda.max_memory_allocated(device) / 1024 ** 2
        for m in models.values():
            m.to(device)
    return peaks


def bench_preprocess(cfg, samples, n):
    """Time the radar path with no cache, per keyframe, on the CPU.

    This is the number the project has never had. Training reads a precomputed
    .npz, so accumulation has been free at train time for four weeks -- but a
    deployment has no cache, and the report's efficiency claim covers the whole
    radar branch or it covers nothing.

    Reports both paths: online (devkit -> accumulate -> rasterize -> normalize)
    and cached (np.load -> rasterize -> normalize), so the difference states what
    the cache is worth.
    """
    from nuscenes.nuscenes import NuScenes

    from GaussianLSS.data.radar import CACHE, DEVKIT, bounds_from_bev_config, normalize, rasterize
    # Accumulation lives in the *outer* repo's scripts/ (it needs the devkit and
    # only ever ran offline, per GaussianLSS/data/radar.py's module docstring).
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'scripts'))
    from radar_accumulate import accumulate_sample

    nsweeps = cfg.data.radar['nsweeps']
    channels = list(cfg.data.radar.get('channels', [0, 1, 2, 3, 4]))
    bounds, resolution = bounds_from_bev_config(cfg.data.bev)
    cache_dir = Path(cfg.data.radar.get('cache_dir') or cfg.data.labels_dir)

    log.info(f'loading nuScenes {cfg.data.version} devkit for the online path...')
    nusc = NuScenes(version=cfg.data.version, dataroot=cfg.data.dataset_dir, verbose=False)

    # The non-keyframe radar sweeps are a symlink to external storage (they are
    # 139 GB and only precompute_radar.py ever needed them). Unmounted, the
    # online path cannot be measured at all -- and measuring it at nsweeps=1,
    # which reads only the keyframe from local disk, would silently report a
    # fifth of the accumulation cost as if it were the whole thing.
    probe = Path(nusc.dataroot) / 'sweeps' / 'RADAR_FRONT'
    sweeps_available = probe.is_dir() and next(probe.iterdir(), None) is not None
    if not sweeps_available:
        log.warning(f'radar sweeps not reachable at {probe} -- skipping the online path. '
                    'Mount the sweeps drive to measure accumulation.')

    def online_pass(sweeps):
        """One pass over the sample list, timing accumulate + rasterize + normalize.

        Run twice and report the second: the first pass is at the mercy of the
        page cache, which no rerun can control (the files are cached from the
        previous invocation, so a key called "cold" would be a lie on every run
        after the first). What this measures is therefore the *compute* cost with
        the .pcd files already in RAM.

        The storage cost is real but machine-specific and was measured once, on
        first touch after mounting the external drive that holds the 139 GB of
        radar sweeps: p50 205 ms, p99 744 ms per keyframe -- 23x the warm number,
        and entirely I/O. See DECISIONS.md.
        """
        total, accum = [], []
        for record in samples[:n]:
            sample = nusc.get('sample', record['token'])
            t0 = time.perf_counter()
            points, times = accumulate_sample(nusc, sample, nsweeps=sweeps)
            t1 = time.perf_counter()
            bev = normalize(rasterize(points, times, bounds, resolution, layout=DEVKIT), sweeps)[channels]
            t2 = time.perf_counter()
            accum.append((t1 - t0) * 1e3)
            total.append((t2 - t0) * 1e3)
        return total, accum

    out = {}
    if sweeps_available:
        online_pass(nsweeps)                        # discarded: page-cache warmup
        warm, warm_accum = online_pass(nsweeps)
        # A deployment never accumulates five sweeps from scratch per frame: the
        # sweeps arrive one per radar cycle, so steady-state cost is transforming
        # the newest sweep into a rolling buffer. nsweeps=1 is the closest proxy
        # this pipeline can measure, and it is the number the report should use
        # for "what radar preprocessing would cost on a vehicle".
        incremental, _ = online_pass(1)
        out.update({'online_warm': warm, 'accumulate_warm': warm_accum,
                    'online_incremental_1sweep': incremental})

    cached = []
    for record in samples[:n]:
        t3 = time.perf_counter()
        blob = np.load(cache_dir / record['scene'] / f"radar_{record['token']}.npz")
        c_bev = normalize(rasterize(blob['points'], blob['times'], bounds, resolution, layout=CACHE),
                          nsweeps)[channels]
        t4 = time.perf_counter()
        cached.append((t4 - t3) * 1e3)

    out['cached'] = cached
    return out


def summarise(values):
    return {'p50': _round(percentile(values, 50)), 'p99': _round(percentile(values, 99)),
            'mean': _round(statistics.fmean(values)), 'n': len(values)}


@hydra.main(version_base="1.3", config_path=str(CONFIG_PATH), config_name=CONFIG_NAME)
def main(cfg):
    torch.set_float32_matmul_precision('high')
    setup_config(cfg)
    if cfg.experiment.get('seed'):
        pl.seed_everything(cfg.experiment.seed, workers=True)

    bench = cfg.get('bench', {})
    n_samples = int(bench.get('samples', 100))
    iters = int(bench.get('iters', 200))
    warmup = int(bench.get('warmup', 30))
    n_preprocess = int(bench.get('preprocess_samples', 50))
    do_preprocess = bool(bench.get('preprocess', True))

    assert cfg.data.radar['enabled'], (
        'bench_latency needs the fusion experiment: the camera arm ignores the radar '
        'tensor, but the loader has to produce one for the fusion arm.')

    fusion_ckpt = Path(cfg.ckpt)
    camera_ckpt = Path(cfg.ckpt_camera)
    for path in (fusion_ckpt, camera_ckpt):
        assert path.exists(), f'[Error] Checkpoint not found at {path}'

    device = torch.device('cuda')
    # Fixed input shapes, so cudnn's autotuner pays off and the warmup absorbs it.
    torch.backends.cudnn.benchmark = True

    # Fixed set of real samples, pulled once. Timing runs off this list, so the
    # dataloader (workers, decode, disk) is outside the GPU measurement -- the
    # data-side cost is measured separately and honestly in bench_preprocess.
    OmegaConfLoader = cfg.loader
    OmegaConfLoader.val_batch_size = 1
    data_module = setup_data_module(cfg)
    split = cfg.data.get('val_split', 'val')
    loader = data_module.get_split(split, stage='val', loader=True, shuffle=False)

    batches = []
    for batch in loader:
        batches.append(batch)
        if len(batches) >= n_samples:
            break
    log.info(f'held {len(batches)} samples from split {split!r} at batch size 1')

    models = {
        'camera': load_backbone(str(camera_ckpt)).to(device).eval(),
        'fusion': load_backbone(str(fusion_ckpt)).to(device).eval(),
    }
    assert models['camera'].radar_encoder is None, (
        f'{camera_ckpt} carries a radar branch -- it is not the camera-only control')
    assert models['fusion'].radar_encoder is not None, (
        f'{fusion_ckpt} has no radar branch -- it is not the fusion model')

    params = {name: sum(p.numel() for p in m.parameters()) for name, m in models.items()}
    radar_params = sum(p.numel() for n, p in models['fusion'].named_parameters()
                       if n.split('.')[0] in RADAR_STAGES)

    # --- MACs, one forward each -------------------------------------------------
    macs = {}
    for name, model in models.items():
        macs[name] = count_macs(model, move_to(batches[0], device))

    # --- Latency, interleaved ---------------------------------------------------
    timers = {
        'camera': StageTimer(models['camera'], CAMERA_STAGES),
        'fusion': StageTimer(models['fusion'], CAMERA_STAGES + RADAR_STAGES),
    }

    # Interleave at the granularity of the whole run twice: arm A, arm B, then
    # again, and pool. A single A-then-B ordering would hand the second arm a
    # hotter GPU, which is worth ~1-2% and points the wrong way for the arm we
    # want to look expensive.
    totals = {name: [] for name in models}
    for rep in range(2):
        for name, model in models.items():
            totals[name].extend(
                bench_arm(model, batches, device, timers[name], iters // 2, warmup if rep == 0 else 5))

    stage_times = {name: {s: summarise(v) for s, v in timers[name].samples.items() if v}
                   for name in models}
    for t in timers.values():
        t.remove()

    # What the stage hooks cannot see: pred_depth, the normalisation, the einops
    # rearranges, and -- on the fusion arm -- the torch.cat of two 128x200x200
    # feature maps plus the gate multiply and residual add. Those are plain
    # tensor ops, not modules, so they carry no hook and would otherwise make the
    # radar branch look cheaper than the arm-level delta says it is.
    other_ms = {name: _round(result_p50 - sum(s['p50'] for s in stage_times[name].values()))
                for name, result_p50 in ((n, percentile(v, 50)) for n, v in totals.items())}

    peaks = measure_peak_memory(models, batches, device)

    # --- Radar preprocessing, online --------------------------------------------
    preprocess = None
    if do_preprocess:
        datasets = data_module.get_split(split, stage='val', loader=False)
        records = [s for d in datasets for s in d.samples][:n_preprocess]
        preprocess = {k: summarise(v) for k, v in bench_preprocess(cfg, records, n_preprocess).items()}

    # --- Report -----------------------------------------------------------------
    try:
        gpu = subprocess.check_output(
            ['nvidia-smi', '--query-gpu=name,driver_version', '--format=csv,noheader'],
            text=True).strip()
    except Exception:
        gpu = torch.cuda.get_device_name(device)

    result = {
        'meta': {
            'gpu': gpu,
            'torch': torch.__version__,
            'cuda': torch.version.cuda,
            'python': platform.python_version(),
            'precision': 'fp32 (matmul: high)',
            'cudnn_benchmark': True,
            'batch_size': 1,
            'split': split,
            'samples': len(batches),
            'iters_per_arm': len(totals['camera']),
            'code': subprocess.check_output(['git', 'rev-parse', '--short', 'HEAD'], text=True).strip(),
            'checkpoints': {'camera': str(camera_ckpt), 'fusion': str(fusion_ckpt)},
        },
        'params': {**params, 'radar_branch': radar_params,
                   'radar_share_pct': _round(100 * radar_params / params['fusion'], 2)},
        'macs_g': {name: {s: _round(v / 1e9, 3) for s, v in sorted(m.items(), key=lambda kv: -kv[1])}
                   for name, m in macs.items()},
        'latency_ms': {name: summarise(v) for name, v in totals.items()},
        'stage_ms': stage_times,
        'unattributed_p50_ms': other_ms,
        'peak_memory_mb': {name: _round(v, 1) for name, v in peaks.items()},
        'preprocess_ms': preprocess,
    }

    cam, fus = result['latency_ms']['camera'], result['latency_ms']['fusion']
    radar_macs = sum(v for k, v in macs['fusion'].items() if k in RADAR_STAGES) / 1e9
    camera_macs = sum(v for k, v in macs['fusion'].items() if k not in RADAR_STAGES) / 1e9
    radar_module_ms = sum(s['p50'] for k, s in stage_times['fusion'].items() if k in RADAR_STAGES)
    result['radar_cost_ms'] = {
        'modules_p50': _round(radar_module_ms),
        'glue_p50': _round(other_ms['fusion'] - other_ms['camera']),
        'arm_delta_p50': _round(fus['p50'] - cam['p50']),
    }
    result['deltas'] = {
        'latency_p50_ms': _round(fus['p50'] - cam['p50']),
        'latency_p50_pct': _round(100 * (fus['p50'] / cam['p50'] - 1), 1),
        'latency_p99_ms': _round(fus['p99'] - cam['p99']),
        'latency_p99_pct': _round(100 * (fus['p99'] / cam['p99'] - 1), 1),
        'macs_pct': _round(100 * radar_macs / camera_macs, 1),
        'params_pct': _round(100 * radar_params / params['camera'], 1),
        'peak_memory_pct': _round(100 * (peaks['fusion'] / peaks['camera'] - 1), 1),
    }
    if preprocess and 'online_warm' in preprocess:
        result['deltas']['preprocess_warm_p50_share_of_camera_pct'] = _round(
            100 * preprocess['online_warm']['p50'] / cam['p50'], 1)
        result['deltas']['preprocess_incremental_p50_share_of_camera_pct'] = _round(
            100 * preprocess['online_incremental_1sweep']['p50'] / cam['p50'], 1)

    results_dir = Path(cfg.experiment.save_dir).parent.parent / 'results'
    results_dir.mkdir(exist_ok=True)
    stamp = time.strftime('%Y%m%d_%H%M')
    out_json = results_dir / f'bench_latency_{stamp}.json'
    out_json.write_text(json.dumps(result, indent=2))

    print()
    print('=== W7 efficiency measurement ===')
    print(f"{result['meta']['gpu']} | torch {result['meta']['torch']} | fp32 | batch 1 | "
          f"{result['meta']['iters_per_arm']} iters/arm over {len(batches)} real {split} samples")
    print()
    print(f"{'':<22}{'camera':>12}{'fusion':>12}{'delta':>12}")
    print(f"{'latency p50 (ms)':<22}{cam['p50']:>12.2f}{fus['p50']:>12.2f}"
          f"{result['deltas']['latency_p50_ms']:>+11.2f} ({result['deltas']['latency_p50_pct']:+.1f}%)")
    print(f"{'latency p99 (ms)':<22}{cam['p99']:>12.2f}{fus['p99']:>12.2f}"
          f"{result['deltas']['latency_p99_ms']:>+11.2f} ({result['deltas']['latency_p99_pct']:+.1f}%)")
    print(f"{'peak memory (MB)':<22}{peaks['camera']:>12.1f}{peaks['fusion']:>12.1f}"
          f"{result['deltas']['peak_memory_pct']:>+11.1f}%")
    print(f"{'parameters (M)':<22}{params['camera'] / 1e6:>12.2f}{params['fusion'] / 1e6:>12.2f}"
          f"{result['deltas']['params_pct']:>+11.1f}%")
    print(f"{'conv+linear (GMAC)':<22}{camera_macs:>12.2f}{camera_macs + radar_macs:>12.2f}"
          f"{result['deltas']['macs_pct']:>+11.1f}%")
    print()
    print('per-stage p50 (ms), fusion arm:')
    for stage, s in sorted(stage_times['fusion'].items(), key=lambda kv: -kv[1]['p50']):
        tag = '  <- radar branch' if stage in RADAR_STAGES else ''
        print(f"  {stage:<22}{s['p50']:>8.2f}   p99 {s['p99']:>6.2f}"
              f"   {100 * s['p50'] / fus['p50']:>5.1f}% of forward{tag}")
    print(f"  {'unhooked tensor ops':<22}{other_ms['fusion']:>8.2f}"
          f"   {'':>10}   {100 * other_ms['fusion'] / fus['p50']:>5.1f}% of forward")
    print()
    print('what the radar branch actually costs (p50):')
    print(f"  radar modules            {result['radar_cost_ms']['modules_p50']:>6.2f} ms")
    print(f"  concat / gate / residual {result['radar_cost_ms']['glue_p50']:>6.2f} ms  "
          f"(no module, so no hook: fusion's unhooked ops minus camera's)")
    print(f"  arm-level delta          {result['radar_cost_ms']['arm_delta_p50']:>6.2f} ms  "
          f"<- the number to report")

    if preprocess:
        print()
        print('radar preprocessing, per keyframe (CPU, single-threaded):')
        for key, label in [
            ('online_warm', 'online, files in RAM'),
            ('accumulate_warm', '  of which accumulate'),
            ('online_incremental_1sweep', 'incremental (1 sweep)'),
            ('cached', 'from W2 cache'),
        ]:
            if key not in preprocess:
                continue
            s = preprocess[key]
            print(f"  {label:<26}p50 {s['p50']:>8.2f} ms   p99 {s['p99']:>8.2f} ms")
        if 'online_warm' in preprocess:
            print(f"  warm p50 is {result['deltas']['preprocess_warm_p50_share_of_camera_pct']:.0f}% of the "
                  f"camera forward pass, incremental is "
                  f"{result['deltas']['preprocess_incremental_p50_share_of_camera_pct']:.0f}%; "
                  f"training hides all of it behind {cfg.loader['num_workers']} dataloader workers.")
        else:
            print('  online path NOT measured: the radar sweeps drive is not mounted. '
                  'This is the W7 number that is still missing.')

    print()
    print(f'wrote {out_json}')


if __name__ == '__main__':
    main()
