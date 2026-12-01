"""Compare simultaneous expert FFN masks at exactly equal parameter budgets.

Dense language model in every condition. No training, physical model edits,
checkpoint writes, simulator execution, installation or network downloads.
The reused observations are the selection set, not held-out evaluation.
"""
import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
from time import perf_counter
from types import SimpleNamespace

LAB = Path('/home/intern01/vla_lab')
DEFAULT_CAMPAIGN = LAB / 'outputs/ffn_layer_sensitivity/campaign_20261201T052659_486601Z'
PROTECT = {0, 17}
EXTRA = {1, 2, 3, 4, 5, 6, 8, 10}
SEEDS = [123, 456, 789]


def write_json(path, data):
    temporary = path.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')
    temporary.replace(path)


@contextmanager
def masked_expert(plan):
    handles = []
    calls = [0] * len(plan)
    try:
        for index, (down, removed) in enumerate(plan):
            def hook(_module, inputs, i=index, indices=removed):
                calls[i] += 1
                return (inputs[0].index_fill(-1, indices, 0), *inputs[1:])
            handles.append(down.register_forward_pre_hook(hook))
        yield calls
    finally:
        for handle in handles:
            handle.remove()


def metrics(actions, baseline, np):
    delta = actions - baseline
    d = delta[:5]
    return {
        'executed5_rmse': float(np.sqrt(np.mean(d**2))),
        'executed5_position_mae': float(np.abs(d[:, :3]).mean()),
        'executed5_rotation_mae': float(np.abs(d[:, 3:6]).mean()),
        'executed5_gripper_mae': float(np.abs(d[:, 6]).mean()),
        'all10_rmse': float(np.sqrt(np.mean(delta**2))),
        'all10_max_abs': float(np.abs(delta).max()),
    }


def build_model_policy(existing, checkpoint):
    config = existing.Pi0Config(
        pi05=True, discrete_state_input=True, action_horizon=10, action_dim=32,
        paligemma_variant='gemma_2b', action_expert_variant='gemma_300m',
        dtype='bfloat16', pytorch_compile_mode=None)
    stats = existing.normalize.load(existing.STATS_DIR)
    tokenizer = existing.LocalTokenizer(existing.TOKENIZER_PATH, config.max_token_len)
    model = existing.PI0Pytorch(config)
    existing.safetensors.torch.load_model(model, str(checkpoint), strict=True, device='cpu')
    model.paligemma_with_expert.to_bfloat16_for_selected_params('bfloat16')
    model.float().eval().requires_grad_(False)
    policy = existing.Policy(
        model,
        transforms=[existing.transforms.InjectDefaultPrompt(None),
                    existing.LiberoInputs(model_type=config.model_type),
                    existing.transforms.Normalize(stats, use_quantiles=True),
                    existing.transforms.ResizeImages(224, 224),
                    existing.transforms.TokenizePrompt(tokenizer, discrete_state_input=True),
                    existing.transforms.PadStatesAndActions(config.action_dim)],
        output_transforms=[existing.transforms.Unnormalize(stats, use_quantiles=True),
                           existing.LiberoOutputs()],
        sample_kwargs={'num_steps': 10}, is_pytorch=True, pytorch_device='cpu')
    runtime = existing.VisionZipPrefix(model, mode='dense')
    try:
        existing.attach_timed_split_sampler(policy, model, runtime)
    except BaseException:
        runtime.close()
        raise
    return model, policy, runtime


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--campaign-dir', type=Path, default=DEFAULT_CAMPAIGN)
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    if args.run and args.check_only:
        parser.error('Choose --run or --check-only')

    sources = [LAB / 'src', LAB / 'openpi/src', LAB / 'openpi0.5/src',
               Path('/data/intern01/openpi0.5-pruning/src')]
    source = next((p for p in sources if (p / 'openpi/models_pytorch/pi0_pytorch.py').is_file()), None)
    if source is None:
        raise SystemExit('Existing OpenPI source not found; nothing installed')
    client = source.parent / 'packages/openpi-client/src'
    if not (client / 'openpi_client').is_dir():
        raise SystemExit(f'Client source missing: {client}')
    sys.path[:0] = [str(source), str(client)]
    import pilot_layer_sensitivity as pilot

    campaign = args.campaign_dir
    previous = json.loads((campaign / 'analysis/report.json').read_text(encoding='utf-8'))
    dataset = json.loads((campaign / 'observations/manifest.json').read_text(encoding='utf-8'))
    old_masks = json.loads((campaign / 'analysis/masks.json').read_text(encoding='utf-8'))
    if previous['status'] != 'completed' or previous['completed_cases'] != 30 or len(previous['rows']) != 1080:
        raise RuntimeError('Expected the completed 30-case sensitivity campaign')
    if dataset['status'] != 'completed' or len(dataset['observations']) != 10:
        raise RuntimeError('Expected 10 captured observations')
    if set(previous['noise_seeds']) != set(SEEDS):
        raise RuntimeError('Unexpected noise seeds')
    if {x['task_id'] for x in dataset['observations']} != set(range(10)):
        raise RuntimeError('Expected tasks 0 through 9')
    previous_hashes = {x['task_id']: x['sha256'] for x in previous['observations']}
    for entry in dataset['observations']:
        path = Path(entry['path'])
        if hashlib.sha256(path.read_bytes()).hexdigest() != previous_hashes[entry['task_id']]:
            raise RuntimeError(f'Observation changed: {path}')
        for seed in SEEDS:
            p = campaign / 'analysis/cases' / f"task_{entry['task_id']:02d}_seed_{seed}/reference.npz"
            if not p.is_file():
                raise FileNotFoundError(p)
    checks = pilot.preflight(SimpleNamespace(observation=Path(dataset['observations'][0]['path'])))
    print(json.dumps(checks, ensure_ascii=False, indent=2), flush=True)
    print('Fixed plan: protect expert 0/17; redistribute to 1/2/3/4/5/6/8/10.', flush=True)
    if args.check_only or not args.run:
        return 0 if checks['ready'] else 2
    if not checks['ready']:
        raise SystemExit('STOP: no model loaded; existing processes left untouched')

    sys.path.insert(0, str(LAB / 'experiments/visionzip'))
    import serve_visionzip as existing
    import numpy as np
    import torch
    torch.set_num_threads(4)
    torch.manual_seed(123)
    torch.cuda.manual_seed_all(123)
    if torch.cuda.device_count() != 1 or 'T400' not in torch.cuda.get_device_name(0):
        raise RuntimeError('Only the permitted T400 must be visible')

    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    out = LAB / 'outputs/ffn_layer_sensitivity' / f'expert_allocation_{stamp}'
    out.mkdir(parents=True, exist_ok=False)
    report = {'status': 'running', 'planned_cases': 30, 'completed_cases': 0,
              'calibration_campaign': str(campaign), 'language_condition': 'original_dense',
              'expert_conditions': ['uniform', 'adaptive'], 'visionzip_mode': 'dense',
              'noise_seeds': SEEDS, 'denoise_steps': 10, 'discrete_state_input': True,
              'preflight': checks, 'rows': [], 'cases': [],
              'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'limitations': ['Selection-set comparison, not held-out validation',
                  'Initial observations only; not closed-loop success rates',
                  'Masks simulate channel removal; latency is not physical-pruning speedup',
                  'Language model is dense in both candidates; not a reproduction of prior unspecified 15% experiment',
                  'Combined action RMSE mixes units; inspect component errors separately']}
    runtime = None
    started = perf_counter()
    print('OUTPUT:', out, flush=True)
    write_json(out / 'allocation_report.json', report)
    try:
        with torch.inference_mode():
            print('Loading dense model once...', flush=True)
            model, policy, runtime = build_model_policy(existing, pilot.CHECKPOINT)
            layers = model.paligemma_with_expert.gemma_expert.model.layers
            if len(layers) != 18:
                raise RuntimeError('This fixed allocation requires 18 expert layers')
            saved_uniform = {x['layer']: x['removed_indices'] for x in old_masks['layers'] if x['part'] == 'expert'}
            plans = {'uniform': [], 'adaptive': []}
            specs = {'uniform': [], 'adaptive': []}
            budgets = {'uniform': 0, 'adaptive': 0}
            for index, layer in enumerate(layers):
                gate, up, down = layer.mlp.gate_proj, layer.mlp.up_proj, layer.mlp.down_proj
                if (gate.in_features, gate.out_features, up.in_features, up.out_features,
                    down.in_features, down.out_features) != (1024, 4096, 1024, 4096, 4096, 1024):
                    raise RuntimeError('Unexpected expert FFN shape')
                score = (torch.linalg.vector_norm(gate.weight.float(), dim=1)
                         * torch.linalg.vector_norm(up.weight.float(), dim=1)
                         * torch.linalg.vector_norm(down.weight.float(), dim=0))
                if not bool(torch.isfinite(score).all()):
                    raise RuntimeError('Nonfinite importance score')
                for condition in plans:
                    count = 614 if condition == 'uniform' else 410 if index in PROTECT else 665 if index in EXTRA else 614
                    kept = torch.topk(score, k=4096-count, sorted=False).indices
                    remove_mask = torch.ones(4096, dtype=torch.bool, device=score.device)
                    remove_mask[kept] = False
                    removed = torch.where(remove_mask)[0]
                    ids = removed.cpu().tolist()
                    if condition == 'uniform' and ids != saved_uniform[index]:
                        raise RuntimeError(f'Uniform mask differs from calibration at layer {index}')
                    plans[condition].append((down, removed))
                    per_channel = gate.in_features + up.in_features + down.out_features
                    per_channel += int(gate.bias is not None) + int(up.bias is not None)
                    budgets[condition] += count * per_channel
                    specs[condition].append({'layer': index, 'removed_channels': count,
                                             'actual_fraction': count/4096, 'removed_indices': ids})
            if budgets['uniform'] != budgets['adaptive']:
                raise RuntimeError('Parameter budgets do not match')
            report['hypothetical_removed_parameters'] = budgets
            write_json(out / 'masks.json', specs)
            print('Equal parameter budgets:', budgets, flush=True)
            warmed = False
            for entry in dataset['observations']:
                with np.load(entry['path'], allow_pickle=False) as saved:
                    raw = {k: saved[k].copy() for k in (
                        'observation/image', 'observation/wrist_image', 'observation/state')}
                    raw['prompt'] = saved['prompt'].item()
                for seed in SEEDS:
                    case_id = f"task_{entry['task_id']:02d}_seed_{seed}"
                    noise = torch.randn((10, 32), generator=torch.Generator(device='cpu').manual_seed(seed)).numpy()

                    def infer():
                        request = {k: v.copy() if isinstance(v, np.ndarray) else v for k, v in raw.items()}
                        torch.cuda.synchronize()
                        t0 = perf_counter()
                        actions = np.asarray(policy.infer(request, noise=noise.copy())['actions'], dtype=np.float64)
                        torch.cuda.synchronize()
                        if actions.shape != (10, 7) or not np.isfinite(actions).all():
                            raise RuntimeError('Invalid actions')
                        return actions.copy(), perf_counter() - t0

                    if not warmed:
                        infer()
                        warmed = True
                    baseline, _ = infer()
                    repeat, _ = infer()
                    with np.load(campaign / 'analysis/cases' / case_id / 'reference.npz', allow_pickle=False) as old:
                        old_baseline = old['baseline'].copy()
                        if not np.array_equal(noise, old['noise']):
                            raise RuntimeError('Noise differs from calibration')
                    case = {'task_id': entry['task_id'], 'noise_seed': seed,
                            'dense_repeat_max_abs': float(np.abs(baseline-repeat).max()),
                            'calibration_reference_max_abs': float(np.abs(baseline-old_baseline).max())}
                    if not np.allclose(baseline, repeat, atol=1e-6, rtol=1e-5):
                        raise RuntimeError('Dense reference is not repeatable')
                    if not np.allclose(baseline, old_baseline, atol=1e-6, rtol=1e-5):
                        raise RuntimeError('Dense reference differs from calibration')
                    arrays = {'baseline': baseline, 'noise': noise}
                    order = ['uniform','adaptive'] if report['completed_cases'] % 2 == 0 else ['adaptive','uniform']
                    for condition in order:
                        with masked_expert(plans[condition]) as calls:
                            actions, seconds = infer()
                        if calls != [10] * 18:
                            raise RuntimeError(f'Unexpected hook counts: {calls}')
                        row = {'task_id': entry['task_id'], 'noise_seed': seed, 'condition': condition,
                               **metrics(actions, baseline, np), 'masked_seconds_not_speedup': seconds}
                        report['rows'].append(row)
                        arrays[condition] = actions
                        restored, _ = infer()
                        case[condition+'_after_unmask_max_abs'] = float(np.abs(restored-baseline).max())
                        if not np.allclose(restored, baseline, atol=1e-6, rtol=1e-5):
                            raise RuntimeError('Dense reference not restored after unmasking')
                        print(json.dumps(row), flush=True)
                    np.savez_compressed(out / (case_id+'.npz'), **arrays)
                    report['cases'].append(case)
                    report['completed_cases'] += 1
                    report['elapsed_seconds'] = perf_counter()-started
                    write_json(out / 'allocation_report.json', report)
                    print(f"DONE {report['completed_cases']}/30", flush=True)
            report['status'] = 'completed'
    except Exception as exc:
        report['status'] = 'failed'
        report['error'] = f'{type(exc).__name__}: {exc}'
        raise
    finally:
        if runtime is not None:
            runtime.close()
        report['elapsed_seconds'] = perf_counter()-started
        write_json(out / 'allocation_report.json', report)

    names = ['executed5_rmse','executed5_position_mae','executed5_rotation_mae','executed5_gripper_mae']
    summary = {'cases': 30, 'budget': budgets, 'conditions': {}, 'paired': {},
               'note': 'Selection-set screening only; no success-rate or physical-speed claims'}
    for condition in ('uniform','adaptive'):
        rows = [r for r in report['rows'] if r['condition']==condition]
        summary['conditions'][condition] = {}
        for name in names:
            a = np.asarray([r[name] for r in rows])
            summary['conditions'][condition][name] = {'mean':float(a.mean()),
                'median':float(np.median(a)), 'p95':float(np.percentile(a,95)), 'max':float(a.max())}
    indexed = {(r['task_id'],r['noise_seed'],r['condition']): r for r in report['rows']}
    for name in names:
        differences = np.asarray([indexed[(e['task_id'],s,'adaptive')][name]-indexed[(e['task_id'],s,'uniform')][name]
                                  for e in dataset['observations'] for s in SEEDS])
        summary['paired'][name] = {'mean_adaptive_minus_uniform':float(differences.mean()),
                                  'lower_error_cases':int((differences<0).sum()),
                                  'higher_error_cases':int((differences>0).sum()),
                                  'equal_cases':int((differences==0).sum())}
    write_json(out / 'allocation_summary.json', summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    print('COMPARISON COMPLETED:', out, flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
