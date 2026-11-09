"""Small paired diagnostic of EXISTING grids; no new grid or overview score."""
import argparse
import csv
import ctypes
import json
import math
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from transformers import GPT2LMHeadModel

import run as runner


CASES = {
    'U1': 'gelu-b0-all-interval1-2026-10-06',
    'F1': 'gelu-u1-minus1-zero-half-2026-10-13',
    'F2': 'gelu-u1-minus2-zero-half-rerun-2026-10-13',
    'F6': 'gelu-u1-minus4-plus2-half-2026-10-13',
    'U2': 'gelu-b0-uniform-fine-2026-10-06/U2',
}


def metrics(reference, candidate):
    a, b = reference.double(), candidate.double()
    lp, lq = a.log_softmax(-1), b.log_softmax(-1)
    p, q = lp.exp(), lq.exp()
    delta = b - a
    centered = delta - delta.mean(-1, keepdim=True)
    return {
        'tv': (.5 * (p - q).abs().sum(-1)).numpy(),
        'kl': (p * (lp - lq)).sum(-1).numpy(),
        'logit_rmse': delta.square().mean(-1).sqrt().numpy(),
        'centered_logit_rmse': centered.square().mean(-1).sqrt().numpy(),
        'top1_match': (a.argmax(-1) == b.argmax(-1)).numpy(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--paragraphs', type=int, default=32)
    parser.add_argument('--cases-json', type=Path, help='Name to existing experiment directory, relative to output or absolute')
    parser.add_argument('--sample-plan', type=Path, help='Reuse the exact token IDs and indices of an earlier fixed diagnostic')
    args = parser.parse_args()
    out = args.output.resolve()
    assert not out.exists(), 'Use a fresh output directory'
    out.mkdir(parents=True)
    cases = json.loads(args.cases_json.read_text()) if args.cases_json else CASES
    assert 'U1' in cases
    ref = runner.DEFAULT_REFERENCE
    rm = json.loads((ref / 'manifest.json').read_text())
    rh = json.loads((ref / 'artifact_hashes.json').read_text())
    for name in ['token_ids.json', 'baseline_erf.json', 'run_model.py']:
        assert runner.sha(ref / name) == rh[name]
    modelpath = runner.verified_model_path(rm)
    assert torch.__version__ == rm['torch']
    assert __import__('transformers').__version__ == rm['transformers']
    held = runner.ROOT / 'output/gelu-u1-strategy-replication-2026-10-27/heldout'
    dm = json.loads((held / 'data_manifest.json').read_text())
    assert runner.sha(held / 'token_ids.json') == dm['token_ids_sha256']
    data = {}
    for split, path in [('test', ref / 'token_ids.json'), ('validation', held / 'token_ids.json')]:
        ids = json.loads(path.read_text())
        eligible = [i for i, row in enumerate(ids) if len(row) > 1]
        indices = [eligible[i] for i in np.linspace(0, len(eligible)-1, args.paragraphs, dtype=int)]
        if args.sample_plan:
            earlier = json.loads(args.sample_plan.read_text())['datasets'][split]
            assert earlier['sha256'] == runner.sha(path)
            indices = earlier['indices']
            assert [ids[i] for i in indices] == earlier['token_ids']
        assert len(set(indices)) == args.paragraphs
        data[split] = dict(source=str(path), sha256=runner.sha(path), indices=indices,
                           token_ids=[ids[i] for i in indices])
    assert not (set(map(tuple, data['test']['token_ids'])) &
                set(map(tuple, data['validation']['token_ids'])))
    specs, coeffs, archived = {}, {}, {}
    for name, relative in cases.items():
        directory = runner.ROOT / 'output' / relative
        hashes = json.loads((directory / 'artifact_hashes.json').read_text())
        for file in ['coefficients.npz', 'refined.json']:
            assert runner.sha(directory / file) == hashes[file], (name, file)
        assert json.loads((directory / 'audit_validation.json').read_text())['passed']
        c = np.load(directory / 'coefficients.npz')
        coeffs[name] = tuple(c[k].copy() for k in ['nodes', 'values', 'cell_slopes'])
        nodes = coeffs[name][0]
        archived[name] = json.loads((directory / 'refined.json').read_text())['samples']
        specs[name] = dict(directory=str(directory), coefficients_sha256=hashes['coefficients.npz'],
                           cells_total=len(nodes)-1, cells_minus4_plus2=int(sum((nodes[:-1] >= -4) & (nodes[1:] <= 2))),
                           nodes=nodes.tolist(), uniform=bool(np.all(np.diff(nodes) == np.diff(nodes)[0])))
    # Verify exact scope and all frozen coefficients outside [-4,2].
    bn, bv, bs = coeffs['U1']
    for name in cases:
        if name in ['U1', 'U2']:
            continue
        n, v, s = coeffs[name]
        assert set(bn) <= set(n)
        for j, (left, right) in enumerate(zip(bn, bn[1:])):
            if right <= -4 or left >= 2:
                k = int(np.searchsorted(n, left))
                assert n[k+1] == right and np.array_equal(v[k:k+2], bv[j:j+2])
                assert np.array_equal(s[2*k:2*k+2], bs[2*j:2*j+2])
    plan = dict(purpose='Existing-grid output fidelity diagnostic; not new candidate search',
                original_model='same exact erf GELU as archived experiments, not stock gelu_new',
                cases=specs, datasets=data, threads=4, batch_size=1,
                primary_metric='mean token total variation = 0.5 * sum_vocab(abs(p_exact-p_candidate)); smaller is closer',
                local_metric='mean absolute GELU error on SAME exact-model preactivation inputs, all 12 layers, scored positions only',
                secondary_metrics=['KL(exact||candidate)', 'raw and centered logits RMSE', 'all-scored-position top1 match', 'PPL difference'],
                selection='32 evenly spaced eligible paragraphs per existing test/validation token file; no score-based selection',
                reused_sample_plan=str(args.sample_plan.resolve()) if args.sample_plan else None,
                reused_sample_plan_sha256=runner.sha(args.sample_plan) if args.sample_plan else None,
                known_data=True, no_new_untouched_validation_claim=True,
                equal_cell_budget=len(set(s['cells_total'] for name,s in specs.items() if name != 'U1')) == 1,
                equal_local_cell_budget=len(set(s['cells_minus4_plus2'] for name,s in specs.items() if name != 'U1')) == 1,
                local_budget_domain=[-4,2], no_retuning=True,
                overview_policy='No new grids, no duplicated panels, no replacement of full-data overview scores by subset results',
                model_files=rm['model_files'], script_sha256=runner.sha(Path(__file__)))
    runner.save(out / 'plan.json', plan)
    (out / 'plan.sha256').write_text(runner.sha(out / 'plan.json') + '\n')
    shutil.copy2(__file__, out / Path(__file__).name)
    libpath = runner.ROOT / 'output' / cases['U1'] / 'hermite.dylib'
    lib = ctypes.CDLL(str(libpath))
    lib.hermite.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t,
                            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                            ctypes.c_int, ctypes.c_void_p]
    lib.hermite.restype = ctypes.c_int
    helper = runner.load_module(ref / 'run_model.py', 'fidelity_original_evaluator')
    validations = {name: runner.validate(c[0], c[1:], lib, helper) for name, c in coeffs.items()}
    runner.save(out / 'kernel_validation.json', validations)
    torch.set_num_threads(4)
    torch.manual_seed(0)
    torch.use_deterministic_algorithms(True)
    model = GPT2LMHeadModel.from_pretrained(modelpath, local_files_only=True, attn_implementation='eager').eval()
    model.requires_grad_(False)
    acts = {name: [runner.Hermite(*c, lib) for _ in range(12)] for name, c in coeffs.items()}
    summaries, raw_rows, checks = {}, [], []
    start = time.monotonic()
    with torch.inference_mode():
        for split, d in data.items():
            folder = out / split
            folder.mkdir()
            expected_baseline = json.loads(((ref / 'baseline_erf.json') if split == 'test' else
                                            held / 'baseline_erf/result.json').read_text())['samples']
            token_metrics = {name: [] for name in cases}
            local_abs = {name: np.zeros(12) for name in cases}
            local_square = {name: np.zeros(12) for name in cases}
            local_count = 0
            base_losses = []
            case_losses = {name: [] for name in cases}
            for step, (sample, ids) in enumerate(zip(d['indices'], d['token_ids'])):
                x = torch.tensor([ids])
                inputs = dict(input_ids=x, attention_mask=torch.ones_like(x), use_cache=False)
                cached = {}
                handles = []
                for layer, block in enumerate(model.transformer.h):
                    block.mlp.act = torch.nn.GELU(approximate='none')
                    def capture(module, inp, output, layer=layer):
                        cached[layer] = (inp[0][:, :-1].contiguous(), output[:, :-1].contiguous())
                    handles.append(block.mlp.act.register_forward_hook(capture))
                baseline = model(**inputs).logits[0]
                for h in handles:
                    h.remove()
                count = len(ids)-1
                loss = float(torch.nn.functional.cross_entropy(baseline[:-1], x[0, 1:]))
                assert loss == expected_baseline[sample]['nll'], (split, sample, loss, expected_baseline[sample]['nll'])
                assert int(baseline[-1].argmax()) == expected_baseline[sample]['last_top1']
                base_losses.append((loss, count))
                assert set(cached) == set(range(12))
                per_layer = {}
                local_count += count * 3072
                for name in cases:
                    sums, squares = [], []
                    unit_abs = np.zeros(6)
                    unit_counts = np.zeros(6, dtype=np.int64)
                    for layer in range(12):
                        inp, exact = cached[layer]
                        error = acts[name][layer](inp).double() - exact.double()
                        sums.append(float(error.abs().sum()))
                        squares.append(float(error.square().sum()))
                        bins = np.floor(inp.numpy().reshape(-1)).astype(np.int64) + 4
                        inside = (bins >= 0) & (bins < 6)
                        unit_abs += np.bincount(bins[inside], weights=np.abs(error.numpy().reshape(-1))[inside], minlength=6)
                        unit_counts += np.bincount(bins[inside], minlength=6)
                        model.transformer.h[layer].mlp.act = acts[name][layer]
                    local_abs[name] += sums
                    local_square[name] += squares
                    per_layer[name] = dict(abs_sum=sums, square_sum=squares, elements_per_layer=count*3072,
                                          unit_domain=[-4,2], unit_width=1,
                                          unit_abs_sum=unit_abs.tolist(), unit_counts=unit_counts.tolist())
                    candidate = model(**inputs).logits[0]
                    assert torch.isfinite(candidate).all()
                    nl = float(torch.nn.functional.cross_entropy(candidate[:-1], x[0, 1:]))
                    case_losses[name].append((nl, count))
                    if split == 'test':
                        assert nl == archived[name][sample]['nll'], (name, sample)
                        assert int(candidate[-1].argmax()) == archived[name][sample]['last_top1']
                    elif name == 'U2':
                        saved = json.loads((held / 'U2/result.json').read_text())['samples'][sample]
                        assert nl == saved['nll'] and int(candidate[-1].argmax()) == saved['last_top1']
                    m = metrics(baseline[:-1], candidate[:-1])
                    assert m['tv'].min() >= 0 and m['tv'].max() <= 1
                    assert m['kl'].min() > -1e-12
                    m['nll_delta'] = (torch.nn.functional.cross_entropy(candidate[:-1].double(), x[0, 1:], reduction='none') -
                                      torch.nn.functional.cross_entropy(baseline[:-1].double(), x[0, 1:], reduction='none')).numpy()
                    token_metrics[name].append(m)
                    np.savez_compressed(folder / f'{sample:04}_{name}_token_metrics.npz', **m)
                    raw_rows.append(dict(split=split, sample=sample, case=name, count=count,
                                         baseline_nll=loss, candidate_nll=nl, mean_tv=float(m['tv'].mean()),
                                         local_gelu_mae=sum(sums)/(12*count*3072)))
                    if step == 0:
                        # Independent NumPy reduction and identical repeated inference.
                        ca = candidate[0].double().numpy()
                        ba = baseline[0].double().numpy()
                        p = np.exp(ba - ba.max()); p /= p.sum()
                        q = np.exp(ca - ca.max()); q /= q.sum()
                        independent_tv = float(.5*np.abs(p-q).sum())
                        assert abs(independent_tv-m['tv'][0]) < 1e-12
                        repeated = model(**inputs).logits[0]
                        assert torch.equal(repeated, candidate)
                        np.savez_compressed(folder / f'probe_{name}.npz', exact_logits=baseline[0].numpy(),
                                            candidate_logits=candidate[0].numpy())
                        checks.append(dict(split=split, case=name, independent_tv=independent_tv, repeat_identical=True))
                runner.save(folder / f'{sample:04}_local_errors.json', per_layer)
                print(f'{split}: {step+1}/{len(d["indices"])} paragraphs; {time.monotonic()-start:.1f}s', flush=True)
            count = sum(n for _, n in base_losses)
            bppl = math.exp(math.fsum(v*n for v, n in base_losses)/count)
            summary = dict(paragraphs=len(d['indices']), scored_positions=count, baseline_ppl=bppl, cases={})
            for name in cases:
                joined = {key: np.concatenate([m[key] for m in token_metrics[name]]) for key in token_metrics[name][0]}
                pp = math.exp(math.fsum(v*n for v, n in case_losses[name])/count)
                summary['cases'][name] = dict(
                    cells_total=specs[name]['cells_total'], cells_minus4_plus2=specs[name]['cells_minus4_plus2'],
                    same_input_gelu_mae=float(local_abs[name].sum()/(12*local_count)),
                    same_input_gelu_rmse=float(np.sqrt(local_square[name].sum()/(12*local_count))),
                    layer_gelu_mae=(local_abs[name]/local_count).tolist(),
                    mean_tv=float(joined['tv'].mean()), p95_tv=float(np.quantile(joined['tv'], .95)),
                    mean_kl=float(joined['kl'].mean()), mean_logit_rmse=float(joined['logit_rmse'].mean()),
                    mean_centered_logit_rmse=float(joined['centered_logit_rmse'].mean()),
                    top1_matches=int(joined['top1_match'].sum()), ppl=pp, relative_ppl_pct=100*(pp/bppl-1))
            summaries[split] = summary
            runner.save(out / 'summary.json', summaries)
    with (out / 'paragraph_metrics.csv').open('w') as f:
        writer = csv.DictWriter(f, fieldnames=list(raw_rows[0])); writer.writeheader(); writer.writerows(raw_rows)
    assert runner.sha(out / 'plan.json') == (out / 'plan.sha256').read_text().strip()
    runner.save(out / 'validation.json', dict(passed=True, kernel_checks=True,
                all_test_samples_reproduce_archived_nll_and_last_top1_exactly=True,
                all_validation_baseline_and_U2_reproduce_archived_scores_exactly=True,
                repeated_and_independent_metric_checks=checks,
                outside_scope_coefficients_identical_to_U1=True,
                baseline_self_distance_zero=all(np.all(v == 0) for k, v in metrics(baseline[:-1], baseline[:-1]).items() if k != 'top1_match'),
                plan_unchanged=True, no_candidate_tuning=True, elapsed_seconds=time.monotonic()-start))
    runner.save(out / 'artifact_hashes.json', {str(p.relative_to(out)): runner.sha(p) for p in out.rglob('*')
                if p.is_file() and p.name != 'artifact_hashes.json'})
    print('COMPLETE', str(out), flush=True)


if __name__ == '__main__':
    main()
