"""Pair each actual GELU correction with its own output gradient, then group.

Native float32 forward outputs are preserved. Variant gradients differentiate
the underlying continuous Hermite polynomial, before output rounding.
"""
import argparse
import ctypes
import csv
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import snapshot_download
from transformers import GPT2LMHeadModel

import run as helpers
from count_layer_sections import bin_indices, write_csv
from overview_correction_gradient_sources import DIRECTORIES, METRICS, frozen_inputs

ROOT, REF = helpers.ROOT, helpers.DEFAULT_REFERENCE
FREQUENCY = ROOT / 'output/gpt2-gelu-section-frequency-2026-10-12'


def slope_at(x, nodes, values, slopes):
    a = x.detach().contiguous().numpy().astype(np.float64)
    j = bin_indices(a, nodes)
    h = nodes[j + 1] - nodes[j]
    t = (a - nodes[j]) / h
    # Derivatives of the four Hermite basis polynomials.
    derivative = ((6*t*t - 6*t)*values[j]/h
                  + (3*t*t - 4*t + 1)*slopes[2*j]
                  + (-6*t*t + 6*t)*values[j + 1]/h
                  + (3*t*t - 2*t)*slopes[2*j + 1]
                  + (nodes[j] >= 0))
    return torch.from_numpy(derivative.astype(np.float32))


class NativeDifferentiable(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, operator):
        y = operator(x.detach())
        ctx.save_for_backward(slope_at(x, operator.nodes, operator.values, operator.slopes))
        return y

    @staticmethod
    def backward(ctx, incoming):
        (derivative,) = ctx.saved_tensors
        return incoming * derivative, None


class Capture(torch.nn.Module):
    def __init__(self, operator=None):
        super().__init__()
        self.operator = operator

    def forward(self, x):
        self.x = x.detach()
        if self.operator is None:
            self.y = torch.nn.functional.gelu(x, approximate='none')
        else:
            self.y = NativeDifferentiable.apply(x, self.operator)
        if torch.is_grad_enabled() and not self.y.requires_grad:
            self.y.requires_grad_(True)
        return self.y


def finite_checks(model, acts, tokens, grads, sample):
    checks = []
    for layer in [0, 5, 11]:
        # A signed unit direction provides a measurable derivative check.
        # Actual corrections can almost cancel and fall below float32 noise.
        for kind in ['gradient_sign']:
            direction = grads[layer].detach().sign()
            expected = float((grads[layer].double()*direction.double()).sum())
            epsilons = [.001, .0003]
            estimates = []
            for epsilon in epsilons:
                losses = []
                for sign in [-1, 1]:
                    handle = acts[layer].register_forward_hook(
                        lambda m, inputs, y, s=sign, e=epsilon, d=direction: y + s*e*d)
                    try:
                        with torch.no_grad():
                            logits = model(input_ids=tokens, attention_mask=torch.ones_like(tokens),
                                           use_cache=False).logits
                            loss = torch.nn.functional.cross_entropy(
                                logits[:, :-1].double().reshape(-1, logits.shape[-1]),
                                tokens[:, 1:].reshape(-1), reduction='sum').item()
                        losses.append(loss)
                    finally:
                        handle.remove()
                estimates.append(dict(epsilon=epsilon, estimate=(losses[1]-losses[0])/(2*epsilon)))
            error = min(abs(r['estimate']-expected)/max(abs(expected), 1e-6) for r in estimates)
            assert error < .02, (sample, layer, kind, expected, estimates)
            checks.append(dict(sample=sample, layer=layer+1, kind=kind, expected=expected,
                               estimates=estimates, best_relative_error=error, passed=True))
    return checks


def rows_for(version, layer, nodes, count, sums, denominator):
    result = []
    for j, (left, right) in enumerate(zip(nodes, nodes[1:])):
        n = int(count[j])
        d, g, dg = (float(sums[k, j]) for k in range(3))
        # A zero-frequency section has no average. Its sum is exactly zero.
        result.append(dict(version=version, layer=layer, section=j+1,
                           left=float(left), right=float(right), right_inclusive=j == len(nodes)-2,
                           count=n, frequency_fraction=n/denominator, frequency_pct=100*n/denominator,
                           mean_signed_correction=d/n if n else None,
                           mean_signed_gradient=g/n if n else None,
                           mean_paired_product=dg/n if n else None,
                           count_times_mean_paired_product=dg,
                           fraction_times_mean_paired_product=dg/denominator,
                           sum_signed_correction=d, sum_signed_gradient=g,
                           product_of_separate_means=(d/n)*(g/n) if n else None))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--limit', type=int)
    parser.add_argument('--version', required=True, choices=list(DIRECTORIES))
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--gradient-source', choices=['variant', 'erf'], default='variant')
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    source_hashes = frozen_inputs()

    def verify(path, digest):
        assert helpers.sha(path) == digest, str(path)
        source_hashes[str(path)] = digest

    reference_manifest = json.loads((REF/'manifest.json').read_text())
    ref_hashes = json.loads((REF/'artifact_hashes.json').read_text())
    for name in ['token_ids.json', 'h2.json', 'baseline_erf.json', 'run_model.py']:
        verify(REF/name, ref_hashes[name])
    verify(Path(reference_manifest['dataset_path']), reference_manifest['dataset_sha256'])
    frequency_summary = json.loads((FREQUENCY/'summary.json').read_text())
    verify(FREQUENCY/'summary.json', helpers.sha(FREQUENCY/'summary.json'))
    assert json.loads((FREQUENCY/'audit_validation.json').read_text())['passed']
    modelpath = Path(snapshot_download('gpt2', local_files_only=True))
    assert modelpath.name == reference_manifest['model_revision']
    for name, digest in reference_manifest['model_files'].items():
        verify(modelpath/name, digest)
    assert torch.__version__ == reference_manifest['torch']
    assert __import__('transformers').__version__ == reference_manifest['transformers']
    ids = json.loads((REF/'token_ids.json').read_text())
    assert len(ids) == 2185 and sum(map(len, ids)) == 115896
    sequence = ids[:args.limit] if args.limit else ids
    all_positions = sum(map(len, sequence))
    scored_positions = sum(len(x)-1 for x in sequence)
    source = helpers.load_module(REF/'run_model.py', 'paired_reference')
    torch.set_num_threads(args.threads)
    torch.manual_seed(0)
    torch.use_deterministic_algorithms(True)
    model = GPT2LMHeadModel.from_pretrained(modelpath, local_files_only=True,
                                           attn_implementation='eager').eval()
    model.requires_grad_(False)
    baseline = json.loads((REF/'baseline_erf.json').read_text())
    baseline_acts = [Capture() for _ in range(12)]
    manifest = dict(status='running', gradient_source=args.gradient_source,
                    correction='float64(erf_float32(x_variant))-float64(Hermite_float32(x_variant))',
                    gradient='d(sum next-token NLL)/d(GELU output)',
                    pairing='same paragraph, layer, token position, channel; multiply before averaging',
                    frequency='count of actual variant GELU inputs in each native section',
                    final_unscored_positions='included with exactly zero gradient',
                    derivative_rounding='analytic derivative of continuous Hermite before float32 output rounding',
                    paragraphs=len(sequence), all_positions=all_positions, scored_positions=scored_positions,
                    limit=args.limit, source_sha256=helpers.sha(Path(__file__)))
    helpers.save(out/'manifest.json', manifest)
    all_layer_rows, all_pooled_rows, summaries = [], [], {}
    for version, directory in {args.version: DIRECTORIES[args.version]}.items():
        phase_start = time.monotonic()
        if directory is None:
            nodes = helpers.grid(2, [])
            coeff = helpers.coefficients(nodes, source)
            saved = json.loads((REF/'h2.json').read_text())
            libpath = DIRECTORIES['B1']/'hermite.dylib'
        else:
            hashes = json.loads((directory/'artifact_hashes.json').read_text())
            for name in ['coefficients.npz', 'refined.json', 'manifest.json', 'hermite.dylib']:
                verify(directory/name, hashes[name])
            with np.load(directory/'coefficients.npz') as table:
                nodes = table['nodes'].copy()
                coeff = table['values'].copy(), table['cell_slopes'].copy()
            saved = json.loads((directory/'refined.json').read_text())
            libpath = directory/'hermite.dylib'
        library = ctypes.CDLL(str(libpath))
        library.hermite.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t,
                                   ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                                   ctypes.c_int, ctypes.c_void_p]
        library.hermite.restype = ctypes.c_int
        acts = [Capture(helpers.Hermite(nodes, *coeff, library)) for _ in range(12)]
        count = np.zeros((12, len(nodes)-1), dtype=np.int64)
        sums = np.zeros((12, 3, len(nodes)-1), dtype=np.float64)
        abs_corrections = np.zeros(12)
        sample_rows, checks, pair_checks = [], [], []
        max_nll_diff = 0.
        for sample, tokens in enumerate(sequence):
            x = torch.tensor([tokens])
            reference_grads = None
            if args.gradient_source == 'erf' and len(tokens) > 1:
                for block, act in zip(model.transformer.h, baseline_acts):
                    block.mlp.act = act
                zz = model(input_ids=x, attention_mask=torch.ones_like(x), use_cache=False).logits
                ll = torch.nn.functional.cross_entropy(zz[:, :-1].reshape(-1, zz.shape[-1]),
                                                       x[:, 1:].reshape(-1), reduction='sum')
                assert abs(ll.item()/(len(tokens)-1)-baseline['samples'][sample]['nll']) < 5e-5
                reference_grads = torch.autograd.grad(ll, [a.y for a in baseline_acts])
            for block, act in zip(model.transformer.h, acts):
                block.mlp.act = act
            with torch.set_grad_enabled(args.gradient_source == 'variant'):
                logits = model(input_ids=x, attention_mask=torch.ones_like(x), use_cache=False).logits
                top1 = int(logits[0, -1].argmax())
                assert top1 == saved['samples'][sample]['last_top1'], (version, sample, top1)
                if len(tokens) > 1:
                    loss = torch.nn.functional.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]),
                                                             x[:, 1:].reshape(-1), reduction='sum')
                    mean_loss = torch.nn.functional.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]),
                                                                  x[:, 1:].reshape(-1)).item()
                    diff = abs(mean_loss - saved['samples'][sample]['nll'])
                    assert diff < 5e-5, (version, sample, diff)
                    max_nll_diff = max(max_nll_diff, diff)
                    grads = (torch.autograd.grad(loss, [a.y for a in acts])
                             if args.gradient_source == 'variant' else reference_grads)
                else:
                    mean_loss = 0.
                    grads = [torch.zeros_like(a.y) for a in acts]
            sample_total = 0.
            for layer, (act, grad) in enumerate(zip(acts, grads)):
                assert torch.count_nonzero(grad[:, -1]).item() == 0
                flat_x = act.x.numpy().reshape(-1)
                delta = (torch.nn.functional.gelu(act.x, approximate='none').numpy().astype(np.float64)
                         - act.y.detach().numpy().astype(np.float64)).reshape(-1)
                g = grad.detach().numpy().astype(np.float64).reshape(-1)
                product = delta*g
                assert np.isfinite(product).all()
                index = bin_indices(flat_x, nodes)
                count[layer] += np.bincount(index, minlength=len(nodes)-1)
                direct = float(product.sum())
                sample_total += direct
                for k, v in enumerate([delta, g, product]):
                    grouped = np.bincount(index, weights=v, minlength=len(nodes)-1)
                    sums[layer, k] += grouped
                    assert math.isclose(float(grouped.sum()), float(v.sum()), rel_tol=1e-11, abs_tol=1e-9)
                abs_corrections[layer] += np.abs(delta).sum()
                if sample in [0, len(sequence)-1]:
                    # Independent histogram also verifies dense grids efficiently.
                    independent_count, _ = np.histogram(flat_x, bins=nodes)
                    independent_product, _ = np.histogram(flat_x, bins=nodes, weights=product)
                    grouped_count = np.bincount(index, minlength=len(nodes)-1)
                    grouped_product = np.bincount(index, weights=product, minlength=len(nodes)-1)
                    assert np.array_equal(independent_count, grouped_count)
                    assert np.allclose(independent_product, grouped_product, rtol=1e-10, atol=1e-9)
                    pair_checks.append(dict(sample=sample, layer=layer+1, passed=True))
            sample_rows.append(dict(sample=sample, scored_positions=len(tokens)-1,
                                    mean_nll=mean_loss, paired_product_sum=sample_total))
            if sample in [0, 100] and args.gradient_source == 'variant':
                # Hooks overwrite captured values, so check only after aggregation.
                checks.extend(finite_checks(model, acts, x, grads, sample))
            for act in acts + baseline_acts:
                act.x = act.y = None
            if sample % 100 == 0 or sample == len(sequence)-1:
                print(f'{version}: {sample+1}/{len(sequence)}; {time.monotonic()-phase_start:.1f}s', flush=True)
                helpers.save(out/'progress.json', dict(version=version, paragraphs_done=sample+1,
                                                       completed_versions=list(summaries)))
        denominator = all_positions*3072
        assert np.all(count.sum(axis=1) == denominator)
        if not args.limit and version in ['B0', 'B1', 'I2']:
            with np.load(FREQUENCY/f'{version}_counts.npz') as prior:
                assert np.array_equal(nodes, prior['nodes'])
                assert np.array_equal(count, prior['counts']), version
            correction_path = ROOT/f'output/gpt2-{version.lower()}-layer-signed-correction-2026-10-12/summary.json'
            prior = json.loads(correction_path.read_text())
            verify(correction_path, helpers.sha(correction_path))
            for layer, r in enumerate(prior['layers']):
                assert abs(sums[layer, 0].sum()/denominator-r['signed_mean']) < 1e-12
                assert abs(abs_corrections[layer]/denominator-r['mean_absolute_correction']) < 1e-12
        layer_rows = []
        for layer in range(12):
            layer_rows.extend(rows_for(version, layer+1, nodes, count[layer], sums[layer], denominator))
        pooled_rows = rows_for(version, 'all', nodes, count.sum(0), sums.sum(0), 12*denominator)
        assert saved['ppl'] == METRICS[version]['ppl']
        paired_sum = float(sums[:, 2].sum())
        assert math.isclose(paired_sum, math.fsum(r['paired_product_sum'] for r in sample_rows),
                            rel_tol=1e-11, abs_tol=1e-8)
        ppl = math.exp(math.fsum(r['mean_nll']*r['scored_positions'] for r in sample_rows)/scored_positions)
        if not args.limit:
            assert abs(ppl-saved['ppl']) < 1e-4
        write_csv(out/f'{version}_per_layer.csv', layer_rows)
        write_csv(out/f'{version}_all_layers.csv', pooled_rows)
        write_csv(out/f'{version}_samples.csv', sample_rows)
        np.savez_compressed(out/f'{version}_sums.npz', nodes=nodes, count=count, sums=sums,
                            sum_names=np.array(['signed_correction', 'signed_gradient', 'paired_product']))
        all_layer_rows.extend(layer_rows)
        all_pooled_rows.extend(pooled_rows)
        summaries[version] = dict(section_count=len(nodes)-1, count=int(count.sum()), ppl=ppl,
                                  paired_product_sum=paired_sum, total_mean_paired_product=paired_sum/(12*denominator),
                                  first_order_mean_nll_change=paired_sum/scored_positions,
                                  first_order_ppl=ppl*math.exp(paired_sum/scored_positions),
                                  validation=dict(passed=True, all_saved_predictions_match=True,
                                      max_saved_mean_nll_difference=max_nll_diff,
                                      prior_section_counts_match=not bool(args.limit) if version in ['B0', 'B1', 'I2'] else None,
                                      prior_layer_signed_and_absolute_corrections_match=not bool(args.limit) if version in ['B0', 'B1', 'I2'] else None,
                                      final_unscored_gradient_exact_zero=True,
                                      pairing_checks=pair_checks, finite_difference_checks=checks),
                                  seconds=time.monotonic()-phase_start)
        helpers.save(out/'summary.json', summaries)
    write_csv(out/'all_versions_per_layer.csv', all_layer_rows)
    write_csv(out/'all_versions_all_layers.csv', all_pooled_rows)
    manifest.update(status='complete', source_hashes=source_hashes, seconds=time.monotonic()-started)
    helpers.save(out/'manifest.json', manifest)
    helpers.save(out/'artifact_hashes.json', {p.name: helpers.sha(p) for p in out.iterdir() if p.is_file()})
    print(f'COMPLETE {args.version}: {time.monotonic()-started:.1f}s', flush=True)


if __name__ == '__main__':
    main()
