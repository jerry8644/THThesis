"""Audit full section exports against earlier runs and independent derivatives."""
import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
import torch

import run as helpers
from count_layer_sections import VARIANTS
from section_correction_gradient import FREQUENCY, slope_at


def close(a, b):
    assert math.isclose(float(a), float(b), rel_tol=2e-12, abs_tol=1e-10), (a, b)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('source', type=Path)
    args = parser.parse_args()
    out = args.source.resolve()
    manifest = json.loads((out/'manifest.json').read_text())
    summary = json.loads((out/'summary.json').read_text())
    assert manifest['status'] == 'complete' and manifest['limit'] is None
    assert manifest['gradient_source'] == 'variant'
    for path, digest in manifest['source_hashes'].items():
        assert helpers.sha(Path(path)) == digest, path
    for filename, digest in json.loads((out/'artifact_hashes.json').read_text()).items():
        assert helpers.sha(out/filename) == digest, filename
    all_rows = list(csv.DictReader((out/'all_versions_per_layer.csv').open(encoding='utf-8-sig')))
    pooled_rows = list(csv.DictReader((out/'all_versions_all_layers.csv').open(encoding='utf-8-sig')))
    assert len(all_rows) == 2340 and len(pooled_rows) == 195
    oracle = helpers.load_module(helpers.DEFAULT_REFERENCE/'run_model.py', 'audit_pairing_reference')
    rng = np.random.default_rng(20261012)
    results = {}
    for name, directory in VARIANTS.items():
        table = np.load(out/f'{name}_sums.npz')
        nodes, count, sums = table['nodes'], table['count'], table['sums']
        prior = np.load(FREQUENCY/f'{name}_counts.npz')
        assert np.array_equal(nodes, prior['nodes']) and np.array_equal(count, prior['counts'])
        assert np.all(count.sum(1) == 356032512) and count.sum() == 4272390144
        for rows, pooled in [(all_rows, False), (pooled_rows, True)]:
            selected = [r for r in rows if r['version'] == name]
            assert len(selected) == (len(nodes)-1)*(1 if pooled else 12)
            for row in selected:
                j = int(row['section'])-1
                layer = None if pooled else int(row['layer'])-1
                n = int(count[:, j].sum() if pooled else count[layer, j])
                a = sums[:, :, j].sum(0) if pooled else sums[layer, :, j]
                denominator = 4272390144 if pooled else 356032512
                assert int(row['count']) == n
                assert float(row['left']) == nodes[j] and float(row['right']) == nodes[j+1]
                close(row['frequency_fraction'], n/denominator)
                close(row['frequency_pct'], 100*n/denominator)
                close(row['sum_signed_correction'], a[0])
                close(row['sum_signed_gradient'], a[1])
                close(row['count_times_mean_paired_product'], a[2])
                close(row['fraction_times_mean_paired_product'], a[2]/denominator)
                if n:
                    for field, v in zip(['mean_signed_correction', 'mean_signed_gradient', 'mean_paired_product'], a):
                        close(row[field], v/n)
                    close(n*float(row['mean_paired_product']), a[2])
                else:
                    assert all(row[f] == '' for f in ['mean_signed_correction', 'mean_signed_gradient', 'mean_paired_product'])
                    assert np.all(a == 0)
        correction = json.loads((helpers.ROOT/f'output/gpt2-{name.lower()}-layer-signed-correction-2026-10-12/summary.json').read_text())
        for layer, row in enumerate(correction['layers']):
            assert abs(sums[layer, 0].sum()/356032512-row['signed_mean']) < 1e-12
        close(summary[name]['paired_product_sum'], sums[:, 2].sum())
        sample_rows = list(csv.DictReader((out/f'{name}_samples.csv').open(encoding='utf-8-sig')))
        assert len(sample_rows) == 2185 and sum(int(r['scored_positions']) for r in sample_rows) == 113711
        close(math.fsum(float(r['paired_product_sum']) for r in sample_rows), sums[:, 2].sum())
        validation = summary[name]['validation']
        assert all(x['passed'] for x in validation['finite_difference_checks'])
        assert len(validation['finite_difference_checks']) == 6
        assert len(validation['pairing_checks']) == 24
        # Differentiate the classic full-value endpoint formula independently.
        if directory is None:
            values, slopes = helpers.coefficients(nodes, oracle)
        else:
            coefficients = np.load(directory/'coefficients.npz')
            values, slopes = coefficients['values'], coefficients['cell_slopes']
        raw = torch.tensor(np.r_[nodes, rng.uniform(-64, 64, 2000)], dtype=torch.float32)
        j = np.minimum(np.searchsorted(nodes, raw.numpy(), side='right')-1, len(nodes)-2)
        x = raw.double().requires_grad_(True)
        a, b = torch.from_numpy(nodes[j]), torch.from_numpy(nodes[j+1])
        h = b-a
        t = (x-a)/h
        va = torch.tensor([float(oracle.exact(float(v))) for v in nodes[j]], dtype=torch.float64)
        vb = torch.tensor([float(oracle.exact(float(v))) for v in nodes[j+1]], dtype=torch.float64)
        sa = torch.tensor([float(oracle.derivative(float(v))) for v in nodes[j]], dtype=torch.float64)
        sb = torch.tensor([float(oracle.derivative(float(v))) for v in nodes[j+1]], dtype=torch.float64)
        y = (2*t**3-3*t**2+1)*va+(t**3-2*t**2+t)*h*sa+(-2*t**3+3*t**2)*vb+(t**3-t**2)*h*sb
        independent = torch.autograd.grad(y.sum(), x)[0]
        max_error = (slope_at(raw, nodes, values, slopes).double()-independent).abs().max().item()
        assert max_error < 6e-8
        results[name] = dict(passed=True, count=int(count.sum()), sections=len(nodes)-1,
                             prior_frequency_counts_exact=True, prior_correction_means_match=True,
                             every_csv_average_and_product_matches=True, finite_difference_checks=6,
                             independent_derivative_points=len(raw), independent_derivative_max_error=max_error)
    receipt = dict(passed=True, gradient_source='each variant', pooled_rows=195, layer_rows=2340,
                   source_hashes_unchanged=True, exported_hashes_match=True, versions=results)
    helpers.save(out/'audit_validation.json', receipt)
    print(json.dumps(receipt, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
