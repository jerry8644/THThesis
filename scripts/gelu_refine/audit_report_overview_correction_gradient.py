"""Audit all saved own-gradient runs and write the requested section ranking."""
import argparse
import csv
import json
import math
import shutil
from pathlib import Path

import numpy as np
import torch

import run as helpers
from count_layer_sections import write_csv
from overview_correction_gradient_sources import DIRECTORIES, PANELS, METRICS, PRIOR, frozen_inputs
from section_correction_gradient import slope_at


def read_csv(path):
    with path.open(encoding='utf-8-sig') as stream:
        return list(csv.DictReader(stream))


def close(a, b, absolute=1e-60):
    assert math.isclose(float(a), float(b), rel_tol=2e-12, abs_tol=absolute), (a, b)


def audit_version(name, directory, source, reused, oracle, rng):
    summary = json.loads((source/'summary.json').read_text())[name]
    if reused:
        receipt = json.loads((source/'reuse_validation.json').read_text())
        assert receipt['passed']
        for path, digest in receipt['source_hashes'].items():
            assert helpers.sha(Path(path)) == digest
        assert helpers.sha(PRIOR/'audit_validation.json') == receipt['original_audit_sha256']
        hashes = json.loads((PRIOR/'artifact_hashes.json').read_text())
        for suffix in ['all_layers.csv', 'per_layer.csv', 'samples.csv', 'sums.npz']:
            filename = f'{name}_{suffix}'
            assert helpers.sha(source/filename) == hashes[filename]
    else:
        manifest = json.loads((source/'manifest.json').read_text())
        assert manifest['status'] == 'complete' and manifest['limit'] is None
        assert manifest['gradient_source'] == 'variant'
        assert manifest['source_sha256'] == helpers.sha(Path(__file__).with_name('overview_section_correction_gradient.py'))
        assert manifest['paragraphs'] == 2185 and manifest['all_positions'] == 115896
        for path, digest in manifest['source_hashes'].items():
            assert helpers.sha(Path(path)) == digest, path
        for filename, digest in json.loads((source/'artifact_hashes.json').read_text()).items():
            assert helpers.sha(source/filename) == digest, filename
    with np.load(source/f'{name}_sums.npz') as table:
        nodes, count, sums = (table[k].copy() for k in ['nodes', 'count', 'sums'])
    assert np.all(count.sum(1) == 356032512) and int(count.sum()) == 4272390144
    if directory is None:
        assert np.array_equal(nodes, helpers.grid(2, []))
        values, slopes = helpers.coefficients(nodes, oracle)
    else:
        with np.load(directory/'coefficients.npz') as coeff:
            assert np.array_equal(nodes, coeff['nodes'])
            values, slopes = coeff['values'].copy(), coeff['cell_slopes'].copy()
    layer_rows = read_csv(source/f'{name}_per_layer.csv')
    pooled_rows = read_csv(source/f'{name}_all_layers.csv')
    for rows, pooled in [(layer_rows, False), (pooled_rows, True)]:
        assert len(rows) == (len(nodes)-1)*(1 if pooled else 12)
        for row in rows:
            assert row['version'] == name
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
                close(float(row['frequency_fraction'])*float(row['mean_paired_product']),
                      row['fraction_times_mean_paired_product'])
            else:
                assert np.all(a == 0)
                assert all(row[f] == '' for f in ['mean_signed_correction', 'mean_signed_gradient', 'mean_paired_product'])
    samples = read_csv(source/f'{name}_samples.csv')
    assert len(samples) == 2185
    assert sum(int(r['scored_positions']) for r in samples) == 113711
    close(math.fsum(float(r['paired_product_sum']) for r in samples), sums[:, 2].sum(), 1e-8)
    close(summary['paired_product_sum'], sums[:, 2].sum(), 1e-8)
    ppl = math.exp(math.fsum(float(r['mean_nll'])*int(r['scored_positions']) for r in samples)/113711)
    close(ppl, summary['ppl'])
    assert abs(ppl-METRICS[name]['ppl']) < 1e-4
    validation = summary['validation']
    assert validation['passed'] and validation['all_saved_predictions_match']
    assert validation['final_unscored_gradient_exact_zero']
    assert len(validation['pairing_checks']) == 24
    assert all(r['passed'] for r in validation['pairing_checks'])
    assert len(validation['finite_difference_checks']) == 6
    assert all(r['passed'] and r['best_relative_error'] < .02 for r in validation['finite_difference_checks'])
    # An independent full-value endpoint formula differentiated by autograd.
    raw = torch.tensor(np.r_[nodes, rng.uniform(-64, 64, 2000)], dtype=torch.float32)
    j = np.minimum(np.searchsorted(nodes, raw.numpy(), side='right')-1, len(nodes)-2)
    x = raw.double().requires_grad_(True)
    a, b = torch.from_numpy(nodes[j]), torch.from_numpy(nodes[j+1])
    h, t = b-a, (x-a)/(b-a)
    va = torch.tensor([float(oracle.exact(float(v))) for v in nodes[j]], dtype=torch.float64)
    vb = torch.tensor([float(oracle.exact(float(v))) for v in nodes[j+1]], dtype=torch.float64)
    sa = torch.tensor([float(oracle.derivative(float(v))) for v in nodes[j]], dtype=torch.float64)
    sb = torch.tensor([float(oracle.derivative(float(v))) for v in nodes[j+1]], dtype=torch.float64)
    y = ((2*t**3-3*t**2+1)*va + (t**3-2*t**2+t)*h*sa
         + (-2*t**3+3*t**2)*vb + (t**3-t**2)*h*sb)
    independent = torch.autograd.grad(y.sum(), x)[0]
    max_error = (slope_at(raw, nodes, values, slopes).double()-independent).abs().max().item()
    assert max_error < 6e-8
    return layer_rows, pooled_rows, summary, dict(
        passed=True, reused=reused, sections=len(nodes)-1, count=int(count.sum()),
        every_csv_average_and_product_matches=True, saved_predictions_match=True,
        finite_difference_checks=6, independent_derivative_points=len(raw),
        independent_derivative_max_error=max_error,
        finite_difference_max_relative_error=max(r['best_relative_error'] for r in validation['finite_difference_checks']))


def report(out, rows):
    denominator = 4272390144
    lines = ['# 總覽全部 22 版本：各範圍 GELU 頻率加權結果', '',
             '只列出 `[-16,6)`；每個版本合計 12 層，各自按 **p × 平均(d × g) 的絕對值由大到小排序**。所有數值保留正負號。', '',
             'd = 精確 erf GELU − 該版本近似 GELU；g = 該版本總扣分對 GELU 輸出的梯度。每個 GELU 的 d 與自己的 g 先相乘，再取平均。', '',
             'p = 該範圍次數 ÷ 該版本全部 4,272,390,144 個 GELU。頻率 (%) 計算時先除以 100；篩選範圍後不重新縮放頻率。', '',
             '範圍維持左含右不含；相同絕對值時按左端點排列。`1e-3` = `0.001`。', '',
             '資料：GPT-2、WikiText-2 test、2,185 段、每段最多 64 個位置、全部 12 層；最後一個不計分的位置仍納入頻率，梯度為 0。', '',
             'B0、B1、I2 沿用已驗證資料；其餘 19 個版本重新計算各自的梯度。版本順序與指定總覽相同。', '']
    expected, order, row_counts = {}, {}, {}
    for panel in PANELS:
        name = panel['id']
        selected = [r for r in rows if r['version'] == name and float(r['left']) >= -16 and float(r['right']) <= 6]
        native_order = sorted(selected, key=lambda r: float(r['left']))
        assert float(native_order[0]['left']) == -16 and float(native_order[-1]['right']) == 6
        assert all(a['right'] == b['left'] for a, b in zip(native_order, native_order[1:]))
        selected.sort(key=lambda r: (-abs(float(r['fraction_times_mean_paired_product'])), float(r['left'])))
        magnitudes = [abs(float(r['fraction_times_mean_paired_product'])) for r in selected]
        assert all(a >= b for a, b in zip(magnitudes, magnitudes[1:]))
        lines += [f'## {name}', '', panel['title'], '',
                  '| 排名 | 範圍 | 次數 | 頻率 (%) | 平均修正量 d | 平均梯度 g | 平均(d × g) | 結果 p × 平均(d × g) |',
                  '|---:|---|---:|---:|---:|---:|---:|---:|']
        expected[name], order[name], row_counts[name] = [], [], len(selected)
        for rank, r in enumerate(selected, 1):
            p = int(r['count'])/denominator
            close(p, r['frequency_fraction'])
            q = p*float(r['mean_paired_product']) if int(r['count']) else 0.
            close(q, r['fraction_times_mean_paired_product'])
            interval = f"[{float(r['left']):g}, {float(r['right']):g})"
            cells = [str(rank), interval, f"{int(r['count']):,}", f"{float(r['frequency_pct']):.8f}",
                     *[f'{float(r[k]):+.8e}' if r[k] else '-' for k in
                       ['mean_signed_correction', 'mean_signed_gradient', 'mean_paired_product']],
                     f'{float(r["fraction_times_mean_paired_product"]):+.8e}']
            expected[name].append(cells)
            order[name].append(interval)
            lines.append('| ' + ' | '.join(cells) + ' |')
        lines.append('')
    assert sum(row_counts.values()) == 589
    target = out/'report_minus16_to6.md'
    target.write_text('\n'.join(lines)+'\n')
    parsed, name = {}, None
    for line in target.read_text().splitlines():
        if line.startswith('## '):
            name = line[3:]
            parsed[name] = []
        elif line.startswith('| ') and line.split('|')[1].strip().isdigit():
            parsed[name].append([x.strip() for x in line.strip('|').split('|')])
    assert parsed == expected
    return dict(passed=True, report=str(target), markdown_sha256=helpers.sha(target),
                range='[-16,6)', scope='12 layers pooled separately for each version',
                version_tables=22, range_rows=589, rows_per_version=row_counts,
                frequency_denominator=denominator, signed_values_preserved=True,
                sort='descending abs(p * mean(d*g)), then ascending left endpoint',
                all_report_cells_match_original=True, range_order=order)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('source', type=Path)
    args = parser.parse_args()
    out = args.source.resolve()
    manifest = json.loads((out/'manifest.json').read_text())
    assert manifest['status'] in ['computed', 'complete']
    assert frozen_inputs() == manifest['overview_inputs']
    scope = json.loads((out/'pdf_scope_validation.json').read_text())
    assert scope['passed'] and scope['versions'] == list(DIRECTORIES)
    assert helpers.sha(Path(scope['pdf'])) == scope['pdf_sha256']
    oracle = helpers.load_module(helpers.DEFAULT_REFERENCE/'run_model.py', 'all_overview_gradient_oracle')
    rng = np.random.default_rng(20261012)
    layers, pooled, summaries, audits = [], [], {}, {}
    for name, directory in DIRECTORIES.items():
        reused = name in ['B0', 'B1', 'I2']
        source = out/'reused' if reused else out/'versions'/name
        lr, pr, summary, receipt = audit_version(name, directory, source, reused, oracle, rng)
        layers.extend(lr)
        pooled.extend(pr)
        summaries[name], audits[name] = summary, receipt
        print(f'AUDIT PASSED {name}', flush=True)
    write_csv(out/'all_versions_per_layer.csv', layers)
    write_csv(out/'all_versions_all_layers.csv', pooled)
    helpers.save(out/'summary.json', summaries)
    helpers.save(out/'audit_validation.json', dict(passed=True, versions=audits,
                 version_count=22, pooled_rows=len(pooled), layer_rows=len(layers),
                 overview_inputs_unchanged=True, reused_versions_unchanged=True))
    helpers.save(out/'report_validation.json', report(out, pooled))
    snapshot = out/'source'
    snapshot.mkdir(exist_ok=True)
    for filename in ['overview_correction_gradient_sources.py', 'overview_section_correction_gradient.py',
                     'run_overview_section_correction_gradient.py', 'audit_report_overview_correction_gradient.py',
                     'section_correction_gradient.py', 'count_layer_sections.py', 'run.py']:
        shutil.copy2(Path(__file__).with_name(filename), snapshot/filename)
    assert frozen_inputs() == manifest['overview_inputs']
    manifest.update(status='complete')
    helpers.save(out/'manifest.json', manifest)
    helpers.save(out/'artifact_hashes.json', {str(p.relative_to(out)): helpers.sha(p)
                 for p in out.rglob('*') if p.is_file() and p.name != 'artifact_hashes.json'})
    print('COMPLETE: 22 version tables, 589 ranked sections', flush=True)


if __name__ == '__main__':
    main()
