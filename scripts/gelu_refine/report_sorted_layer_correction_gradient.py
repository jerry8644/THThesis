"""Write the requested Markdown range report, ranked by signed result magnitude."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sci(value):
    return '-' if value == '' else f'{float(value):+.8e}'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    source, out = args.source.resolve(), args.output.resolve()
    assert not out.exists(), 'Use a new output directory'
    assert json.loads((source/'audit_validation.json').read_text())['passed']
    path = source/'all_versions_per_layer.csv'
    digest = sha(path)
    assert digest == json.loads((source/'artifact_hashes.json').read_text())[path.name]
    with path.open(encoding='utf-8-sig') as stream:
        original = list(csv.DictReader(stream))
    rows = [r for r in original if float(r['left']) >= -16 and float(r['right']) <= 6]
    assert len(rows) == 432
    denominator = 356032512
    for r in rows:
        n = int(r['count'])
        p = float(r['frequency_fraction'])
        q = float(r['fraction_times_mean_paired_product'])
        assert math.isclose(p, n/denominator, rel_tol=1e-12, abs_tol=1e-20)
        expected = p*float(r['mean_paired_product']) if n else 0.
        assert math.isclose(q, expected, rel_tol=1e-12, abs_tol=1e-60)
    lines = [
        '# B0 B1 I2 各層 GELU 頻率加權結果', '',
        '只列出 `[-16,6)` 的 section，維持原本左含右不含的分界。', '',
        '結果 **Q = p × 平均(d × g)**。d 是「精確 GELU − 該版本近似 GELU」；g 是該版本總扣分對 GELU 輸出的梯度。每個 GELU 的 d 與自己的 g 先相乘，再取平均。', '',
        '每層 p = 該 section 次數 ÷ 該層全部 356,032,512 個 GELU；表中的頻率 (%) 計算時先除以 100。篩選範圍後不重新縮放頻率。', '',
        '每個版本的層按「範圍加總 ΣQ」的絕對值由大到小排列；每層內的 section 也按 Q 的絕對值由大到小排列。結果保留正負號；相同絕對值時，層按層號、section 按左端點排列。', '',
        '`1e-3` = `0.001`；`-` 表示該 section 沒有資料。每段最後位置仍計入次數，其梯度與乘積為 0。', '',
    ]
    groups, rankings = {}, {}
    for version in ['B0', 'B1', 'I2']:
        group = {}
        for layer in range(1, 13):
            selected = [r for r in rows if r['version'] == version and int(r['layer']) == layer]
            assert len(selected) == {'B0': 11, 'B1': 13, 'I2': 12}[version]
            selected.sort(key=lambda r: (-abs(float(r['fraction_times_mean_paired_product'])), float(r['left'])))
            magnitudes = [abs(float(r['fraction_times_mean_paired_product'])) for r in selected]
            assert all(a >= b for a, b in zip(magnitudes, magnitudes[1:]))
            total = math.fsum(float(r['fraction_times_mean_paired_product']) for r in selected)
            group[layer] = dict(rows=selected, total=total)
        order = sorted(group, key=lambda layer: (-abs(group[layer]['total']), layer))
        assert all(abs(group[a]['total']) >= abs(group[b]['total']) for a, b in zip(order, order[1:]))
        groups[version] = group
        rankings[version] = order
        lines += [f'## {version}', '', '### 層排序', '',
                  '| 排名 | 層 | 範圍加總 ΣQ |', '|---:|---:|---:|']
        for rank, layer in enumerate(order, 1):
            lines.append(f"| {rank} | {layer} | {group[layer]['total']:+.8e} |")
        lines.append('')
        for layer in order:
            lines += [f'### 第 {layer} 層', '',
                      '| section | 次數 | 頻率 (%) | 平均修正量 d | 平均梯度 g | 平均(d × g) | 結果 p × 平均(d × g) |',
                      '|---|---:|---:|---:|---:|---:|---:|']
            for r in group[layer]['rows']:
                cells = [f"[{float(r['left']):g}, {float(r['right']):g})", f"{int(r['count']):,}",
                         f"{float(r['frequency_pct']):.8f}",
                         *[sci(r[k]) for k in ['mean_signed_correction', 'mean_signed_gradient',
                              'mean_paired_product', 'fraction_times_mean_paired_product']]]
                lines.append('| ' + ' | '.join(cells) + ' |')
            lines.append('')
    out.mkdir(parents=True)
    target = out/'report.md'
    target.write_text('\n'.join(lines)+'\n')
    # Read the actual Markdown back and verify each displayed row and order.
    written = target.read_text().splitlines()
    parsed = {}
    current_version = current_layer = None
    for line in written:
        if line in ['## B0', '## B1', '## I2']:
            current_version = line[3:]
            current_layer = None
        elif line.startswith('### 第 '):
            current_layer = int(line.split()[2])
            parsed[(current_version, current_layer)] = []
        elif line.startswith('| ['):
            assert current_version and current_layer
            parsed[(current_version, current_layer)].append([cell.strip() for cell in line.strip('|').split('|')])
    assert len(parsed) == 36 and sum(map(len, parsed.values())) == 432
    for (version, layer), exported in parsed.items():
        expected = groups[version][layer]['rows']
        assert len(exported) == len(expected)
        for cells, r in zip(exported, expected):
            assert cells[0] == f"[{float(r['left']):g}, {float(r['right']):g})"
            assert int(cells[1].replace(',', '')) == int(r['count'])
            assert cells[2] == f"{float(r['frequency_pct']):.8f}"
            for cell, field in zip(cells[3:], ['mean_signed_correction', 'mean_signed_gradient',
                                              'mean_paired_product', 'fraction_times_mean_paired_product']):
                assert cell == sci(r[field])
    assert sha(path) == digest
    receipt = dict(passed=True, source=str(path), source_sha256=digest,
                   range='[-16,6)', section_rows=432, layer_tables=36,
                   rows_per_layer={'B0': 11, 'B1': 13, 'I2': 12},
                   frequency_denominator_per_layer=denominator,
                   section_sort='descending absolute Q, then ascending left endpoint',
                   layer_sort='descending absolute sum(Q) in range, then ascending layer number',
                   signed_values_preserved=True, all_exported_cells_match_original=True,
                   source_unchanged=True, layer_order=rankings, markdown_sha256=sha(target))
    (out/'validation.json').write_text(json.dumps(receipt, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps(dict(report=str(target), section_rows=432, layer_tables=36, layer_order=rankings), ensure_ascii=False))


if __name__ == '__main__':
    main()
