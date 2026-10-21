"""Rank each version's pooled sections by absolute frequency-weighted result."""
import argparse
import csv
import hashlib
import json
import math
import shutil
from pathlib import Path


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--report', type=Path, required=True)
    args = parser.parse_args()
    source, target = args.source.resolve(), args.report.resolve()
    assert json.loads((source/'audit_validation.json').read_text())['passed']
    path = source/'all_versions_all_layers.csv'
    digest = sha(path)
    assert digest == json.loads((source/'artifact_hashes.json').read_text())[path.name]
    with path.open(encoding='utf-8-sig') as stream:
        rows = [r for r in csv.DictReader(stream) if float(r['left']) >= -16 and float(r['right']) <= 6]
    assert len(rows) == 36
    denominator = 4272390144
    lines = ['# B0 B1 I2 各範圍 GELU 頻率加權結果', '',
             '只列出 `[-16,6)` 的範圍；每個版本合計 12 層，獨立按 **p × 平均(d × g) 的絕對值由大到小排序**。數值保留正負號。', '',
             'd = 精確 GELU − 該版本近似 GELU；g = 該版本總扣分對 GELU 輸出的梯度。每個 GELU 的 d 與自己的 g 先相乘，再取平均。', '',
             'p = 該範圍次數 ÷ 該版本全部 4,272,390,144 個 GELU。頻率 (%) 計算時先除以 100；篩選範圍後不重新縮放頻率。', '',
             '範圍維持左含右不含；相同絕對值時按左端點排列。`1e-3` = `0.001`。', '']
    expected, order = {}, {}
    for version in ['B0', 'B1', 'I2']:
        selected = [r for r in rows if r['version'] == version]
        assert len(selected) == {'B0': 11, 'B1': 13, 'I2': 12}[version]
        selected.sort(key=lambda r: (-abs(float(r['fraction_times_mean_paired_product'])), float(r['left'])))
        values = [abs(float(r['fraction_times_mean_paired_product'])) for r in selected]
        assert all(a >= b for a, b in zip(values, values[1:]))
        lines += [f'## {version}', '',
                  '| 排名 | 範圍 | 次數 | 頻率 (%) | 平均修正量 d | 平均梯度 g | 平均(d × g) | 結果 p × 平均(d × g) |',
                  '|---:|---|---:|---:|---:|---:|---:|---:|']
        expected[version], order[version] = [], []
        for rank, r in enumerate(selected, 1):
            p = int(r['count'])/denominator
            assert math.isclose(p, float(r['frequency_fraction']), rel_tol=1e-12, abs_tol=1e-20)
            q = p*float(r['mean_paired_product']) if int(r['count']) else 0.
            assert math.isclose(q, float(r['fraction_times_mean_paired_product']), rel_tol=1e-12, abs_tol=1e-60)
            interval = f"[{float(r['left']):g}, {float(r['right']):g})"
            cells = [str(rank), interval, f"{int(r['count']):,}", f"{float(r['frequency_pct']):.8f}",
                     *[f'{float(r[k]):+.8e}' if r[k] else '-' for k in
                       ['mean_signed_correction', 'mean_signed_gradient', 'mean_paired_product']],
                     f'{float(r["fraction_times_mean_paired_product"]):+.8e}']
            expected[version].append(cells)
            order[version].append(interval)
            lines.append('| ' + ' | '.join(cells) + ' |')
        lines.append('')
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        backup = target.with_name('before_range_sort_report.md')
        if not backup.exists():
            shutil.copy2(target, backup)
    validation = target.with_name('validation.json')
    if validation.exists():
        backup = validation.with_name('before_range_sort_validation.json')
        if not backup.exists():
            shutil.copy2(validation, backup)
    target.write_text('\n'.join(lines)+'\n')
    parsed, version = {}, None
    for line in target.read_text().splitlines():
        if line in ['## B0', '## B1', '## I2']:
            version = line[3:]
            parsed[version] = []
        elif line.startswith('| ') and line.split('|')[1].strip().isdigit():
            parsed[version].append([x.strip() for x in line.strip('|').split('|')])
    assert parsed == expected and sum(map(len, parsed.values())) == 36
    assert '### 第' not in target.read_text() and '層排序' not in target.read_text()
    assert sha(path) == digest
    receipt = dict(passed=True, source=str(path), source_sha256=digest,
                   range='[-16,6)', scope='12 layers pooled separately for each version',
                   range_rows=36, version_tables=3, rows_per_version={'B0': 11, 'B1': 13, 'I2': 12},
                   frequency_denominator=denominator, sort='descending absolute p * mean(d*g), then ascending left endpoint',
                   signed_values_preserved=True, all_exported_cells_match_original=True,
                   source_unchanged=True, range_order=order, markdown_sha256=sha(target))
    validation.write_text(json.dumps(receipt, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps(dict(report=str(target), range_rows=36, version_tables=3, range_order=order), ensure_ascii=False))


if __name__ == '__main__':
    main()
