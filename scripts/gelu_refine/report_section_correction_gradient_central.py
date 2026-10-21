"""Create a separate one-page [-4,4) report from verified paired data."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4, landscape
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
from reportlab.platypus import Table, TableStyle


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_csv(path, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--pdf', type=Path, required=True)
    parser.add_argument('--replace', action='store_true', help='Replace the existing report when requested')
    args = parser.parse_args()
    source, out, pdf = args.source.resolve(), args.output.resolve(), args.pdf.resolve()
    assert args.replace or (not pdf.exists() and not out.exists())
    assert json.loads((source/'audit_validation.json').read_text())['passed']
    hashes = json.loads((source/'artifact_hashes.json').read_text())
    datasets = {}
    for name in ['all_versions_all_layers.csv', 'all_versions_per_layer.csv']:
        assert sha(source/name) == hashes[name]
        original = list(csv.DictReader((source/name).open(encoding='utf-8-sig')))
        datasets[name] = [r for r in original if float(r['left']) >= -4 and float(r['right']) <= 4]
    assert len(datasets['all_versions_all_layers.csv']) == 15
    assert len(datasets['all_versions_per_layer.csv']) == 180
    out.mkdir(parents=True, exist_ok=args.replace)
    for name, rows in datasets.items():
        write_csv(out/name, rows)
    pdfmetrics.registerFont(TTFont('CentralCJK', '/System/Library/Fonts/Supplemental/Arial Unicode.ttf'))
    width, height = landscape(A4)
    c = canvas.Canvas(str(pdf), pagesize=(width, height))
    c.setTitle('B0 B1 I2：-4 到 4 的 GELU 修正量與梯度')
    c.setAuthor('THThesis')

    def label(text, y, size=10):
        c.setFont('CentralCJK', size)
        c.setFillColor(colors.HexColor('#243348'))
        c.drawString(28, y, text)

    label('GELU 修正量 × 梯度：只看 -4 到 4', height-40, 22)
    label('B0 / B1 / I2 | 12 層合計 | 各版本自己的修正量與梯度逐個配對', height-64, 11)
    label('d = 精確 GELU - 該版本近似 GELU；g = 該版本總扣分對 GELU 輸出的梯度。', height-86)
    label('結果 = 頻率比例 p × 平均(d × g)；p = 頻率 (%) / 100。每個 GELU 先相乘，再取平均。', height-103)
    label('範圍 [-4,4)，維持既有 section 左含右不含；p 的分母為該版本全部 GELU 次數。', height-120)
    headers = ['section', '次數 N', '頻率 (%)', '平均修正量 d', '平均梯度 g', '平均(d × g)', '結果 p × 平均(d × g)']
    expected, totals = [], {}
    top = height-145
    for name in ['B0', 'B1', 'I2']:
        rows = [r for r in datasets['all_versions_all_layers.csv'] if r['version'] == name]
        assert len(rows) == {'B0': 4, 'B1': 6, 'I2': 5}[name]
        label(name, top, 12)
        top -= 12
        data = [headers]
        for r in rows:
            data.append([f"[{float(r['left']):g}, {float(r['right']):g})", f"{int(r['count']):,}",
                         f"{float(r['frequency_pct']):.6f}",
                         *[f"{float(r[k]):+.6e}" for k in ['mean_signed_correction', 'mean_signed_gradient',
                              'mean_paired_product', 'fraction_times_mean_paired_product']]])
        n = sum(int(r['count']) for r in rows)
        sums = [math.fsum(float(r[k]) for r in rows) for k in
                ['sum_signed_correction', 'sum_signed_gradient', 'count_times_mean_paired_product']]
        pct = math.fsum(float(r['frequency_pct']) for r in rows)
        weighted = math.fsum(float(r['fraction_times_mean_paired_product']) for r in rows)
        assert math.isclose(weighted, (pct/100)*(sums[2]/n), rel_tol=1e-12, abs_tol=1e-20)
        total = ['範圍合計', f'{n:,}', f'{pct:.6f}',
                 *[f'{v/n:+.6e}' for v in sums], f'{weighted:+.6e}']
        data.append(total)
        totals[name] = dict(count=n, frequency_pct=pct, paired_product_sum=sums[2],
                            mean_signed_correction=sums[0]/n, mean_signed_gradient=sums[1]/n,
                            mean_paired_product=sums[2]/n, frequency_weighted_result=weighted)
        expected.extend(str(v) for row in data[1:] for v in row)
        table = Table(data, colWidths=[82, 104, 70, 119, 112, 112, 185], rowHeights=14.5)
        table.setStyle(TableStyle([
            ('FONTNAME', (0, 0), (-1, -1), 'CentralCJK'),
            ('FONTSIZE', (0, 0), (-1, -1), 9),
            ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
            ('ALIGN', (1, 1), (-1, -1), 'RIGHT'),
            ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#e8edf5')),
            ('ROWBACKGROUNDS', (0, 1), (-1, -2), [colors.white, colors.HexColor('#f7f9fc')]),
            ('BACKGROUND', (0, -1), (-1, -1), colors.HexColor('#e8edf5')),
            ('LINEBELOW', (0, 0), (-1, 0), .4, colors.HexColor('#94a2b8')),
            ('TOPPADDING', (0, 0), (-1, -1), 2),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 2),
        ]))
        _, table_h = table.wrap(width, height)
        assert top-table_h > 56
        table.drawOn(c, 28, top-table_h)
        top -= table_h+23
    label('範圍合計的平均依次數加權；例如 +1.000000e-03 = +0.001。', 44, 9)
    label('2026-10-12 | 全部 2,185 段資料；每段最後位置的梯度與乘積為 0。', 25, 9)
    c.save()
    (out/'summary.json').write_text(json.dumps(totals, ensure_ascii=False, indent=2)+'\n')
    (out/'report_expected_cells.json').write_text(json.dumps(expected, ensure_ascii=False)+'\n')
    receipt = dict(passed=True, source=str(source), selection='left >= -4 and right <= 4; original sections unchanged',
                   pooled_rows=15, per_layer_rows=180, prior_source_hashes_match=True,
                   frequency_denominator=4272390144, result_formula='frequency_fraction * mean_paired_product',
                   source_hashes={name:sha(source/name) for name in datasets},
                   pdf=str(pdf), visual_review='pending')
    (out/'validation.json').write_text(json.dumps(receipt, ensure_ascii=False, indent=2)+'\n')
    print(pdf)


if __name__ == '__main__':
    main()
