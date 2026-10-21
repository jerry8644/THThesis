"""Create a readable full-section PDF and text report from paired sums."""
import argparse
import csv
import json
import math
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4, landscape
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
from reportlab.platypus import Table, TableStyle


def sci(value):
    return '-' if value in [None, ''] else f'{float(value):+.6e}'


def section(row):
    return f"[{float(row['left']):g}, {float(row['right']):g}{']' if row['right_inclusive']=='True' else ')'}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--pdf', type=Path, required=True)
    parser.add_argument('--replace', action='store_true', help='Replace an existing report when requested')
    args = parser.parse_args()
    source, target = args.source.resolve(), args.pdf.resolve()
    assert args.replace or not target.exists(), 'Use a new PDF filename or --replace'
    manifest = json.loads((source/'manifest.json').read_text())
    summary = json.loads((source/'summary.json').read_text())
    assert manifest['status'] == 'complete' and manifest['limit'] is None
    rows = list(csv.DictReader((source/'all_versions_all_layers.csv').open(encoding='utf-8-sig')))
    assert len(rows) == 195
    font = '/System/Library/Fonts/Supplemental/Arial Unicode.ttf'
    pdfmetrics.registerFont(TTFont('ReportCJK', font))
    page_w, page_h = landscape(A4)
    target.parent.mkdir(parents=True, exist_ok=True)
    c = canvas.Canvas(str(target), pagesize=(page_w, page_h))
    c.setTitle('B0 B1 I2：每個 section 的修正量與梯度逐項乘積')
    c.setAuthor('THThesis')
    expected_cells = []
    texts = ['B0 / B1 / I2：每個 section 的 GELU 修正量與梯度', '',
             '修正量 d = 精確 erf GELU(x) - 該版本近似 GELU(x)。保留正負號。',
             '梯度 g = 該版本總扣分對 GELU 輸出的梯度。',
             '配對：同一段文字、同一層、同一位置、同一通道的 d 和 g 相乘。',
             '每個 section 的結果 Q = 頻率比例 p × 平均(d × g)。',
             '頻率比例 p = 該 section 次數 / 該版本全部 GELU 次數。',
             '表內頻率以 % 顯示；計算先除以 100，例如 12.858124% 使用 0.12858124。',
             '範圍：全部 2,185 段，115,896 個位置，每版本 4,272,390,144 個 GELU。',
             '每段最後位置仍計入次數；其梯度與乘積為 0。',
             '每個 section 包含左端、不含右端；最後一格包含 64。',
             '零次數 section 的平均沒有定義，顯示 -；頻率加權結果為 0。',
             '梯度使用各版本連續近似函數的導數；GELU 輸出值保留原計算精度。',
             '前次梯度報告使用精確 GELU；這次依使用者選擇重算各版本自己的梯度。',
             'Q < 0 表示小幅修正傾向讓 PPL 下降；Q > 0 表示上升。Q 不是實際 PPL 變化。',
             '大幅更換函數可能產生額外影響，因此此表保留一階影響的解讀範圍。', '']

    def label(text, x, y, size=11, color='#243348'):
        c.setFillColor(colors.HexColor(color))
        c.setFont('ReportCJK', size)
        c.drawString(x, y, text)

    def footer(page):
        label('2026-10-12 | 全量資料；逐個配對後再分組平均', 28, 22, 9, '#5b6677')
        c.setFont('ReportCJK', 9)
        c.drawRightString(page_w-28, 22, f'{page} / 7')

    def table(data, widths, x, top, height=15, size=9):
        t = Table(data, colWidths=widths, rowHeights=[height]*len(data))
        t.setStyle(TableStyle([
            ('FONTNAME', (0, 0), (-1, -1), 'ReportCJK'),
            ('FONTSIZE', (0, 0), (-1, -1), size),
            ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
            ('ALIGN', (1, 1), (-1, -1), 'RIGHT'),
            ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#e8edf5')),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.HexColor('#243348')),
            ('LINEBELOW', (0, 0), (-1, 0), .6, colors.HexColor('#94a2b8')),
            ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor('#f7f9fc')]),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 2),
            ('TOPPADDING', (0, 0), (-1, -1), 2),
        ]))
        w, h = t.wrap(page_w, page_h)
        assert top-h >= 49, (top, h)
        t.drawOn(c, x, top-h)
        expected_cells.extend(str(cell) for row in data[1:] for cell in row)

    label('每個 GELU 先相乘，再按 section 整理', 28, page_h-43, 22)
    label('B0 / B1 / I2 | 12 層合計 | 完整 section 表＋逐層資料', 28, page_h-67, 12)
    y = page_h-104
    for line in texts[2:16]:
        label(line, 28, y, 10.5)
        y -= 21
    totals = [['版本', 'GELU 次數 N', '頻率加權結果合計 Σ[p × 平均(d × g)]']]
    for name, s in summary.items():
        weighted_total = math.fsum(float(r['fraction_times_mean_paired_product']) for r in rows if r['version'] == name)
        assert math.isclose(weighted_total, s['total_mean_paired_product'], rel_tol=1e-12, abs_tol=1e-20)
        totals.append([name, f"{s['count']:,}", sci(weighted_total)])
        texts.append(f"{name} 合計：N={s['count']:,}，Σ[p×平均(d×g)]={sci(weighted_total)}")
    table(totals, [80, 210, 440], 28, y-6, height=22, size=11)
    footer(1)
    c.showPage()
    page = 2
    headers = ['section', '次數 N', '頻率 (%)', '平均修正量 d', '平均梯度 g', '平均(d × g)', '結果 p × 平均(d × g)']
    for name in ['B0', 'B1', 'I2']:
        selected = [r for r in rows if r['version'] == name]
        mid = math.ceil(len(selected)/2)
        setting = {'B0': '全部格寬 2', 'B1': '[-2,2] 格寬 1；其餘格寬 2',
                   'I2': '[-4,-2] 格寬 1；其餘格寬 2'}[name]
        texts += ['', f'{name}：{setting}', ' | '.join(headers), '---']
        for part, chunk in enumerate([selected[:mid], selected[mid:]], 1):
            label(f'{name}：每個 section 的數據（{part}/2）', 28, page_h-42, 20)
            label(f'{setting} | 12 層合計 | 原 PPL = {summary[name]["ppl"]:.8f}', 28, page_h-67, 11)
            label('修正量與梯度保留正負號；乘積平均來自每個 GELU 一一配對。', 28, page_h-90, 10.5)
            data = [headers]
            for row in chunk:
                weighted = float(row['fraction_times_mean_paired_product'])
                if int(row['count']):
                    assert math.isclose(weighted, float(row['frequency_fraction'])*float(row['mean_paired_product']), rel_tol=1e-12, abs_tol=1e-60)
                else:
                    assert weighted == 0
                pct = float(row['frequency_pct'])
                pct_text = f'{pct:.6f}' if pct == 0 or pct >= 1e-6 else f'{pct:.3e}'
                cells = [section(row), f"{int(row['count']):,}", pct_text,
                         sci(row['mean_signed_correction']), sci(row['mean_signed_gradient']),
                         sci(row['mean_paired_product']), sci(weighted)]
                data.append(cells)
                texts.append(' | '.join(cells))
            table(data, [82, 104, 70, 119, 112, 112, 185], 28, page_h-107, height=12.4, size=8.7)
            label('p = 頻率 (%) / 100；例如 +1.000000e-03 = +0.001；- 表示無資料。', 28, 45, 9)
            footer(page)
            c.showPage()
            page += 1
    assert page == 8
    c.save()
    texts += ['', '完整逐層與比例乘積：all_versions_per_layer.csv / all_versions_all_layers.csv',
              '已做：完成 B0、B1、I2 各 section 的逐項修正量 × 梯度。',
              '是否成功：原始頻率與修正量核對一致，梯度檢查通過。',
              '你的下一步：先看 [-4,2) 內各 section 的最後一欄結果。']
    (source/'report.txt').write_text('\n'.join(texts)+'\n')
    (source/'report_expected_cells.json').write_text(json.dumps(expected_cells, ensure_ascii=False)+'\n')
    print(target)


if __name__ == '__main__':
    main()
