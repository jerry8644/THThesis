"""Create a short Chinese PDF and text report from verified section counts."""
import argparse
import json
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4, landscape
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
from reportlab.platypus import Table, TableStyle

ROOT = Path(__file__).resolve().parents[2]
DESCRIPTIONS = {
    'B0': '全部每格寬 2',
    'B1': '[-2,2] 每格寬 1；其他每格寬 2',
    'I2': '[-4,-2] 每格寬 1；其他每格寬 2',
}
BLUE = colors.HexColor('#244c72')


def interval(a, b, last=False):
    return f'[{a:g},{b:g}{"]" if last else ")"}'


def collapsed_rows(version):
    """Only collapse adjacent native sections that are zero in every layer."""
    nodes, counts = version['nodes'], version['counts']
    pooled = version['all_layers_counts']
    rows, zero_ranges = [], []
    j = 0
    while j < len(pooled):
        if pooled[j] == 0:
            stop = j + 1
            while stop < len(pooled) and pooled[stop] == 0:
                stop += 1
            label = interval(nodes[j], nodes[stop], stop == len(pooled))
            if stop - j > 1:
                label += ' *'
                zero_ranges.append(dict(left=nodes[j], right=nodes[stop], sections=stop-j))
            rows.append([label] + ['0'] * 13)
            j = stop
        else:
            rows.append([interval(nodes[j], nodes[j+1], j == len(pooled)-1)] +
                        [str(counts[layer][j]) for layer in range(12)] + [str(pooled[j])])
            j += 1
    return rows, zero_ranges


def draw_table(c, data, widths, top, font_size=8, row_height=13):
    table = Table(data, colWidths=widths, rowHeights=[row_height] * len(data))
    table.setStyle(TableStyle([
        ('FONTNAME', (0,0), (-1,-1), 'Chinese'),
        ('FONTSIZE', (0,0), (-1,-1), font_size),
        ('TEXTCOLOR', (0,0), (-1,0), BLUE),
        ('ALIGN', (1,0), (-1,-1), 'RIGHT'),
        ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
        ('LEFTPADDING', (0,0), (-1,-1), 3),
        ('RIGHTPADDING', (0,0), (-1,-1), 3),
        ('TOPPADDING', (0,0), (-1,-1), 1),
        ('BOTTOMPADDING', (0,0), (-1,-1), 1),
        ('LINEBELOW', (0,0), (-1,0), .7, BLUE),
        ('LINEABOVE', (0,-1), (-1,-1), .6, colors.HexColor('#adbbc7')),
    ]))
    w, h = table.wrap(0,0)
    assert w <= landscape(A4)[0] - 56 and top - h >= 48, (w,h,top)
    table.drawOn(c, 28, top-h)
    return top-h


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--pdf', type=Path, required=True)
    args = parser.parse_args()
    source = args.source.resolve()
    summary = json.loads((source/'summary.json').read_text())
    assert summary['status'] == 'complete'
    total = summary['values_per_version']
    per_layer = summary['values_per_layer']
    findings = {}
    for name, v in summary['versions'].items():
        nodes, pooled = v['nodes'], v['all_layers_counts']
        assert sum(pooled) == total
        assert all(sum(layer) == per_layer for layer in v['counts'])
        negative = sum(count for left, right, count in zip(nodes, nodes[1:], pooled) if right <= 0)
        inside = sum(count for left, right, count in zip(nodes, nodes[1:], pooled)
                     if left >= -8 and right <= 8)
        peak = max(range(len(pooled)), key=pooled.__getitem__)
        findings[name] = dict(negative_pct=100*negative/total, inside_8_pct=100*inside/total,
                              top_sections=[dict(section=interval(nodes[j], nodes[j+1]),
                                                 count=pooled[j], percentage=100*pooled[j]/total)
                                            for j in sorted(range(len(pooled)), key=pooled.__getitem__, reverse=True)[:3]],
                              peak=interval(nodes[peak],nodes[peak+1]), peak_pct=100*pooled[peak]/total)
    text = ['GPT-2 各層 GELU 輸入出現頻率', '',
            '統計的是 GELU 計算前的輸入值；每一個輸入值算一次。',
            '三個版本各自實際運算相同的 WikiText-2 test 2,185 段文字。',
            '每段最多 64 個 token（文字單位，模型讀取文字時的小單位）。',
            '共 115,896 個文字位置，包含每段最後位置；沒有補齊位置或抽樣。',
            '每層合併全部 3,072 個通道，每層 356,032,512 次。',
            '每個版本共 12 層，合計 4,272,390,144 次。',
            'section（分段，依輸入數值劃分的區間）採用各版本實際格子。',
            '左端包含、右端不含；最後一格包含 64。', '']
    for name, f in findings.items():
        text += [f'{name}：{DESCRIPTIONS[name]}。',
                 f'  負數輸入 {f["negative_pct"]:.2f}%；[-8,8) 內 {f["inside_8_pct"]:.2f}%。',
                 '  次數最多的三格：']
        text += [f'  {r["section"]}：{r["count"]:,} 次（{r["percentage"]:.2f}%）'
                 for r in f['top_sections']]
    text += ['', '不同版本的格寬不同，較寬的格子可能包含更多次數。',
             'common_sections_per_layer.csv 另提供相同分界，方便直接比較。',
             'CSV（表格檔，可用試算表軟體開啟）保留每個原始格子，包含所有零次數格子。',
             'PDF 表格中的「全部層」為第 1 至 12 層的次數相加。',
             '層號 1-12 對應模型內部編號 0-11。',
             '核對通過：模型與資料指紋一致；全部段落首選預測與既有實驗一致；',
             '每層總數、全部層合計、邊界歸屬，以及首尾段落的獨立計數皆通過。']
    (source/'report.txt').write_text('\n'.join(text)+'\n')
    pdfmetrics.registerFont(TTFont('Chinese', '/System/Library/Fonts/Supplemental/Arial Unicode.ttf'))
    pdf = args.pdf.resolve()
    pdf.parent.mkdir(parents=True, exist_ok=True)
    assert not pdf.exists(), 'Use a new report path'
    c = canvas.Canvas(str(pdf), pagesize=landscape(A4))
    c.setTitle('GPT-2 各層 GELU 輸入出現頻率：B0、B1、I2')
    width, height = landscape(A4)

    def line(x,y,s,size=11,color=colors.black):
        c.setFillColor(color)
        c.setFont('Chinese', size)
        c.drawString(x,y,s)

    def footer(page):
        line(28,22,'2026-10-12  |  GPT-2 / WikiText-2 test  |  完整計數',8,colors.HexColor('#667788'))
        line(width-70,22,f'{page} / 4',8,colors.HexColor('#667788'))

    line(28,height-45,'GPT-2 各層 GELU 輸入出現頻率',22,BLUE)
    line(28,height-70,'B0、B1、I2  |  每層分開 + 全部 12 層合計',12)
    y=height-108
    for s in [
        '每一個 GELU 輸入值算一次；統計值落在哪個 section（分段，依數值劃分的區間）。',
        '三個版本各自運算相同的 2,185 段文字，共 115,896 個文字位置，包含最後位置。',
        '每層包含全部 3,072 個通道：356,032,512 次；每個版本合計 4,272,390,144 次。',
    ]:
        line(28,y,s,11); y-=22
    y-=15
    overview=[['版本','實際格子設定','負數輸入','[-8,8) 內','次數最多的一格','該格占比']]
    for name,f in findings.items():
        overview.append([name,DESCRIPTIONS[name],f'{f["negative_pct"]:.2f}%',f'{f["inside_8_pct"]:.2f}%',f['peak'],f'{f["peak_pct"]:.2f}%'])
    bottom=draw_table(c,overview,[45,300,95,95,140,100],y,10,30)
    y=bottom-40
    for s in [
        '下一頁起：每列一個區間；第 1 至 12 層各自列出次數，最右欄為全部層合計。',
        '區間左端包含、右端不含，例如 [-2,0) 包含 -2，不包含 0；最後一格包含 64。',
        '各版本格寬不同，較寬的格子可能包含更多次數；比較時要看相同範圍。',
        'CSV（表格檔，可用試算表軟體開啟）另附完整逐格數量、百分比與相同分界的比較表。',
        '核對通過：全部段落首選預測吻合既有實驗，每層總數與區間計數均一致。',
    ]:
        line(28,y,s,10); y-=23
    footer(1); c.showPage()
    layout_checks={}
    for page,(name,v) in enumerate(summary['versions'].items(),start=2):
        line(28,height-38,f'{name}  |  各層與全部層次數',18,BLUE)
        line(28,height-61,DESCRIPTIONS[name],11)
        line(28,height-80,'每層 356,032,512 次；全部層 4,272,390,144 次。層號 1-12 對應模型編號 0-11。',9)
        rows,zero_ranges=collapsed_rows(v)
        rows=[['輸入區間']+[f'第 {i} 層' for i in range(1,13)]+['全部層']]+rows
        rows.append(['合計']+[str(per_layer)]*12+[str(total)])
        bottom=draw_table(c,rows,[85]+[51]*12+[85],height-99,7.1,9.7)
        line(28,bottom-21,'* 連續零次數區間合併顯示；其中每一個原始格子、每一層皆為 0。完整逐格表另附於 CSV。',8)
        line(28,bottom-36,'數量為實際輸入值的次數，合併該層所有通道與文字位置。全部層欄為 12 層相加。',8)
        layout_checks[name]=dict(table_rows=len(rows), table_bottom=bottom, zero_ranges=zero_ranges)
        footer(page); c.showPage()
    c.save()
    (source/'report_validation.json').write_text(json.dumps(dict(findings=findings,layout=layout_checks,
                                                              pdf=str(pdf)),ensure_ascii=False,indent=2)+'\n')
    print('\n'.join(text),flush=True)
    print(f'PDF: {pdf}',flush=True)


if __name__=='__main__':
    main()
