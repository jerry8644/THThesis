"""Report audited frozen candidates; no search, proof or model inference."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def main(out):
    audit = json.loads((out / 'audit_results.json').read_text())
    assert audit['passed'] and audit['selected_meets_target']
    uniform_path = ROOT / 'output/gelu-phi-hermite-uniform-count-check-2026-11-03/results.json'
    uniform = json.loads(uniform_path.read_text())
    baseline = float(audit['reference_H05']['ideal']['mean_abs'])
    selected = audit['cases'][audit['selected_id']]
    nodes = np.array([float(x) for x in selected['nodes']])
    rows = []
    for key, c in audit['cases'].items():
        rows.append(dict(id=key, cells=c['cells'], mean_abs=c['ideal']['mean_abs'],
                         max_abs=c['ideal']['max_abs'], fixed_mean_abs=c['fixed_coefficients']['mean_abs'],
                         relative_to_H12_percent=c['ideal_vs_H05_percent'],
                         meets_target=c['meets_ideal_mean_target'],
                         meets_fixed_target_with_floor_bound=c['meets_fixed_mean_target_with_floor_bound']))
    with (out / 'comparison.csv').open('w') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    summary = dict(passed=True, criterion='integral[-4,2] abs(approximation(x)-x*Phi(x)) dx / 6',
                   baseline=audit['reference_H05'], candidates=rows, selected_id=audit['selected_id'],
                   selected_nodes=selected['nodes'], selected_sample_error=audit['selected_input_error'],
                   globally_minimum_proven=False, proving_time_measured=False, memory_measured=False,
                   uniform_reference_sha256=hashlib.sha256(uniform_path.read_bytes()).hexdigest(),
                   limitations=audit['limitations'])
    (out / 'comparison_summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2)+'\n')
    uniform9 = next(r for r in uniform['rows'] if r['cells'] == 9)
    mean9 = float(selected['ideal']['mean_abs'])
    lines = [
        '# 非均勻 Φ-Hermite：9 格達到直接 Hermite 12 格的平均誤差', '',
        f'已找到並驗證一組 9 格配置。平均絕對誤差 {mean9:.12g}，比直接 Hermite 12 格低 {(1-mean9/baseline)*100:.6f}%；格數少 25%。', '',
        '範圍固定 [-4,2]。平均誤差定義為整段 GELU 絕對誤差積分除以 6，並非 Φ 本身的誤差，也不是正負誤差相加。',
        '每格用真實 Φ 端點值與解析導數建立三次 Hermite，最後乘 x；只調整分割點，不調端點值、導數或公式。不強制內部整數／零點分割。', '',
        '| 方法 | 格數 | GELU 平均絕對誤差 | 是否達標 |', '|---|---:|---:|---|',
        f'| 直接 Hermite，均勻 | 12 | {baseline:.12g} | 比較門檻 |',
        f'| Φ-Hermite，均勻（既有對照） | 9 | {float(uniform9["ideal"]["mean_abs"]):.12g} | 否 |',
        f'| Φ-Hermite，非均勻 N08 | 8 | {float(audit["cases"]["N08"]["ideal"]["mean_abs"]):.12g} | 否 |',
        f'| Φ-Hermite，非均勻 N09 | 9 | {mean9:.12g} | 是 |', '',
        '## 9 格配置', '', '下列數字顯示至小數後 9 位；實作請直接讀取 nodes/N09.json 的完整節點。節點全部在 2^-24 刻度上。', '',
        '| 格 | 左端 | 右端 | 格寬 |', '|---:|---:|---:|---:|']
    for i, (a,b) in enumerate(zip(nodes[:-1], nodes[1:]), 1):
        lines.append(f'| {i} | {a:.9f} | {b:.9f} | {b-a:.9f} |')
    lines += ['', '## 驗證', '',
        f'- 80 位精度的誤差零點隔離與解析積分，另以獨立端點公式及分段積分核對。N09 最大絕對誤差為 {float(selected["ideal"]["max_abs"]):.12g}。',
        f'- 係數以 2^40 取整後，平均絕對誤差為 {float(selected["fixed_coefficients"]["mean_abs"]):.12g}；加上最終向下取整的誤差界 2^-40，仍低於直接 Hermite 的對應保守門檻。',
        '- 運算採每格局部座標 u=x-left，先算 Φ 的三次式，再乘 x，最後只取整一次；沒有中途先取整 Φ。',
        f'- 同一批 16,384 筆既有定點輸入，整數與精確分數運算全部相同；樣本平均絕對誤差 {float(audit["selected_input_error"]["mean_abs"]):.12g}。此數字受輸入分布影響，與整段均勻積分平均分開呈現。',
        '- 先固定搜尋預算與種子，再固定所有候選節點，最後執行高精度驗證；未用驗證結果重新調節點。',
        '- N04 初次獨立積分漏掉狹小變號區段；失敗資料保留於 rejected_unsplit_quadrature。增加積分切點後，九組全部核對通過，節點沒有改動。', '',
        '## 搜尋範圍與限制', '',
        '逐一搜尋 1–9 格。每個 2–9 格候選使用 24 個起點，保留全部搜尋結果，再細化排名前四個候選。1 格沒有可調內點。1–8 格本輪最佳候選未達標，但這不是所有非均勻配置都不可能達標的證明。',
        '獨立審查的額外 9 格探索結果保存在 independent_exploratory_review.json，未被採用為主候選。',
        '本次只測精度與定點數值運算，尚未建立這組非均勻電路；沒有新 proving time、memory size 或模型 PPL。省格數不等於已證明加速。正式模型雙總覽不變。', '',
        '## 全部候選', '', '| 候選 | 格數 | 平均絕對誤差 | 達標 |', '|---|---:|---:|---|']
    for row in rows:
        lines.append(f'| {row["id"]} | {row["cells"]} | {float(row["mean_abs"]):.12g} | {"是" if row["meets_target"] else "否"} |')
    lines += ['', '## 重現', '', '使用尚不存在的新輸出目錄：', '', '```sh',
        '.venv/bin/python scripts/gelu_refine/search_phi_hermite_nonuniform.py output/NEW_PHI_NONUNIFORM',
        '.venv/bin/python scripts/gelu_refine/audit_phi_hermite_nonuniform.py output/NEW_PHI_NONUNIFORM',
        '.venv/bin/python scripts/gelu_refine/report_phi_hermite_nonuniform.py output/NEW_PHI_NONUNIFORM', '```', '',
        'search_plan.json、candidate_freeze.json 及其 SHA256、search_raw/、audit/、audit_results.json 保存完整來源與驗證證據。', '']
    (out / 'RESULTS.md').write_text('\n'.join(lines))
    fig, axes = plt.subplots(2, 1, figsize=(10, 6.3), gridspec_kw={'height_ratios':[2,1.1]})
    labels = ['Direct H12\nuniform', 'Phi-H9\nuniform', 'Phi-H8\nnonuniform', 'Phi-H9\nnonuniform']
    values = [baseline, float(uniform9['ideal']['mean_abs']), float(audit['cases']['N08']['ideal']['mean_abs']), mean9]
    bars = axes[0].bar(labels, values, color=['#666666','#d99446','#d99446','#277da8'])
    axes[0].axhline(baseline, color='#333333', ls='--', lw=1, label='Direct H12 threshold')
    axes[0].bar_label(bars, labels=[f'{v:.5g}' for v in values], padding=4)
    axes[0].set_ylim(0,max(values)*1.22); axes[0].set_ylabel('Mean absolute GELU error')
    axes[0].legend(loc='upper right'); axes[0].set_title('Same domain [-4, 2]; uniform curve integral / 6')
    for i,(a,b) in enumerate(zip(nodes[:-1],nodes[1:])):
        axes[1].barh(0,b-a,left=a,height=.45,color='#277da8' if i%2==0 else '#8cc5df',edgecolor='white')
        axes[1].text((a+b)/2,0,str(i+1),ha='center',va='center',fontsize=10)
    axes[1].set_xticks(nodes, [f'{x:.3f}' for x in nodes],rotation=35,ha='right')
    axes[1].set_xlim(-4,2); axes[1].set_ylim(-.4,.4); axes[1].set_yticks([])
    axes[1].set_title('Selected 9 cells: frozen nonuniform boundaries')
    for ax in axes:
        ax.spines[['top','right']].set_visible(False)
    fig.tight_layout(); fig.savefig(out/'comparison.png',dpi=180); plt.close(fig)
    print(json.dumps({'report':str(out/'RESULTS.md'),'selected_mean_abs':mean9,'passed':True}))


if __name__ == '__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('output',type=Path)
    main(parser.parse_args().output.resolve())
