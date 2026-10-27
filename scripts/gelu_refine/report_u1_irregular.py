"""Verify and report fewer-cell U1 experiments with unequal within-unit widths."""
import csv
import json
import sys
from pathlib import Path
import numpy as np
import run as runner

out=Path(sys.argv[1]).resolve()
plan=json.loads((out/'search_plan.json').read_text())
assert runner.sha(out/'search_plan.json')==(out/'search_plan.sha256').read_text().split()[0]
assert json.loads((out/'search_complete.json').read_text())['all_audits_passed']
data=json.loads((out/'search_results.json').read_text());rows=data['experiments']
u1=np.load(runner.ROOT/plan['parent']/'coefficients.npz')['nodes']
q04=json.loads((out.parent/'gelu-u1-mixed-2026-10-21/Q04/results.json').read_text())[-1]
details={}
for item,row in zip(plan['experiments'],rows):
    assert item['id']==row['id']
    assert runner.sha(out/item['nodes_file'])==item['nodes_sha256']
    nodes=np.load(out/item['id']/'coefficients.npz')['nodes']
    assert nodes.tolist()==json.loads((out/item['nodes_file']).read_text())
    assert nodes.tolist()==json.loads((out/item['id']/'requested_nodes.json').read_text())
    assert set(u1)<set(nodes) and len(nodes)-1==item['cells']==row['cells']<143
    assert np.array_equal(nodes[(nodes<=-3)|(nodes>=3)],u1[(u1<=-3)|(u1>=3)])
    spans=[dict(left=a,right=a+1,widths=np.diff(nodes[(nodes>=a)&(nodes<=a+1)]).tolist()) for a in range(-3,3)]
    assert any(len(set(s['widths']))>1 for s in spans)
    row['meets_goal']=row['cells']<143 and row['beats_u2']
    details[row['id']]=spans
winners=[r for r in rows if r['meets_goal']]
fewest=min(winners,key=lambda r:(r['cells'],abs(r['delta_ppl_pct']))) if winners else None
best=min(winners,key=lambda r:abs(r['delta_ppl_pct'])) if winners else None
summary=dict(all_requested_nodes_and_hashes_verified=True,all_from_u1=True,all_have_unequal_cells_within_unit=True,goal_winners=[r['id'] for r in winners],fewest_cell_winner=fewest,best_ppl_winner=best,q04=q04,unit_widths=details)
runner.save(out/'comparison_summary.json',summary)
lines=['# U1 單位區段內不等距、少於 Q04 格數的搜尋','',f'完成 {len(rows)} 組完整實測；{len(winners)} 組達成「少於143格，而且相對PPL比U2更接近零」。','']
if fewest:
    lines += [f'本輪格數最少的達標者（同格數選相對PPL更接近零者）：{fewest["id"]}，{fewest["cells"]} 格，相對PPL={fewest["delta_ppl_pct"]:+.9f}%。',f'本輪達標者中相對PPL最接近零：{best["id"]}，{best["cells"]} 格，相對PPL={best["delta_ppl_pct"]:+.9f}%。','']
lines += ['## 固定條件','',
'每組都從 U1 獨立建立，保留全部整數分割點，[-64,-3] 與 [3,64] 維持 interval=1。允許每個單位區段內寬度不同，不再要求等距。',
'R01–R03 參考已知 Q04 的配置來減少分割點，但執行起點仍是 U1，不是接續 Q04。這是利用既有結果設計的新設定測試，不宣稱完全未參考既有結果的盲測。',
'成功條件：完整 [-64,64] 的格數 <143，且 abs(相對PPL)<0.00550878513260189%。所有相對PPL固定比較同一精確 erf GELU，PPL=72.34369316513298。','',
'## 全部結果','',
'| 實驗 | 總格數 | 相對PPL | PPL | 最後位置首選詞一致 | 達標 |',
'|---|---:|---:|---:|---:|---|',
f'| U2 | 256 | {data["u2"]["delta_ppl_pct"]:+.9f}% | {data["u2"]["ppl"]:.11f} | {data["u2"]["matching_paragraphs"]}/2185 | 比較基準 |',
f'| Q04 | 143 | {q04["delta_ppl_pct"]:+.9f}% | {q04["ppl"]:.11f} | {q04["matching_paragraphs"]}/2185 | 格數基準 |']
for row in rows:
    lines.append(f'| {row["id"]} | {row["cells"]} | {row["delta_ppl_pct"]:+.9f}% | {row["ppl"]:.11f} | {row["matching_paragraphs"]}/2185 | {"是" if row["meets_goal"] else "否"} |')
lines += ['', '## 每個單位內的實際寬度','', '每列寬度由左到右相加為1；單一數字1表示該單位沒有再分割。','',
'| 實驗 | [-3,-2] | [-2,-1] | [-1,0] | [0,1] | [1,2] | [2,3] |',
'|---|---|---|---|---|---|---|']
for row in rows:lines.append('| '+row['id']+' | '+' | '.join(' + '.join(f'{w:g}' for w in s['widths']) for s in details[row['id']])+' |')
lines += ['', '## 設計與原始資料','']
for item in plan['experiments']:lines.append(f'- {item["id"]}：{item["method"]}。完整分割點：`{item["nodes_file"]}`。')
lines += ['', '## 驗證與限制','',
'所有候選均使用本機同一 GPT-2，2,185 段 WikiText-2、每段最多64 tokens、113,711個計分位置、全部12層替換、未量化。沿用已驗證的精確參考模型結果，各候選均重新全量推論。',
'audit.py 對每組實際不等距分割做獨立高精度端點公式檢查、積分核對、模型抽查與分數重算；原始分割點及其檔案指紋、U1節點保留、實際格數也均已核對。',
'這是同一份評分資料上的搜尋結果，尚未使用獨立資料驗證。不宣稱所有任意分割中的最少格數或全域最佳；沒有測量實際加速。相對PPL接近零不等於逐點誤差皆更小。','']
(out/'RESULTS.md').write_text('\n'.join(lines))
with (out/'comparison.csv').open('w') as stream:
    fields=['id','cells','ppl','delta_ppl_pct','matching_paragraphs','meets_goal'];writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader();writer.writerows({k:r[k] for k in fields} for r in rows)
print('\n'.join(lines[2:7]))
