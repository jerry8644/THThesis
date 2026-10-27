"""Verify and rank arbitrary-node U1 searches against the U2 cell/PPL limits."""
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
data=json.loads((out/'search_results.json').read_text()); rows=data['experiments']
assert len(rows)==len(plan['experiments'])
u1=np.load(runner.ROOT/plan['parent']/'coefficients.npz')['nodes']
u2cells=len(np.load(runner.ROOT/'output/gelu-b0-uniform-fine-2026-10-06/U2/coefficients.npz')['nodes'])-1
references={}
for ident,path in [('Q01','gelu-u1-mixed-2026-10-21'),('Q04','gelu-u1-mixed-2026-10-21'),('R03','gelu-u1-irregular-2026-10-22'),('R05','gelu-u1-irregular-2026-10-22')]:
    folder=out.parent/path/ident
    references[ident]=dict(cells=len(np.load(folder/'coefficients.npz')['nodes'])-1,**json.loads((folder/'results.json').read_text())[-1])
details={};seen=set()
for item,row in zip(plan['experiments'],rows):
    assert item['id']==row['id']
    assert runner.sha(out/item['nodes_file'])==item['nodes_sha256']
    nodes=np.load(out/item['id']/'coefficients.npz')['nodes']
    assert nodes.tolist()==json.loads((out/item['nodes_file']).read_text())
    assert nodes.tolist()==json.loads((out/item['id']/'requested_nodes.json').read_text())
    assert set(u1)<set(nodes) and len(nodes)-1==item['cells']==row['cells']
    assert tuple(nodes) not in seen;seen.add(tuple(nodes))
    manifest=json.loads((out/item['id']/'manifest.json').read_text())
    assert manifest['status']=='complete'
    assert Path(manifest['parent_directory']).resolve()==(runner.ROOT/plan['parent']).resolve()
    assert json.loads((out/item['id']/'audit_validation.json').read_text())['passed']
    spans=[dict(left=a,right=a+1,widths=np.diff(nodes[(nodes>=a)&(nodes<=a+1)]).tolist()) for a in range(-64,64) if np.count_nonzero((nodes>=a)&(nodes<=a+1))>2]
    assert any(np.ptp(s['widths'])>1e-10 for s in spans)
    row['meets_goal']=row['cells']<u2cells and abs(row['delta_ppl_pct'])<abs(data['u2']['delta_ppl_pct'])
    row['method']=item['title'];details[row['id']]=spans
winners=sorted((r for r in rows if r['meets_goal']),key=lambda r:abs(r['delta_ppl_pct']))
summary=dict(all_requested_nodes_and_hashes_verified=True,all_from_u1=True,all_have_unequal_cells_within_unit=True,goal_winners_ranked=[r['id'] for r in winners],best_ppl_winner=winners[0] if winners else None,references=references,unit_widths=details)
runner.save(out/'comparison_summary.json',summary)
lines=['# U1 單位內不等距：以相對 PPL 接近零排序','',f'完整實測 {len(rows)} 組，其中 {len(winners)} 組達成「少於 U2 的 {u2cells} 格，而且相對 PPL 比 U2 更接近零」。','',
'主要排序依據為相對 PPL 的絕對值；格數只作為限制與附帶比較。R05 是格數較少，並非相對 PPL 最接近零；Q04、R03 都明顯更接近零，既有 Q01 也列入比較。','',
'## 固定條件與搜尋方式','',
'每組均從 U1 獨立建立，保留 U1 全部整數邊界；每個單位內允許任意不等距節點。參考 Q01 的格數分配不代表接續 Q01 執行。',
'十組初始設定在執行前保存完整節點與檔案指紋，按設計順序測試，結果表另外按接近零排序。所有成功與失敗均保留。',
f'成功條件：完整 [-64,64] 格數 <{u2cells}，且 abs(相對PPL)<{abs(data["u2"]["delta_ppl_pct"])}%。相對 PPL 固定比較精確 erf GELU：PPL=72.34369316513298。','',
'## 已知對照','', '| 實驗 | 格數 | 相對PPL | 最後位置 top-1 match |','|---|---:|---:|---:|',
f'| U2 | {u2cells} | {data["u2"]["delta_ppl_pct"]:+.12f}% | {data["u2"]["matching_paragraphs"]}/2185 |']
for ident,r in references.items():lines.append(f'| {ident} | {r["cells"]} | {r["delta_ppl_pct"]:+.12f}% | {r["matching_paragraphs"]}/2185 |')
lines+=['','## 本輪全部結果（按接近零排序）','','| 實驗 | 方法 | 格數 | 相對PPL | PPL | top-1 match | 達標 |','|---|---|---:|---:|---:|---:|---|']
for r in sorted(rows,key=lambda r:abs(r['delta_ppl_pct'])):
    lines.append(f'| {r["id"]} | {r["method"]} | {r["cells"]} | {r["delta_ppl_pct"]:+.12f}% | {r["ppl"]:.12f} | {r["matching_paragraphs"]}/2185 | {"是" if r["meets_goal"] else "否"} |')
lines+=['','## 完整方法與實際寬度','','以下由左到右列出每一單位內的格寬。未列區間維持 interval=1；完整精確節點以 JSON 為準。']
for item in plan['experiments']:
    ident=item['id'];lines+=['',f'### {ident}：{item["title"]}','',item['method']+'。',f'完整節點：[{ident}.json](nodes/{ident}.json)','', '| 單位區段 | 由左到右的格寬 |','|---|---|']
    for s in details[ident]:lines.append(f'| [{s["left"]},{s["right"]}] | '+', '.join(f'{w:.12g}' for w in s['widths'])+' |')
lines+=['','## 驗證與限制','',
'每組均重新完成 2,185 段全量推論；同一 GPT-2、WikiText-2、每段最多64 tokens、113,711個計分位置、全部12層替換、未量化。模型 float32，近似運算 float64。',
'每組 audit.py 完成獨立高精度公式、積分、模型抽查與分數重算；並核對輸入節點指紋、實際節點、U1 節點保留與格數。',
'這些是同一份評分資料上的搜尋結果，尚未用獨立資料驗證。不宣稱全域最佳、最少格數或實際加速。相對 PPL 接近零可能包含不同位置的誤差抵消，不表示所有模型輸出都更接近。','']
(out/'RESULTS.md').write_text('\n'.join(lines))
with (out/'comparison.csv').open('w') as stream:
    fields=['id','method','cells','ppl','delta_ppl_pct','matching_paragraphs','meets_goal'];w=csv.DictWriter(stream,fieldnames=fields);w.writeheader();w.writerows({k:r[k] for k in fields} for r in sorted(rows,key=lambda r:abs(r['delta_ppl_pct'])))
print(json.dumps(dict(tested=len(rows),winners=len(winners),ranked=summary['goal_winners_ranked']),ensure_ascii=False))
assert len(winners)>=plan['criterion']['target_successes'],'Need more successful configurations'
