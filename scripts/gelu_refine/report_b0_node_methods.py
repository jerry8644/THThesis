"""Verify B0 explicit-node searches and rank their PPL distance from erf."""
import csv,json,sys
from pathlib import Path
import numpy as np
import run as runner
out=Path(sys.argv[1]).resolve();plan=json.loads((out/'search_plan.json').read_text())
assert runner.sha(out/'search_plan.json')==(out/'search_plan.sha256').read_text().split()[0]
if 'extension_provenance' in plan:
    provenance=plan['extension_provenance']
    assert runner.sha(out/'initial_search_plan.json')==provenance['initial_plan_sha256']
    assert runner.sha(out/'initial_search_results.json')==provenance['initial_results_sha256']
assert plan['parent'] is None and plan['parent_id']=='B0'
assert json.loads((out/'search_complete.json').read_text())['all_audits_passed']
data=json.loads((out/'search_results.json').read_text());rows=data['experiments'];assert len(rows)==len(plan['experiments'])
b0=runner.grid(2,[]);u1=data['comparison'];details={};seen=set()
for item,row in zip(plan['experiments'],rows):
    ident=item['id'];assert ident==row['id'];assert runner.sha(out/item['nodes_file'])==item['nodes_sha256']
    nodes=np.load(out/ident/'coefficients.npz')['nodes'];manifest=json.loads((out/ident/'manifest.json').read_text())
    assert manifest['status']=='complete' and manifest['parent_directory'] is None and manifest['base_width']==2
    assert json.loads((out/ident/'audit_validation.json').read_text())['passed']
    assert nodes.tolist()==json.loads((out/item['nodes_file']).read_text())==json.loads((out/ident/'requested_nodes.json').read_text())==manifest['table_nodes']
    assert set(b0)<set(nodes) and len(nodes)-1==item['cells']==row['cells']<128
    assert np.array_equal(nodes[(nodes<=-4)|(nodes>=4)],b0[(b0<=-4)|(b0>=4)])
    assert tuple(nodes) not in seen;seen.add(tuple(nodes))
    spans=[dict(left=a,right=a+2,widths=np.diff(nodes[(nodes>=a)&(nodes<=a+2)]).tolist()) for a in range(-4,4,2)]
    assert all(np.ptp(s['widths'])>1e-10 for s in spans)
    row['meets_goal']=row['cells']<128 and abs(row['delta_ppl_pct'])<abs(u1['delta_ppl_pct'])
    row['method']=item['title'];details[ident]=spans
ranked=sorted(rows,key=lambda r:abs(r['delta_ppl_pct']));winners=[r for r in ranked if r['meets_goal']]
summary=dict(all_requested_nodes_and_hashes_verified=True,all_from_b0=True,all_length2_blocks_unequal=True,goal_winners_ranked=[r['id'] for r in winners],best_ppl_winner=winners[0] if winners else None,comparison=u1,block_widths=details)
runner.save(out/'comparison_summary.json',summary)
lines=['# B0 長度2區段內不等距：十種方法','',f'完整實測 {len(rows)} 組，其中 {len(winners)} 組達成少於 U1 的128格，而且相對 PPL 比 U1 更接近零。','',
'每組從 B0 獨立建立，保留 [-64,64] 每隔2的原始邊界；[-4,4] 的四個長度2區段內均不等距，外側維持 interval=2。各組互不接續，也不需要保留 U1 的奇數節點。',
'各組設定均於該組推論前保存完整節點與 SHA256 指紋。先測 V01–V10，V10 未達標後再新增 V11；初始計畫與結果保留為 initial_*，追加計畫保存初始檔案指紋。V11 是看到結果後的補測，不視為原先十組的跑前計畫。主要排序依據是 abs(相對PPL)，不是格數。',
f'成功條件：格數 <128，abs(相對PPL)<{abs(u1["delta_ppl_pct"])}%。相對 PPL 全部比較同一精確 erf GELU，PPL=72.34369316513298。','',
'## 全部結果（按接近零排序）','','| 實驗 | 方法 | 格數 | 相對PPL | PPL | top-1 match | 達標 |','|---|---|---:|---:|---:|---:|---|',
f'| U1 | 完整範圍 interval=1 | 128 | {u1["delta_ppl_pct"]:+.12f}% | {u1["ppl"]:.12f} | {u1["matching_paragraphs"]}/2185 | 比較基準 |']
for r in ranked:lines.append(f'| {r["id"]} | {r["method"]} | {r["cells"]} | {r["delta_ppl_pct"]:+.12f}% | {r["ppl"]:.12f} | {r["matching_paragraphs"]}/2185 | {"是" if r["meets_goal"] else "否"} |')
if winners:
    best=winners[0];lines+=['',f'本輪最佳：{best["id"]}，{best["cells"]}格，比U1少{(128-best["cells"])/128*100:.5f}%；相對PPL絕對偏差約為U1的1/{abs(u1["delta_ppl_pct"])/abs(best["delta_ppl_pct"]):.4f}。']
lines+=['','## 完整方法與實際格寬','','以下每列由左到右的格寬相加為2。小數顯示有截位，精確節點以 JSON 為準。']
for item in plan['experiments']:
    ident=item['id'];lines+=['',f'### {ident}：{item["title"]}','',item['method']+'。',f'完整節點：[{ident}.json](nodes/{ident}.json)','','| 長度2區段 | 由左到右格寬 |','|---|---|']
    for s in details[ident]:lines.append(f'| [{s["left"]},{s["right"]}] | '+', '.join(f'{w:.12g}' for w in s['widths'])+' |')
lines+=['','## 驗證與限制','',
'每組均重新完成2,185段全量推論；同一GPT-2、WikiText-2、最多64 tokens、113,711個計分位置、全部12層替換、未量化。模型float32，近似運算float64。',
'逐組audit.py核對實際不等距節點的高精度公式、積分、模型抽查與分數重算；額外核對原始節點與檔案指紋、B0邊界保留、外側interval=2和格數。',
'這是同一份評分資料上的搜尋結果，尚未獨立資料驗證；不宣稱全域最佳、最少格數或實際加速。相對PPL接近零可能包含誤差抵消，不表示所有模型輸出都更接近。','']
(out/'RESULTS.md').write_text('\n'.join(lines))
with (out/'comparison.csv').open('w') as f:
    fields=['id','method','cells','ppl','delta_ppl_pct','matching_paragraphs','meets_goal'];w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows({k:r[k] for k in fields} for r in ranked)
print(json.dumps(dict(tested=len(rows),winners=len(winners),ranked=summary['goal_winners_ranked'])))
assert len(winners)>=plan['criterion']['target_successes'],'Need more successful configurations'
