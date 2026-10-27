"""Audit a restricted-domain search and compare only local cell counts."""
import json,csv,sys
from pathlib import Path
import numpy as np
import run as runner
out=Path(sys.argv[1]).resolve();plan=json.loads((out/'search_plan.json').read_text());data=json.loads((out/'search_results.json').read_text())
assert runner.sha(out/'search_plan.json')==(out/'search_plan.sha256').read_text().split()[0]
parent_id=plan['parent_id'];targets=[t['id'] for t in plan['targets']];parent=runner.ROOT/plan['parent'] if plan.get('parent') else None;u1=np.load(parent/'coefficients.npz')['nodes'] if parent else runner.grid(plan.get('outside_width',2),[]);left,right=plan['count_domain'];assert [left,right]==[-4,2]
references={}
for ident in ['U1','U2','U3','U4']:
    folder=runner.ROOT/'output/gelu-b0-all-interval1-2026-10-06' if ident=='U1' else runner.ROOT/'output/gelu-b0-uniform-fine-2026-10-06'/ident
    nodes=np.load(folder/'coefficients.npz')['nodes'];references[ident]=dict(local_cells=int(sum(left<=a<b<=right for a,b in zip(nodes,nodes[1:]))),**json.loads((folder/'results.json').read_text())[-1])
rows=data['experiments'];items={i['id']:i for i in plan['experiments']};assert len(rows)==len(items)
for r in rows:
    ident=r['id'];item=items[ident];folder=out/ident
    actual=json.loads((folder/'results.json').read_text())[-1]
    for key in ['ppl','delta_ppl_pct','matching_paragraphs','paragraphs']:assert r[key]==actual[key]
    assert actual['paragraphs']==2185
    if 'previous_plan_sha256' in item:
        history=out/'plan_history'/f'before_{ident}'
        assert runner.sha(history/'search_plan.json')==item['previous_plan_sha256']
        assert runner.sha(history/'search_results.json')==item['known_results_sha256']
    assert runner.sha(out/item['nodes_file'])==item['nodes_sha256']
    nodes=np.load(folder/'coefficients.npz')['nodes'];assert nodes.tolist()==json.loads((out/item['nodes_file']).read_text())
    assert set(u1)<set(nodes)
    assert np.array_equal(nodes[(nodes<=left)|(nodes>=right)],u1[(u1<=left)|(u1>=right)])
    assert json.loads((folder/'audit_validation.json').read_text())['passed']
    manifest=json.loads((folder/'manifest.json').read_text())
    if parent:assert Path(manifest['parent_directory']).resolve()==parent.resolve()
    else:assert manifest['parent_directory'] is None and manifest['base_width']==2
    assert runner.sha(folder/'reference_baseline_erf.json')==runner.sha(runner.DEFAULT_REFERENCE/'baseline_erf.json')
    assert manifest['all_12_layers_replaced'] and manifest['fresh_variant_inference']
    r['local_cells']=int(sum(left<=a<b<=right for a,b in zip(nodes,nodes[1:])));assert r['local_cells']==item['local_cells']
    r['wins']=[k for k in targets if r['local_cells']<references[k]['local_cells'] and abs(r['delta_ppl_pct'])<abs(references[k]['delta_ppl_pct'])]
    r['meets_comparison_goal']=plan['comparison_id'] in r['wins']
    r['meets_goal']=bool(r['wins'])
    r['method']=item['title']
ranked=sorted(rows,key=lambda r:abs(r['delta_ppl_pct']));winners={k:[r['id'] for r in ranked if k in r['wins']] for k in targets}
if (out/'reused_reference.json').exists():
    reused=json.loads((out/'reused_reference.json').read_text())
    for name,digest in reused['files'].items():assert runner.sha(Path(reused['directory'])/name)==digest
runner.save(out/'comparison_summary.json',dict(count_domain=[left,right],parent_id=parent_id,outside_identical_to_parent=True,all_audits_passed=True,references=references,winners=winners,ranked=ranked))
runner.save(out/'search_results.json',data)
runner.save(out/'search_complete.json',dict(complete=True,all_audits_passed=True,experiments=len(rows),winners=[r['id'] for r in ranked if r['wins']],target_winners=winners,all_targets_met=all(winners.values())))
lines=[f'# {parent_id} 僅調整 [-4,2]：區域格數與相對 PPL','',
f'格數只計 [-4,2]。全部候選從 {parent_id} 獨立建立，範圍外完全相同；保留起點全部節點，區段內允許不等距。',
'相對 PPL 使用整個模型在同一份評分資料上的分數，固定比較精確 erf GELU。U1–U4 的參考分數沿用其完整均勻表；格數比較則只計 [-4,2]。','',
'## 比較基準','','| 基準 | [-4,2] 格數 | 相對PPL |','|---|---:|---:|']
for ident,r in references.items():lines.append(f'| {ident} | {r["local_cells"]} | {r["delta_ppl_pct"]:+.12f}% |')
lines+=['','## 本輪目標','','| 比較目標 | 嚴格格數上限 | 達標候選（依接近零排序） |','|---|---:|---|']
for ident in winners:lines.append(f'| {ident} | 少於{references[ident]["local_cells"]}格 | '+(', '.join(winners[ident]) or '尚未找到')+' |')
lines+=['','## 全部實測結果','','| 實驗 | [-4,2] 格數 | 相對PPL | PPL | top-1 match | 達標目標 |','|---|---:|---:|---:|---:|---|']
for r in ranked:lines.append(f'| {r["id"]} | {r["local_cells"]} | {r["delta_ppl_pct"]:+.12f}% | {r["ppl"]:.12f} | {r["matching_paragraphs"]}/2185 | '+(', '.join(r['wins']) or '無')+' |')
lines+=['','；'.join(f'{item["id"]} 完整重新推論重現既有 {item["overview_same_as"]}，總覽沿用既有圖，不新增重複圖。' for item in plan['experiments'] if item.get('overview_same_as')), '', '## 各組實際節點與格寬','']
for r in rows:
    ident=r['id'];nodes=json.loads((out/items[ident]['nodes_file']).read_text());local=[x for x in nodes if left<=x<=right]
    lines += [f'### {ident}：{items[ident]["title"]}','',f'完整節點：[{ident}.json](nodes/{ident}.json)','', '[-4,2] 節點：'+', '.join(f'{x:.12g}' for x in local),'','依序格寬：'+', '.join(f'{b-a:.12g}' for a,b in zip(local,local[1:])),'']
lines+=['## 驗證與搜尋限制','',
'所有候選均重新推論2,185段WikiText-2，並通過audit.py的高精度公式、積分、模型抽查與分數重算。另核對區域格數、指定起點及範圍外節點完全一致。',
'初始計畫先保存節點與指紋；後續若依觀察結果追加候選，各版計畫與已知結果保留在plan_history，追加候選在自身推論前凍結。這是自適應搜尋，不宣稱所有候選一次事先決定。',
'相對PPL接近零可能來自誤差抵消；這些結果是同一份資料上的搜尋，尚未獨立資料驗證，不宣稱全域最優或實際加速。','']
(out/'RESULTS.md').write_text('\n'.join(lines))
with (out/'comparison.csv').open('w') as f:
    fields=['id','local_cells','ppl','delta_ppl_pct','matching_paragraphs','wins'];w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows({k:(','.join(r[k]) if k=='wins' else r[k]) for k in fields} for r in ranked)
print(json.dumps(winners))
