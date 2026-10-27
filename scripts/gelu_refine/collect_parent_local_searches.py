"""Verify two independent parent searches and stage one shared overview input."""
import csv,json,shutil,subprocess,sys
from pathlib import Path
import run as runner
out=Path(sys.argv[1]).resolve();assert out.is_dir();assert not (out/'search_plan.json').exists()
roots=[runner.ROOT/'output/gelu-u2-local-minus4-plus2-2026-10-23',runner.ROOT/'output/gelu-u3-local-minus4-plus2-2026-10-23']
plan=dict(parent_id='multiple',minimum_ymax=0,count_domain=[-4,2],group_definitions=[],experiments=[],source_searches=[])
rows=[];routes=[];reports=[]
(out/'nodes').mkdir();(out/'source_searches').mkdir()
for root in roots:
    subprocess.run([sys.executable,str(runner.HERE/'report_parent_local_search.py'),str(root)],check=True)
    p=json.loads((root/'search_plan.json').read_text());s=json.loads((root/'comparison_summary.json').read_text());c=json.loads((root/'search_complete.json').read_text());assert c['all_targets_met']
    parent=p['parent_id'];plan['group_definitions'].append(dict(key=parent,title=p['group_title']))
    plan['source_searches'].append(dict(directory=str(root),parent_id=parent,plan_sha256=runner.sha(root/'search_plan.json'),summary_sha256=runner.sha(root/'comparison_summary.json')))
    archive=out/'source_searches'/parent;archive.mkdir()
    for file in ['search_plan.json','search_plan.sha256','search_results.json','search_complete.json','comparison_summary.json','RESULTS.md','family.json','family.sha256','root_search_history.json','resumed.json','selection_evidence.json']:
        if (root/file).exists():shutil.copy2(root/file,archive/file)
    if (root/'plan_history').exists():shutil.copytree(root/'plan_history',archive/'plan_history')
    if (root/'family_history').exists():shutil.copytree(root/'family_history',archive/'family_history')
    reports.append((parent,root))
    by_id={r['id']:r for r in s['ranked']}
    for item in p['experiments']:
        ident=item['id'];assert not (out/ident).exists()
        shutil.copytree(root/ident,out/ident);shutil.copy2(root/item['nodes_file'],out/item['nodes_file'])
        plan['experiments'].append(dict(item,parent_id=parent,outside_width=p['outside_width'],group_key=parent,source_directory=str(root/ident)))
        r=dict(by_id[ident],parent_id=parent);rows.append(r)
    for target in p['targets']:
        ident=target['id'];w=s['winners'][ident];assert w
        routes.append(dict(parent_id=parent,target=ident,winners=w,threshold=s['references'][ident]))
assert {(r['parent_id'],r['target']) for r in routes}=={('U2','U3'),('U2','U4'),('U3','U4')}
runner.save(out/'search_plan.json',plan);(out/'search_plan.sha256').write_text(runner.sha(out/'search_plan.json')+'  search_plan.json\n')
runner.save(out/'search_results.json',dict(experiments=rows,routes=routes))
runner.save(out/'comparison_summary.json',dict(count_domain=[-4,2],all_three_routes_met=True,routes=routes,experiments=rows))
runner.save(out/'search_complete.json',dict(complete=True,all_audits_passed=True,all_three_routes_met=True,experiments=len(rows),winners=[r['id'] for r in rows if r['wins']]))
lines=['# U2、U3 僅調整 [-4,2]：三條比較路線','', '全部格數僅計 [-4,2]，範圍外保持各自起點；每組獨立推論相同 2,185 段並比較 erf GELU baseline。','', '| 起點 → 目標 | 目標區域格數 | 目標 abs相對PPL | 達標候選 |','|---|---:|---:|---|']
for route in routes:
    t=route['threshold'];lines.append(f'| {route["parent_id"]} → {route["target"]} | {t["local_cells"]} | {abs(t["delta_ppl_pct"]):.12f}% | '+', '.join(route['winners'])+' |')
lines+=['','| 實驗 | 起點 | 區域格數 | 相對PPL | PPL | top-1 match | 達標目標 |','|---|---|---:|---:|---:|---:|---|']
for r in rows:lines.append(f'| {r["id"]} | {r["parent_id"]} | {r["local_cells"]} | {r["delta_ppl_pct"]:+.12f}% | {r["ppl"]:.12f} | {r["matching_paragraphs"]}/2185 | '+(', '.join(r['wins']) or '無')+' |')
lines+=['','U3 的 W01–W03 是先前已有資料，本輪重新核對後沿用，不宣稱未知設定盲測。U2先比較不同正側位置，方向不足後參考既有逐段分析改測負側內段；證據與各版family保留。後續依全量 PPL 選位置，每組節點在自身推論前保存，追加前計畫與已知結果保存在各自 plan_history。','', '這是相同評分資料上的搜尋；PPL 接近零可能涉及誤差抵消，尚未作獨立資料驗證，不宣稱全域最優或實際加速。','']
for parent,root in reports:lines += [f'## {parent} 的完整配置與格寬','',(root/'RESULTS.md').read_text()]
(out/'RESULTS.md').write_text('\n'.join(lines))
with (out/'comparison.csv').open('w') as f:
    fields=['id','parent_id','local_cells','ppl','delta_ppl_pct','matching_paragraphs','wins'];w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows({k:(','.join(r[k]) if k=='wins' else r[k]) for k in fields} for r in rows)
print(json.dumps(routes),flush=True)
