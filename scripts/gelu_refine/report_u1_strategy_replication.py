"""Report fixed-grid strategy search and untouched-data evaluation separately."""
import json,math,subprocess,sys
from pathlib import Path
import numpy as np
import run as runner
out=Path(sys.argv[1]).resolve();subprocess.run([sys.executable,str(runner.HERE/'report_parent_local_search.py'),str(out)],check=True)
search_report=(out/'RESULTS.md').read_text().replace('相對PPL接近零可能來自誤差抵消；這些結果是同一份資料上的搜尋，尚未獨立資料驗證，不宣稱全域最優或實際加速。','相對PPL接近零可能來自誤差抵消。此節表格只列搜尋資料；固定候選另作本報告前段的獨立驗證，其餘候選未逐一獨立驗證。不宣稱全域最優或實際加速。')
freeze=json.loads((out/'candidate_freeze.json').read_text());assert runner.sha(out/'candidate_freeze.json')==(out/'candidate_freeze.sha256').read_text().split()[0]
assert runner.sha(out/'protocol.json')==freeze['protocol_sha256'];candidate=Path(freeze['directory']);assert runner.sha(candidate/'coefficients.npz')==freeze['coefficients_sha256']
for name,key in [('search_plan.json','search_plan_sha256'),('search_results.json','search_results_sha256')]:assert runner.sha(out/'frozen_search'/name)==freeze[key]
plan=json.loads((out/'search_plan.json').read_text());summary=json.loads((out/'comparison_summary.json').read_text());held=json.loads((out/'heldout/comparison.json').read_text());data=json.loads((out/'heldout/data_manifest.json').read_text());assert data['no_overlap_with_search_tokens'] and held['candidate_frozen_before_heldout'] and held['no_retuning_after_heldout']
assert runner.sha(out/'heldout/token_ids.json')==data['token_ids_sha256'];assert runner.sha(out/'heldout/texts.json')==data['texts_sha256'];assert runner.sha(out/'data/wiki.validation.parquet')==data['raw_sha256'];assert runner.sha(out/'search_plan.json')==freeze['search_plan_sha256'];base=np.load(runner.ROOT/plan['parent']/'coefficients.npz');checks=[]
for item in plan['experiments']:
 folder=out/item['id'];a=np.load(folder/'coefficients.npz');n=a['nodes'];pn=base['nodes'];assert np.all(n*65536==np.rint(n*65536));assert np.array_equal(n[(n<=-4)|(n>=2)],pn[(pn<=-4)|(pn>=2)])
 mapping={(x,y):j for j,(x,y) in enumerate(zip(pn,pn[1:]))}
 for i,(x,y) in enumerate(zip(n,n[1:])):
  if y<=-4 or x>=2:
   j=mapping[(x,y)];assert np.array_equal(a['values'][i:i+2],base['values'][j:j+2]);assert np.array_equal(a['cell_slopes'][2*i:2*i+2],base['cell_slopes'][2*j:2*j+2])
 r=json.loads((folder/'refined.json').read_text());ppl=math.exp(math.fsum(x['nll']*x['scored_tokens'] for x in r['samples'] if x['scored_tokens'])/113711);assert ppl==r['ppl']
 checks.append(dict(id=item['id'],outside_nodes_and_coefficients_identical_to_u1=True,all_nodes_on_lattice=True,all_saved_losses_reproduce_ppl=True))
for name in ['baseline_erf','candidate','U2','U3','U4']:
 folder=out/'heldout'/name;validation=json.loads((folder/'validation.json').read_text());assert validation['passed'] and runner.sha(folder/'result.json')==validation['result_sha256']
 r=json.loads((folder/'result.json').read_text());assert r['paragraphs']==data['paragraphs'] and r['scored_tokens']==data['scored_tokens'];assert math.exp(math.fsum(x['nll']*x['scored_tokens'] for x in r['samples'] if x['scored_tokens'])/data['scored_tokens'])==r['ppl']
 assert validation['token_ids_sha256']==data['token_ids_sha256']
complete=json.loads((out/'search_complete.json').read_text());complete.update(all_targets_met_on_search_data=complete['all_targets_met'],heldout_evaluation_complete=True,heldout_all_targets_met=held['all_three_targets_met'],heldout_winners=held['winners'],overall_strategy_success_on_all_three_targets=held['all_three_targets_met'],no_retuning_after_heldout=True);runner.save(out/'search_complete.json',complete)
cal=next(r for r in summary['ranked'] if r['id']==freeze['id']);assert cal['local_cells']==11 and set(cal['wins'])=={'U2','U3','U4'}
runner.save(out/'completion_evidence.json',dict(passed=True,selected_id=freeze['id'],calibration_all_targets_met=True,heldout_all_targets_met=held['all_three_targets_met'],heldout_winners=held['winners'],frozen_before_validation=True,no_retuning_after_validation=True,checks=checks,heldout_full_saved_losses_and_independent_probes_passed=True))
lines=['# U1 固定11格、單點搜尋策略重現','', '只修改與計算 [-4,2]，全部保留 U1 節點，範圍外節點與計算係數完全相同。節點刻度事先固定為1/65536；每格寬度可為其整數倍，未限制為2的單一次方。','', '## 搜尋與驗證的界線','', '搜尋使用既有 WikiText-2 raw test：2,185 段、113,711 個計分位置。既有 U1 分析與先前 Z/X 結果用來提出假設，不宣稱未知模型盲測。',f'獨立驗證使用未參與節點搜尋的 WikiText-2 raw validation：{data["paragraphs"]} 段、{data["scored_tokens"]} 個計分位置；輸入段落與搜尋資料無完全相同token序列。', '兩份資料各自比較自己的精確 erf GELU baseline；不能把搜尋資料的U2/U3/U4分數直接當作驗證門檻。',f'最終候選 {freeze["id"]} 在查看獨立驗證分數前固定，freeze指紋及原始搜尋結果保留於candidate_freeze與frozen_search；驗證後不回頭調節點。','', '## 固定候選的兩份資料比較','','| 資料 | 版本 | PPL | 相對PPL | top-1 match |','|---|---|---:|---:|---:|']
for ident in ['U2','U3','U4']:
 r=summary['references'][ident];lines.append(f'| 搜尋 | {ident} | {r["ppl"]:.12f} | {r["delta_ppl_pct"]:+.12f}% | {r["matching_paragraphs"]}/2185 |')
lines.append(f'| 搜尋 | {freeze["id"]}（11格） | {cal["ppl"]:.12f} | {cal["delta_ppl_pct"]:+.12f}% | {cal["matching_paragraphs"]}/2185 |')
for ident in ['U2','U3','U4','candidate']:
 r=held['metrics'][ident];label=freeze['id']+'（11格）' if ident=='candidate' else ident;lines.append(f'| 獨立驗證 | {label} | {r["ppl"]:.12f} | {r["delta_ppl_pct"]:+.12f}% | {r["matching_paragraphs"]}/{r["paragraphs"]} |')
lines+=['','## 三條路線的判定','','| 路線 | 區域格數 | 搜尋資料 | 獨立驗證 |','|---|---|---|---|']
for ident,count in [('U2',12),('U3',24),('U4',48)]:lines.append(f'| U1 → {ident} | 11 < {count} | 達標 | '+('達標' if ident in held['winners'] else '未達標')+' |')
nodes=np.load(candidate/'coefficients.npz')['nodes'];local=[float(x) for x in nodes if -4<=x<=2]
lines += ['', '## 最終配置','',f'最終選擇 {freeze["id"]}，k={freeze["parameter_k"]}，[-1,0]內點=-1+k/65536。','', '[-4,2] 節點：'+', '.join(f'{x:.15g}' for x in local),'','格寬：'+', '.join(f'{b-a:.15g}' for a,b in zip(local,local[1:])),'', '同樣11格，只調[-1,0]的一個內點，其餘四個新增點固定為-2.5、-1.5、0.5、1.5。正負交界及鄰近一刻度檢查都只使用搜尋資料。','', '## 全部搜尋結果','',search_report,'', '## 驗證來源','', f'Hugging Face Salesforce/wikitext，revision={data["revision"]}。資料來源：https://huggingface.co/datasets/Salesforce/wikitext','', '資料SHA256、token指紋、模型檔案指紋、完整保存分數、獨立直接公式模型抽查均保留於data/、heldout/及completion_evidence.json。搜尋成功與驗證成功分開判定；驗證失敗時不宣稱泛化成功。不宣稱全域最佳或實際加速。','']
(out/'RESULTS.md').write_text('\n'.join(lines))
runner.save(out/'strategy_summary.json',dict(selected_id=freeze['id'],calibration=cal,heldout=held,heldout_data=data,calibration_all_targets_met=True,heldout_all_targets_met=held['all_three_targets_met']))
print('REPLICATION_SUMMARY',json.dumps(dict(selected=freeze['id'],search_delta_ppl_pct=cal['delta_ppl_pct'],heldout_delta_ppl_pct=held['metrics']['candidate']['delta_ppl_pct'],heldout_winners=held['winners'])),flush=True)
