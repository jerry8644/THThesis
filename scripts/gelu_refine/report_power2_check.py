"""Compare existing rounded controls and new all-power-of-two interval grids."""
import json,subprocess,sys
from pathlib import Path
import numpy as np
import run as runner
out=Path(sys.argv[1]).resolve()
subprocess.run([sys.executable,str(runner.HERE/'report_parent_local_search.py'),str(out)],check=True)
refs=json.loads((out/'rounding_references.json').read_text())
for r in refs.values():
 for file,digest in r['files'].items():assert runner.sha(Path(r['directory'])/file)==digest
checked=[]
for item in json.loads((out/'search_plan.json').read_text())['experiments']:
 folder=out/item['id'];a=np.load(folder/'coefficients.npz');parent=np.load(runner.ROOT/'output/gelu-b0-uniform-fine-2026-10-06/U2/coefficients.npz');n=a['nodes'];p=parent['nodes'];width=np.diff(n);assert np.all(np.exp2(np.rint(np.log2(width)))==width)
 assert np.array_equal(n[(n<=-4)|(n>=2)],p[(p<=-4)|(p>=2)])
 checked.append(dict(id=item['id'],all_full_domain_widths_are_integer_powers_of_two=True,local_cells=int(sum(-4<=x<y<=2 for x,y in zip(n,n[1:]))),audit_passed=json.loads((folder/'audit_validation.json').read_text())['passed']))
# Explicitly reconstruct the legal two-cell rounded controls, using original parents.
x=np.load(Path(refs['X06']['directory'])/'coefficients.npz')['nodes'];rounded_x=np.array(sorted(set([v for v in x if v<=-2 or v>=2]+[-1.,0.,1.])));assert np.array_equal(rounded_x,np.load(Path(refs['X01']['directory'])/'coefficients.npz')['nodes'])
y=np.load(Path(refs['Y08']['directory'])/'coefficients.npz')['nodes'];rounded_y=np.array(sorted(set([v for v in y if v<=-.5 or v>=0]+[-.25])));assert np.array_equal(rounded_y,np.load(Path(refs['Y01']['directory'])/'coefficients.npz')['nodes'])
validation=dict(passed=True,interpretation='Each interval width itself equals 2**k for integer k.',modified_domain=[-4,2],count_domain=[-4,2],x06_nearest_legal_same_count='X01',y08_independent_nearest_widths=[.125,.5],y08_nearest_width_sum=.625,y08_original_special_cell_total=.5,y08_same_two_cell_legal_power2_partition=[.25,.25],y08_same_count_control='Y01',new_grids=checked)
runner.save(out/'power2_validation.json',validation)
summary=json.loads((out/'comparison_summary.json').read_text());lines=['# X06／Y08 改成 2 的整數次方 interval','', '本次限制是每一格的寬度本身為 2^k，不是分割點只要落在 1/64 等最小刻度上。只改、只計 [-4,2]，範圍外保留各自原起點。','', '| 配置 | 起點 | 區域格數 | 相對PPL | 說明 |','|---|---|---:|---:|---|']
for key,parent,cells,note in [('X06','B0',5,'原設定'),('X01','B0',5,'X06 最近合法的同格數2次方設定；既有B1'),('Y08','U2',20,'原設定'),('Y01','U2',20,'Y08 保持[-0.5,0]總長與兩格的唯一2次方配置')]:
 m=refs[key]['metric'];lines.append(f'| {key} | {parent} | {cells} | {m["delta_ppl_pct"]:+.12f}% | {note} |')
for r in summary['ranked']:lines.append(f'| {r["id"]} | U2 | {r["local_cells"]} | {r["delta_ppl_pct"]:+.12f}% | '+('勝'+','.join(r['wins']) if r['wins'] else '未勝U3／U4')+' |')
lines+=['', 'X06 的格寬 [2,1.014540373279,0.985459626721,1.014540373279,0.985459626721] 各自取最近的2次方後為[2,1,1,1,1]，完全等同X01。','', 'Y08 在[-0.5,0]的0.096094271135+0.403905728865逐格取最近值為0.125+0.5，總長0.625，不等於原本0.5，不能直接放回原範圍。保留總長與兩格時只有0.25+0.25，即Y01。','', '另測D01、D02，在同一段多用一格，分別為0.125+0.125+0.25、0.125+0.25+0.125，區域總格數21，仍少於U3的24格。','', '既有X01、Y01已完整驗證，只沿用對照，不新增重複圖。新D01／D02均重新推論2185段並audit；驗證全部[-64,64]格寬為2次方及區域外等於U2。這些候選不能代表所有2次方配置，也未作獨立資料驗證。','', '## 新候選完整配置與結果','',(out/'RESULTS.md').read_text()]
(out/'RESULTS.md').write_text('\n'.join(lines)+'\n')
print(json.dumps(validation),flush=True)
