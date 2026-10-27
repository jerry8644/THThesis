"""Report mixed-width U1 experiments, including unsuccessful candidates."""
import csv
import json
import sys
from pathlib import Path

out=Path(sys.argv[1]).resolve()
plan=json.loads((out/'search_plan.json').read_text())
data=json.loads((out/'search_results.json').read_text())
assert json.loads((out/'search_complete.json').read_text())['all_audits_passed']
old=json.loads((out.parent/'gelu-u1-nonuniform-2026-10-21/search_results.json').read_text())
n04=next(r for r in old['experiments'] if r['id']=='N04')
rows=data['experiments'];best=min(rows,key=lambda r:abs(r['delta_ppl_pct']))
spec={r['id']:r for r in plan['experiments']}
winners=[r['id'] for r in rows if r['beats_u2']]
better=[r['id'] for r in rows if abs(r['delta_ppl_pct'])<abs(n04['delta_ppl_pct'])]
lines=['# U1 中央內部不均勻 interval 搜尋','',
f'本輪測試 {len(rows)} 組：{len(winners)} 組勝過 U2；{len(better)} 組勝過先前 N04。',
f'本輪最佳 {best["id"]}：相對 PPL={best["delta_ppl_pct"]:+.9f}%，{best["cells"]} 格，最後位置首選詞一致 {best["matching_paragraphs"]}/2185。','',
'## 怎麼讀設定','',
'將 [-3,3] 分成六個長度為 1 的區段，依序是 [-3,-2]、[-2,-1]、[-1,0]、[0,1]、[1,2]、[2,3]。表中六個數字就是這六段的 interval；其餘 [-64,-3]、[3,64] 維持 1。',
'中央內部有多種寬度，每個單位區段內仍等距；這不是每一格寬度都互不相同的任意節點搜尋。',
'每組均直接從 U1 獨立出發，保留 U1 全部整數節點；不接續前一組。','',
'## 全部實測','',
'| 實驗 | 六段 interval（由左到右） | 總格數 | 相對 PPL | 首選詞一致數 | 勝 U2 | 勝 N04 |',
'|---|---|---:|---:|---:|---|---|',
f'| U2 | 全部 0.5 | 256 | {data["u2"]["delta_ppl_pct"]:+.9f}% | {data["u2"]["matching_paragraphs"]}/2185 | 參考 | — |',
f'| N04 | 0.25 / 0.25 / 0.25 / 0.25 / 0.25 / 0.25 | 146 | {n04["delta_ppl_pct"]:+.9f}% | 2185/2185 | 是 | 參考 |']
for r in rows:
    widths=' / '.join(f'{x:g}' for x in spec[r['id']]['widths'])
    lines.append(f'| {r["id"]} | {widths} | {r["cells"]} | {r["delta_ppl_pct"]:+.9f}% | {r["matching_paragraphs"]}/2185 | {"是" if r["beats_u2"] else "否"} | {"是" if r["id"] in better else "否"} |')
lines += ['', '## 搜尋方法','',
'Q01、Q02 都是 150 格，對照中央較細與兩端較細。Q03–Q10 都是 143 格，使用相同的六段寬度組合，只改變位置；Q03/Q04、Q05/Q06、Q07/Q08、Q09/Q10 各自左右對調，檢查方向的影響。','']
for r in rows:lines.append(f'- {r["id"]}：{spec[r["id"]]["method"]}。')
lines += ['', '## 驗證與限制','',
'所有指標仍比較精確 erf GELU，PPL=72.34369316513298。以相對 PPL 的絕對值判定，越接近零越好；沒有把更低的原始 PPL 當成更好的近似。',
'使用同一 GPT-2、WikiText-2 的 2,185 段、最多 64 tokens、113,711 個計分位置、全部 12 層替換、未量化；模型 float32、近似運算 float64。每組完整重新推論，再用 audit.py 獨立核對節點、積分、模型抽查及指標重算。',
'這是使用同一份評分資料選出的結果，尚未使用獨立保留資料驗證，不能宣稱跨資料有效或所有組合中的最佳解。相對 PPL 接近零可能包含區間影響抵銷，本輪沒有診斷原因；也沒有測量實際加速。',
'原始計畫與指紋在 search_plan.json、search_plan.sha256；每組的全部推論與核對檔均保留，失敗候選也完整列出。','']
(out/'RESULTS.md').write_text('\n'.join(lines))
fields=['id','method','widths','cells','ppl','delta_ppl_pct','matching_paragraphs','beats_u2','beats_n04']
with (out/'comparison.csv').open('w') as stream:
    writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader()
    for r in rows:writer.writerow({k:({**r,'method':spec[r['id']]['method'],'widths':spec[r['id']]['widths'],'beats_n04':r['id'] in better}).get(k,'') for k in fields})
summary=dict(best=best,winners_vs_u2=winners,winners_vs_n04=better,n04=n04)
(out/'comparison_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
print('\n'.join(lines[2:4]))
