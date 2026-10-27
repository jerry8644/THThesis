"""Summarize the completed, fully evaluated U1 nonuniform search."""
import csv
import json
import sys
from pathlib import Path

out=Path(sys.argv[1]).resolve()
data=json.loads((out/'search_results.json').read_text())
assert json.loads((out/'search_complete.json').read_text())['complete']
rows=data['experiments'];best=min(rows,key=lambda r:abs(r['delta_ppl_pct']))
u1=json.loads((out.parent/'gelu-b0-all-interval1-2026-10-06/results.json').read_text())[-1]
allrows=[dict(id='U1',cells=128,sections=['-64:64:1'],**u1),dict(id='U2',cells=256,sections=['-64:64:0.5'],**data['u2']),*rows]
lines=['# 從 U1 出發的不均勻 interval 實測','',
f'本輪最佳：{best["id"]}，相對 PPL={best["delta_ppl_pct"]:+.9f}%，共 {best["cells"]} 格。',
f'相對 PPL 的絕對值為 U2 的 {1/best["relative_error_reduction_factor"]:.4%}，縮小 {best["relative_error_reduction_factor"]:.3f} 倍；格數比 U2 少 {(1-best["cells"]/256)*100:.2f}%。','',
'## 判定方式','',
'全部指標比較同一份精確 erf GELU，PPL=72.34369316513298。成功條件：相對 PPL 的絕對值小於 U2 的 0.00550878513260189%。',
'各新實驗均從 U1 獨立出發，保留 U1 全部節點；指定區段以外 interval=1。沒有接續上一個候選結果。',
'GPT-2、WikiText-2 共 2,185 段、每段最多 64 tokens、113,711 個計分位置、全部 12 層替換、未量化。沿用已驗證的精確模型參考，各候選均重新完成全量推論。','',
'## 全部結果','',
'| 實驗 | 修改區段（左端:右端:interval） | 總格數 | 相對 PPL | PPL | top-1 match（最後位置首選詞一致數） | 勝過 U2 |',
'|---|---|---:|---:|---:|---:|---|']
for r in allrows:
    win='是' if r.get('beats_u2') else ('否' if r['id'] not in ['U1','U2'] else '參考')
    lines.append(f'| {r["id"]} | {"；".join(r["sections"])} | {r["cells"]} | {r["delta_ppl_pct"]:+.9f}% | {r["ppl"]:.11f} | {r["matching_paragraphs"]}/2185 | {win} |')
lines += ['', '## 搜尋邏輯與限制','',
'1. N01、N02：固定 interval=0.5，比較中央加細範圍 [-3,3] 與 [-4,4]。',
'2. N03、N04：改用 interval=0.25，比較 [-2,2] 與 [-3,3]。',
'3. N05：負側 [-3,0] 用 0.25，正側 [0,3] 用 0.5，測試不對稱配置。','',
'這是使用同一份評分資料搜尋後的結果，未在獨立保留資料上驗證，不能保證換資料後仍勝過 U2，也不能稱為所有不均勻組合中的最佳解。',
'相對 PPL 接近零只代表這個整體指標接近原模型，不代表每個輸入的近似誤差都比較小；不同區間的影響可能互相抵銷，本輪沒有判定其原因。',
'格數減少代表近似表較小；本輪未測量實際部署速度，不宣稱加速。','',
'## 驗證與重現','',
'各組 audit_validation.json 保存獨立端點公式積分、模型抽查、節點及評分重算檢查。search_plan.json 保存組合，search_results.json 保存完整數值。',
'模型使用專案內 YCThesisRepo-macos/src/models/gpt2；全部模型檔案指紋與原實驗相同。',
'兩份固定總覽加入 I 組 N01–N05，起點均為 U1，保留原有實驗與分組。','']
report='\n'.join(lines).replace('## 全部結果','若限定只能使用 interval=1 與 0.5，N01 也已達標：134 格，相對 PPL=-0.004845983%，絕對偏差比 U2 小約 12.03%。\n\n## 全部結果')
(out/'RESULTS.md').write_text(report)
fields=['id','cells','ppl','delta_ppl_pct','matching_paragraphs','beats_u2']
with (out/'comparison.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows({k:r.get(k,'') for k in fields} for r in allrows)
print(lines[2]);print(lines[3])
