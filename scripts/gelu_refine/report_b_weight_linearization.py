"""Report all frozen B-only experiments, including unsuccessful approximations."""
import argparse
import csv
import json
from pathlib import Path
import statistics

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

p=argparse.ArgumentParser();p.add_argument('output',type=Path);a=p.parse_args();out=a.output.resolve()
read=lambda p:json.loads(p.read_text())
plan=read(out/'plan.json');rows=[]
for split in ['test','validation']:
    herm=read(out/split/'all_hermite/result.json')
    for case in plan['cases']:
        r=read(out/split/case['id']/'result.json')
        assert read(out/split/case['id']/'validation.json')['passed']
        rows.append(dict(split=split,id=case['id'],strategy=case['mode'],affine_channels_per_layer=case['count'],
            affine_pct=100*r['affine_fraction'],ppl=r['ppl'],relative_ppl_pct=r['relative_ppl_pct'],
            abs_relative_ppl_pct=abs(r['relative_ppl_pct']),relative_to_full_hermite_pct=100*(r['ppl']/herm['ppl']-1),
            top1_matches=r['matching_paragraphs'],paragraphs=r['paragraphs'],scored_tokens=r['scored_tokens'],
            actual_hermite_evaluations=sum(x['hermite_elements'] for x in r['layer_audit']),
            actual_affine_evaluations=sum(x['affine_elements'] for x in r['layer_audit'])))
with (out/'comparison.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
comparisons={}
for split in ['test','validation']:
    rs=[r for r in rows if r['split']==split]
    low=next(r for r in rs if r['id']=='lowB_768')
    random=[r for r in rs if r['strategy']=='random']
    high=next(r for r in rs if r['strategy']=='highB')
    comparisons[split]=dict(lowB_25_relative_ppl_pct=low['relative_ppl_pct'],
        random_25_relative_ppl_pct=[r['relative_ppl_pct'] for r in random],
        highB_25_relative_ppl_pct=high['relative_ppl_pct'],
        lowB_abs_ppl_deviation_better_than_each_random=all(low['abs_relative_ppl_pct']<r['abs_relative_ppl_pct'] for r in random),
        lowB_abs_ppl_deviation_better_than_highB=low['abs_relative_ppl_pct']<high['abs_relative_ppl_pct'],
        lowB_top1_at_least_each_random=all(low['top1_matches']>=r['top1_matches'] for r in random))
summary=dict(cases=rows,comparison_at_25_percent=comparisons,
    acceptance_threshold_not_predefined=True,only_B_used_to_select_channels=True,
    all_candidates_shared_affine_fit=True,no_test_or_validation_fit=True,
    validation_previously_used_in_other_studies=True,full_model_proof_measured=False,
    rounding_and_fixed_point_not_part_of_model_quality_test=True)
(out/'comparison_summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False)+'\n')
lines=['# 依下一個 B 的權重選擇通道，省略部分 GELU 非線性修正','',
    '完整範圍 [-64,64]，全部12層。每層按緊接 GELU 後 c_proj 的整串輸出權重 L2 排序；小權重通道改用直線，其餘保留 interval=0.5 Hermite。範圍外遇到輸入會報錯，不默默截斷。',
    '','每通道的直線以 WikiText-2 train 固定256段、精確 erf 模型輸入擬合；全部候選共用同一份係數，選通道只看 B。所有比例、隨機種子、係數及 masks 在查看評分前固定。',
    '','主評分為原 test 全2185段/113711位置；另用 validation 全1841段/100447位置。兩份分別比較自己的精確 erf baseline。validation 沒參與本輪擬合，但過去研究已用過，不能稱全研究首次接觸。','']
for split,label in [('test','原 test'),('validation','本輪未參與擬合的 validation')]:
    lines += [f'## {label}','','| 方法 | 改成直線 | PPL | 相對精確 erf PPL | 相對全 Hermite PPL | 最後位置 top-1 一致 |','|---|---:|---:|---:|---:|---:|']
    for r in rows:
        if r['split']!=split:continue
        lines.append(f"| {r['id']} | {r['affine_pct']:.4g}% | {r['ppl']:.10f} | {r['relative_ppl_pct']:+.8f}% | {r['relative_to_full_hermite_pct']:+.8f}% | {r['top1_matches']}/{r['paragraphs']} |")
    lines.append('')
lines += ['## 判讀限制','',
    '- 這次沒有事先指定可接受的 PPL 或 top-1 門檻，因此不把任一比例事後標成「合格」。相對 PPL 越近零表示越接近精確模型，不等於模型品質所有面向都較好。',
    '- 25% 的三個隨機配置和反向大 B 配置，檢查 B 排序是否優於相同替代數量的對照；其他比例沒有隨機對照，不外推所有比例的排序優勢。',
    '- 全量模型以未合併、未量化計算測品質；native 程式在直線分支確實不執行 Hermite。少掉的插值次數不是 proof 加速百分比。',
    '- 代數合併檢查與局部固定點 proof 如有完成，另放 diagnostics/ 與 proof/；不冒稱完整 GPT-2 proof 成本。',
    '- 每層/通道具有不同函數，沒有唯一共用 GELU 曲線。此報告保留獨立的模型比較；未將異質通道配置冒充原總覽的單一 interval 配置。',
    '- 先固定全部配置後跑兩份資料，沒有因 validation 結果回頭修改係數或通道。','']
if (out/'folded/comparison.json').exists():
    folded=read(out/'folded/comparison.json');assert folded['passed']
    summary['folded']=folded
    lines += ['## 實際合併矩陣後的完整模型','','| 比例 | 資料 | 合併後相對 erf PPL | 合併相對未合併 PPL 差 | 最後位置預測不同段數 |','|---|---|---:|---:|---:|']
    for r in folded['rows']:
        lines.append(f"| {100*r['affine_fraction']:.0f}% | {r['split']} | {r['folded_relative_ppl_pct']:+.8f}% | {r['folded_vs_unfused_relative_ppl_pct']:+.10f}% | {r['folded_unfused_different_last_top1']}/{r['paragraphs']} |")
    lines += ['','矩陣合併沒有補回省略非線性修正造成的品質損失。合併仍是新的近似模型；只核對公式重組與浮點運算差異，沒有宣稱原模型逐值等價。詳細資料見 [folded/RESULTS.md](folded/RESULTS.md)。','']
if (out/'proof/comparison_summary.json').exists():
    proof=read(out/'proof/comparison_summary.json');summary['local_fixed_point_proof']=proof['cases']
    lines += ['## 獨立局部 proof 成本','','同一精確模型段落最後位置的12層、共36,864個輸入。混合配置使用兩份專用proof，兩份成本都計入；不包含矩陣乘法與完整 GPT-2。','','| 配置 | 時間中位秒 | 最高抽樣記憶體 MiB | 相對全 Hermite 時間 |','|---|---:|---:|---:|']
    for name,r in proof['cases'].items():
        lines.append(f"| {name} | {r['median_proving_seconds']:.6f} | {r['max_sampled_rss_mib']:.3f} | {r.get('time_change_pct',0):+.2f}% |")
    lines += ['','這是不同品質的成本比較，不是等精度加速。模型分數使用未量化運算，proof另用已核對的固定點公式；未重跑完整固定點模型 PPL。詳細限制、每輪原始量測與公開分組綁定見 [proof/RESULTS.md](proof/RESULTS.md)。','']
lines += ['## 本輪結論','','按小 B 排序在25%替代量時，兩份資料都優於三個隨機對照及反向大 B 對照；但最小1.5625%替代量已使PPL上升約1.9%–2.0%，較大比例損失更明顯。B大小有排序價值，但單靠B省略整個非線性修正，不能視為低誤差方案。這只限本輪每層L2排序、共用train擬合直線與已測比例，不否定其他近似形式或更小替代量。','']
(out/'comparison_summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False)+'\n')
(out/'RESULTS.md').write_text('\n'.join(lines))
fig,axs=plt.subplots(1,2,figsize=(12,4.5),constrained_layout=True)
for split,label,color in [('test','Test','#2563eb'),('validation','Validation','#ea580c')]:
    rs=[r for r in rows if r['split']==split and r['strategy'] in ['lowB','hermite']]
    axs[0].plot([r['affine_pct'] for r in rs],[r['abs_relative_ppl_pct'] for r in rs],marker='o',label=label,color=color)
    axs[1].plot([r['affine_pct'] for r in rs],[100*r['top1_matches']/r['paragraphs'] for r in rs],marker='o',label=label,color=color)
axs[0].set(xlabel='Channels replaced with affine (%)',ylabel='Absolute relative PPL deviation (%)',yscale='log',title='Select smallest B norms in every layer')
axs[1].set(xlabel='Channels replaced with affine (%)',ylabel='Final-position top-1 agreement (%)',title='Agreement with exact erf GELU',ylim=(0,101))
for ax in axs:ax.grid(alpha=.2);ax.legend()
fig.savefig(out/'comparison.png',dpi=180);plt.close(fig)
print(json.dumps(comparisons,ensure_ascii=False,indent=2))
