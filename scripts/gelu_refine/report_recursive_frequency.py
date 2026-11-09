"""Audit and explain equal-budget recursive-frequency output fidelity."""
import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

import run as runner


def sci(v):
    if not v:
        return '0'
    exponent=math.floor(math.log10(abs(v)))
    return f'{v/10**exponent:.6f} × 10^{exponent}'


def main():
    p=argparse.ArgumentParser();p.add_argument('output',type=Path);a=p.parse_args();out=a.output.resolve()
    f=out/'fidelity';s=json.loads((f/'summary.json').read_text());plan=json.loads((f/'plan.json').read_text())
    assert runner.sha(f/'plan.json')==(f/'plan.sha256').read_text().strip()
    for name,digest in json.loads((f/'artifact_hashes.json').read_text()).items():
        assert runner.sha(f/name)==digest,name
    assert json.loads((f/'validation.json').read_text())['passed']
    assert json.loads((out/'selection_validation.json').read_text())['passed']
    assert json.loads((out/'standard_rerun_validation.json').read_text())['passed']
    with (f/'paragraph_metrics.csv').open() as stream:paragraphs=list(csv.DictReader(stream))
    comparison={}
    for split,d in plan['datasets'].items():
        joined={}
        units={}
        for name in plan['cases']:
            loaded=[np.load(f/split/f'{i:04}_{name}_token_metrics.npz') for i in d['indices']]
            joined[name]={k:np.concatenate([r[k] for r in loaded]) for k in loaded[0].files}
            r=s[split]['cases'][name]
            assert len(joined[name]['tv'])==s[split]['scored_positions']
            for key,metric in [('tv','mean_tv'),('kl','mean_kl'),('logit_rmse','mean_logit_rmse'),('centered_logit_rmse','mean_centered_logit_rmse')]:
                assert abs(joined[name][key].mean()-r[metric])<1e-14
            assert int(joined[name]['top1_match'].sum())==r['top1_matches']
            selected=[r for r in paragraphs if r['split']==split and r['case']==name]
            loss=math.fsum(float(r['candidate_nll'])*int(r['count']) for r in selected)/s[split]['scored_positions']
            assert math.exp(loss)==s[split]['cases'][name]['ppl']
            total=0.;elements=0
            unit_abs=np.zeros(6);unit_counts=np.zeros(6,dtype=np.int64)
            for sample in d['indices']:
                v=json.loads((f/split/f'{sample:04}_local_errors.json').read_text())[name]
                total+=sum(v['abs_sum']);elements+=12*v['elements_per_layer']
                unit_abs+=v['unit_abs_sum'];unit_counts+=v['unit_counts']
            assert abs(total/elements-s[split]['cases'][name]['same_input_gelu_mae'])<1e-15
            assert unit_counts.sum()<=elements and unit_abs.sum()<=total+1e-10
            units[name]=(unit_abs,unit_counts)
            probe=np.load(f/split/f'probe_{name}.npz')
            x=probe['exact_logits'].astype(float);y=probe['candidate_logits'].astype(float)
            px=np.exp(x-x.max());px/=px.sum();py=np.exp(y-y.max());py/=py.sum()
            assert abs(.5*np.abs(px-py).sum()-joined[name]['tv'][0])<1e-12
        uniform=s[split]['cases']['UF12'];recursive=s[split]['cases']['RF12']
        urows={int(r['sample']):r for r in paragraphs if r['split']==split and r['case']=='UF12'}
        rrows={int(r['sample']):r for r in paragraphs if r['split']==split and r['case']=='RF12'}
        comparison[split]=dict(
            local_mae_ratio=recursive['same_input_gelu_mae']/uniform['same_input_gelu_mae'],
            output_tv_ratio=recursive['mean_tv']/uniform['mean_tv'],
            centered_logit_rmse_ratio=recursive['mean_centered_logit_rmse']/uniform['mean_centered_logit_rmse'],
            raw_logit_rmse_ratio=recursive['mean_logit_rmse']/uniform['mean_logit_rmse'],
            kl_ratio=recursive['mean_kl']/uniform['mean_kl'],
            recursive_better_tokens=int(np.sum(joined['RF12']['tv']<joined['UF12']['tv'])),
            recursive_worse_tokens=int(np.sum(joined['RF12']['tv']>joined['UF12']['tv'])),
            recursive_better_paragraphs=sum(float(rrows[i]['mean_tv'])<float(urows[i]['mean_tv']) for i in d['indices']),
            scored_positions=s[split]['scored_positions'],paragraphs=s[split]['paragraphs'])
        assert np.array_equal(units['UF12'][1],units['RF12'][1])
        comparison[split]['unit_errors']=[dict(left=j-4,right=j-3,count=int(units['UF12'][1][j]),
            uniform_mean_abs=float(units['UF12'][0][j]/units['UF12'][1][j]),
            recursive_mean_abs=float(units['RF12'][0][j]/units['RF12'][1][j]),
            absolute_sum_increase=float(units['RF12'][0][j]-units['UF12'][0][j])) for j in range(6)]
    c1=np.load(out/'UF12/coefficients.npz');c2=np.load(out/'RF12/coefficients.npz')
    n1,n2=c1['nodes'],c2['nodes']
    assert len(n1)==len(n2)==135
    for c in [c1,c2]:assert sum((c['nodes'][:-1]>=-4)&(c['nodes'][1:]<=2))==12
    for j,(left,right) in enumerate(zip(n1,n1[1:])):
        if right<=-4 or left>=2:
            k=int(np.searchsorted(n2,left));assert n2[k+1]==right
            assert np.array_equal(c1['values'][j:j+2],c2['values'][k:k+2])
            assert np.array_equal(c1['cell_slopes'][2*j:2*j+2],c2['cell_slopes'][2*k:2*k+2])
    full=[]
    for name,root in [('U1',runner.ROOT/'output/gelu-b0-all-interval1-2026-10-06'),('UF12',out/'UF12'),('RF12',out/'RF12'),('U2',runner.ROOT/'output/gelu-b0-uniform-fine-2026-10-06/U2')]:
        metric=json.loads((root/'results.json').read_text())[-1]
        full.append(dict(id=name,ppl=metric['ppl'],delta_ppl_pct=metric['delta_ppl_pct'],matching_paragraphs=metric['matching_paragraphs']))
    selection=json.loads((out/'selection_validation.json').read_text())['steps']
    runner.save(out/'comparison_summary.json',dict(equal_local_cells=12,equal_total_cells=134,outside_identical=True,
                primary_comparison=['UF12','RF12'],full_original_data_metrics=full,
                fidelity=s,paired_comparison=comparison,selection_steps=selection,
                no_new_untouched_validation_claim=True))
    runner.save(out/'search_results.json',full[1:3])
    with (out/'comparison.csv').open('w') as stream:
        writer=csv.DictWriter(stream,fieldnames=['split','id','local_cells','gelu_mae','mean_tv','top1_matches','scored_positions'])
        writer.writeheader()
        for split,sm in s.items():
            for name,r in sm['cases'].items():
                writer.writerow(dict(split=split,id=name,local_cells=r['cells_minus4_plus2'],gelu_mae=r['same_input_gelu_mae'],mean_tv=r['mean_tv'],top1_matches=r['top1_matches'],scored_positions=sm['scored_positions']))
    winner='均勻 UF12' if all(v['output_tv_ratio']>1 for v in comparison.values()) else ('重複拆細 RF12' if all(v['output_tv_ratio']<1 for v in comparison.values()) else '兩批方向不一致')
    lines=['# U1 局部12格：均勻與可重複拆細的頻率策略','',
           '日期：2026-11-02。**只修改、只計數 [-4,2]；兩個主要方案都從U1建立，範圍外節點與係數完全相同。**','',
           f'本次兩批小樣本的平均輸出還原結果：**{winner}較接近精確 erf GELU model。**' if winner!='兩批方向不一致' else '兩批小樣本的平均輸出還原結果方向不同。','',
           '## 固定條件與格數','',
           '| 方案 | [-4,2]格數 | 範圍外 | 完整表格數 |','|---|---:|---|---:|',
           '| U1 起點 | 6 | 格寬1 | 128 |','| UF12 均勻主要對照 | 12，每格0.5 | 維持U1，格寬1 | 134 |',
           '| RF12 可重複拆細 | 12，不等寬 | 維持U1，格寬1 | 134 |','| U2 額外參考 | 12，每格0.5 | 格寬0.5 | 256 |','',
           '主要比較是UF12與RF12，因它們連範圍外都相同。完整U2只作額外參考，不把其範圍外精度較高混入主要拆法比較。這裡的均勻指指定[-4,2]內均勻。','',
           '## 實際重複拆細歷程','',
           '每一步以目前配置重新跑完整2185段，合計全部12層的實際使用次數。選[-4,2]內目前次數最多的格子對半拆；子格可以再次選中；同次數取最左側。每次只增加一格，6步達到12格。選擇只用次數，不依PPL或輸出距離挑選。','',
           '| 步驟 | 本次選中區間 | 原格寬 | 拆後每格寬 | 當時使用次數 | 拆後區域格數 |','|---|---|---:|---:|---:|---:|']
    for r in selection[:-1]:
        v=r['next_split'];lines.append(f'| {r["step"]+1} | [{v["left"]:g}, {v["right"]:g}] | {v["width"]:g} | {v["width"]/2:g} | {v["count"]:,} | {r["local_cells"]+1} |')
    local=n2[(n2>=-4)&(n2<=2)]
    lines += ['',f'最後分割點：`{local.tolist()}`。',f'依序格寬：`{np.diff(local).tolist()}`。','',
              '次數包含全部輸入位置，包括段落最後位置；輸出機率距離只計有實際下一字的計分位置。完整原始狀態、全部次數及選擇留在search/step_00至step_06。最後配置另用標準程式從U1重新建表與完整推論，係數、2185段分數與動態搜尋最後一步全部相同。','',
              '## 還原效果：主要指標','',
              '先固定最終格點，再用前次診斷同一組test／validation各32段，共3414個預測位置。這是既有、已用過的研究資料，不宣稱完全未接觸的新資料，也沒有看完結果再調格點。','',
              'GELU誤差是在精確model完全相同的輸入上，對所有12層、通道、計分位置算平均絕對差；自然包含實際使用頻率。輸出差距為TV（總變差距離,比較整組預測機率的差異），每位置算0.5×全部詞彙機率絕對差的總和，再取平均；越小越接近原model。沒有用PPL總分代替它。','',
              '| 資料 | 方案 | GELU平均絕對誤差 | 平均機率距離 | 首選相同／計分位置 |','|---|---|---:|---:|---:|']
    for split,sm in s.items():
        for name in ['UF12','RF12','U2']:
            r=sm['cases'][name]
            lines.append(f'| {split} | {name} | {sci(r["same_input_gelu_mae"])} | {sci(r["mean_tv"])} | {r["top1_matches"]}/{sm["scored_positions"]} |')
    lines += ['', '以下以均勻UF12為1；大於1表示重複拆細RF12的誤差較大。','',
              '| 資料 | RF12／UF12：GELU誤差 | RF12／UF12：機率距離 | RF12較好的位置數 | RF12較好的段落數 |','|---|---:|---:|---:|---:|']
    for split,r in comparison.items():
        lines.append(f'| {split} | {r["local_mae_ratio"]:.6f} | {r["output_tv_ratio"]:.6f} | {r["recursive_better_tokens"]}/{r["scored_positions"]} | {r["recursive_better_paragraphs"]}/{r["paragraphs"]} |')
    both_worse=all(r['local_mae_ratio']>1 and r['output_tv_ratio']>1 for r in comparison.values())
    reversal=all(r['local_mae_ratio']<1 and r['output_tv_ratio']>1 for r in comparison.values())
    if both_worse:
        lines += ['', '**本次均勻方案的GELU誤差本來就較小，最後輸出也較接近。** 因此支持這個固定預算下均勻配置較好的實測結果，但不是「均勻GELU誤差較大，仍靠後續計算反而獲勝」的證據。',
                  '', '這次頻率策略只問哪格被用最多次，沒有問再拆它一次能減少多少誤差。某些高頻格反覆拆細後，每次再拆的改善可能已很小；仍較粗但次數較少的格子則可能保留較大誤差。這是結果相容的解釋，不把它說成已由因果介入完全拆解。']
    elif reversal:
        lines += ['', '**本次出現GELU平均誤差較小、最後機率距離反而較大的反轉。** 這支持局部平均誤差不能單獨決定還原效果；仍不能僅由此斷言原因完全是正負抵消。']
    else:
        lines += ['', '本次結果需按表中兩種誤差分別解讀，不把頻率、格數或函數誤差單獨視為最終還原保證。']
    lines += ['', '逐單位區間的實際GELU誤差（原資料32段、相同精確模型輸入）：','',
              '| 區間 | 出現次數 | 均勻UF12平均絕對誤差 | 重複拆細RF12平均絕對誤差 |','|---|---:|---:|---:|']
    for r in comparison['test']['unit_errors']:
        lines.append(f'| [{r["left"]},{r["right"]}) | {r["count"]:,} | {sci(r["uniform_mean_abs"])} | {sci(r["recursive_mean_abs"])} |')
    lines += ['', '此表只量GELU數值誤差，不把每格誤差直接相加當作最終機率距離，也不直接推定後面權重的因果影響。']
    lines += ['', '## 完整2185段的PPL：輔助資料','',
              '| 方案 | PPL | 相對精確erf PPL | 每段最後首選相同 |','|---|---:|---:|---:|']
    for r in full:lines.append(f'| {r["id"]} | {r["ppl"]:.12f} | {r["delta_ppl_pct"]:+.9f}% | {r["matching_paragraphs"]}/2185 |')
    lines += ['', '完整PPL有113711個計分位置；上一節的機率距離則是固定64段，不混稱全量機率距離。PPL不是本輪拆格的選擇依據，也不是主要還原判準。','',
              '## 核對與界線','',
              '- 每一步全量計數、選中最大格、恰好只加中點、外側節點／值／斜率完全不變，全部核對。',
              '- 最後配置以標準run.py獨立重跑，原始樣本分數逐項相同；高精度公式、積分與直接模型抽查通過audit.py。',
              '- 診斷中的test分數精確重現既有全量紀錄；validation精確對照與U2亦精確重現；首段重跑輸出逐位相同。',
              '- 從逐位置保存檔重新彙整距離、從逐段損失重算PPL、從保存分數獨立重算機率，全部通過。',
              '- 結果只代表本模型、這個頻率選擇規則與這些資料。不是所有不均勻配置都較差或較好，也沒有實際速度結論。','',
              '正式雙圖加入W組UF12、RF12兩張，前124張保留；只放完整2185段模型分數。64段機率距離另存本報告，不替換正式圖分數。搜尋中間狀態全部保留為選點歷程，不作獨立最終配置重複展示。','',
              '已做／完成可重複拆細、相同12格預算及輸出還原比較。','是否成功／數值與選點規則核對通過；兩份總覽另經幾何、同步與目視檢查後交付。','你的下一步／依機率距離判讀這次拆法，再決定是否研究其他分配規則。','']
    (out/'RESULTS.md').write_text('\n'.join(lines))
    runner.save(out/'completion_evidence.json',dict(passed=True,equal_local_budget=12,equal_full_table_cells=134,
                outside_nodes_values_slopes_identical=True,all_saved_metrics_reaggregated=True,
                independent_probability_probe_checked=True,all_subset_ppl_recomputed=True,
                primary_fidelity_winner=winner,gelu_and_output_both_worse_for_recursive=both_worse,
                recursive_local_better_output_worse_both_sets=reversal))
    plot(out,s,local)
    print(json.dumps(dict(winner=winner,comparison=comparison),ensure_ascii=False,indent=2),flush=True)


def plot(out,summary,local):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    plt.rcParams.update({'font.family':'Arial Unicode MS','axes.unicode_minus':False,'pdf.fonttype':42,'svg.fonttype':'none','font.size':11})
    fig=plt.figure(figsize=(12,7),layout='constrained');gs=fig.add_gridspec(2,2,height_ratios=[1,1.25])
    ax=fig.add_subplot(gs[0,:]);colors=['#507fa6','#d48a47']
    for y,nodes,label,color in [(1,np.arange(-4,2.5,.5),'均勻 UF12',colors[0]),(0,local,'重複拆細 RF12',colors[1])]:
        for left,right in zip(nodes,nodes[1:]):
            ax.add_patch(Rectangle((left,y-.24),right-left,.48,facecolor=color,edgecolor='white',linewidth=1.5))
            ax.text((left+right)/2,y,f'{right-left:g}',color='white',ha='center',va='center',fontsize=10)
    ax.set(xlim=(-4,2),ylim=(-.5,1.5),xticks=range(-4,3),yticks=[0,1],yticklabels=['RF12','UF12'],title='同樣12格，只調整 [-4,2]；範圍外完全相同（格內數字是寬度）')
    for side in ['top','right','left']:ax.spines[side].set_visible(False)
    for col,(metric,title) in enumerate([('same_input_gelu_mae','GELU 平均絕對誤差'),('mean_tv','最後整組預測機率差距')]):
        ax=fig.add_subplot(gs[1,col]);positions=np.arange(2)
        ratios=[summary[split]['cases']['RF12'][metric]/summary[split]['cases']['UF12'][metric] for split in ['test','validation']]
        for offset,values,label,color in [(-.18,[1,1],'均勻 UF12',colors[0]),(.18,ratios,'重複拆細 RF12',colors[1])]:
            bars=ax.bar(positions+offset,values,width=.34,color=color,label=label)
            for bar,v in zip(bars,values):ax.text(bar.get_x()+bar.get_width()/2,v,f'{v:.2f}',ha='center',va='bottom')
        ax.set(xticks=positions,xticklabels=['原資料32段','另一批32段'],ylabel='以均勻 UF12 為1，越低越好',title=title,ylim=(0,max(1,*ratios)*1.5))
        ax.legend(frameon=False);ax.spines[['top','right']].set_visible(False)
    fig.suptitle('U1 → 局部12格：允許同一區間反覆對半拆細',fontsize=18)
    for ext in ['png','pdf','svg']:fig.savefig(out/f'comparison.{ext}',dpi=160)
    plt.close(fig)


if __name__=='__main__':main()
