"""Recompute all scores and cost summaries from frozen raw measurements."""
import argparse,csv,math
from pathlib import Path
import edge_weight_t01_interpolation as ex
import edge_weight_t01_proof as proof

def model_audit(out):
 plan,_,_=ex.assets(out);ref=ex.read(ex.base.REF/'baseline_erf.json');tokens=ex.read(ex.base.REF/'token_ids.json');total_tokens=sum(map(len,tokens));stats=ex.read(out/'weight_statistics.json')['totals'];rows={}
 for case in plan['cases']:
  d=ex.read(out/'model'/case/'result.json');samples=d['samples'];assert len(samples)==len(tokens)==2185
  assert all(r['sample']==i and r['scored_tokens']==len(tokens[i])-1 for i,r in enumerate(samples))
  count=sum(r['scored_tokens'] for r in samples);assert count==113711
  ppl=math.exp(math.fsum(r['nll']*r['scored_tokens'] for r in samples if r['scored_tokens'])/count)
  assert ppl==d['ppl'];assert 100*(ppl/ref['ppl']-1)==d['relative_ppl_pct'];match=sum(r['last_top1']==r0['last_top1'] for r,r0 in zip(samples,ref['samples']));assert match==d['matching_paragraphs']
  if case=='exact_erf':assert samples==ref['samples']
  elif case=='all_hermite':
   old=ex.read(ex.runner.ROOT/'output/gelu-b-weight-linearization-2026-11-04/test/all_hermite/result.json');assert samples==old['samples'];assert d['operations']['hermite']==total_tokens*36864;assert d['operations']['linear']==0
  else:
   if case=='edge_mixed':assert d['operations']['linear']==total_tokens*36864 and d['operations']['hermite']==total_tokens*stats['hermite_channels']
   else:assert d['operations']['linear']==0 and d['operations']['hermite']==total_tokens*(36864+stats['hermite_channels'])
  rows[case]={k:d[k] for k in ['ppl','relative_ppl_pct','matching_paragraphs','paragraphs','scored_tokens','operations']};rows[case]['top1_pct']=100*match/len(samples)
 audit=dict(passed=True,cases=rows,full_scores_recomputed=True,exact_baseline_reproduced_bitwise=True,all_hermite_reproduced_historical_samples_bitwise=True,
  split_control_relative_ppl_difference_pp=rows['all_hermite_split_control']['relative_ppl_pct']-rows['all_hermite']['relative_ppl_pct'],result_hashes={c:ex.sha(out/'model'/c/'result.json') for c in rows})
 ex.save(out/'model_audit.json',audit);return audit

def report(out):
 audit=model_audit(out);replay=ex.read(out/'model_replay_audit.json');assert replay['passed'] and replay['proof_inputs_recaptured_bitwise'];proof.report(out);cost=ex.read(out/'proof/summary.json');stats=ex.read(out/'weight_statistics.json')['totals'];rows=[]
 for case,label in [('all_hermite','全部 Hermite'),('edge_mixed','逐權重混合插值')]:
  row={'case':case,'label':label,**audit['cases'][case],**{k:v for k,v in cost['cases'][case].items() if k!='rounds'}};rows.append(row)
 previous=ex.read(out/'previous_threshold1_reference.json');assert ex.sha(Path(previous['source']))==previous['sha256']
 summary=dict(model=audit,cost=cost,weights=stats,rows=rows,previous_threshold1_model=previous,scope=ex.read(out/'plan.json'))
 ex.save(out/'comparison.json',summary)
 fields=['case','label','ppl','relative_ppl_pct','matching_paragraphs','paragraphs','top1_pct','proving_seconds_median','peak_rss_mib','median_peak_rss_mib','coefficient_bytes']
 with (out/'comparison.csv').open('w') as f:
  w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(rows)
 a,b=rows;diff=b['matching_paragraphs']-a['matching_paragraphs'];relratio=abs(b['relative_ppl_pct']/a['relative_ppl_pct'])
 text=f'''# 逐權重選擇線性／Hermite，interval = 0.5

完整 [-64,64] 共256格，GPT-2 全12層。每個乘法使用原權重的絕對值：小於0.1用該格兩端的 GELU 線性插值，大於或等於0.1用三次 Hermite。沒有用一條直線代替整個 GELU，也沒有使用線性 Phi×x。

| 指標 | 全部 Hermite | 逐權重混合 | 差異 |
|---|---:|---:|---:|
| top1 match | {a['matching_paragraphs']}/2185 ({a['top1_pct']:.6f}%) | {b['matching_paragraphs']}/2185 ({b['top1_pct']:.6f}%) | {diff:+d} 段 |
| 相對 PPL | {a['relative_ppl_pct']:+.10f}% | {b['relative_ppl_pct']:+.10f}% | 絕對偏差為 {relratio:.4f} 倍 |
| PPL | {a['ppl']:.12f} | {b['ppl']:.12f} | 共同比較精確 erf PPL=72.34369316513298 |
| proving time | {a['proving_seconds_median']:.6f} 秒 | {b['proving_seconds_median']:.6f} 秒 | {cost['proving_pct_change']:+.4f}% |
| memory size，最高抽樣 RSS | {a['peak_rss_mib']:.6f} MiB | {b['peak_rss_mib']:.6f} MiB | {cost['memory_pct_change']:+.4f}% |
| 各輪最高 RSS 的中位數 | {a['median_peak_rss_mib']:.6f} MiB | {b['median_peak_rss_mib']:.6f} MiB | 次要記憶體統計 |
| 原始插值係數 | {a['coefficient_bytes']} bytes | {b['coefficient_bytes']} bytes | +50%，不含權重、索引及證明展開 |

相對 PPL=100×(版本PPL/精確erf PPL−1)，比較「接近精確模型」時看絕對值。top1為每段最後位置是否與精確erf模型首選一致，不是全部113711位置的準確率。

上一輪門檻1的模型結果：top1={previous['matching_paragraphs']}/2185，相對PPL={previous['relative_ppl_pct']:+.10f}%。本輪門檻0.1的首選相同段落數變化為 {b['matching_paragraphs']-previous['matching_paragraphs']:+d}。此段只比較模型品質；成本一律使用本輪重新量測的全Hermite，避免混用不同輪次的時間與記憶體。

## 實際選擇與重複計算

共 {stats['total_weights']:,} 個權重，其中絕對值小於0.1的有 {stats['linear_weights']:,} 個（{100*stats['linear_weights']/stats['total_weights']:.6f}%），絕對值大於或等於0.1的有 {stats['hermite_weights']:,} 個。等於0.1者 {stats['equal_threshold']} 個。
全部36,864個 GELU 座標需要線性，全部也需要Hermite；相同種類的近似由多個乘法共用，不重算768遍。混合成本包含36,864次線性與36,864次Hermite；全Hermite為36,864次。本輪沒有省掉任何Hermite：兩組的完整Hermite輸入、索引、係數與預期輸出已逐欄核對完全相同（full_hermite_retention.json）。

實作：y_j=Σ_i L(x_i)W_small[i,j]+Σ_i H(x_i)W_large[i,j]+bias_j。兩類矩陣完全依每條邊的 |w|<0.1／≥0.1 分開，沒有改為通道最大值或L2選擇。

## 模型品質與捨入對照

全部四組完整2185段、113711計分位置；float32模型及矩陣乘法，插值中間運算float64再轉float32。精確模型與原全Hermite逐段重現，所有保存loss與top1重新計算。

全部Hermite但使用相同拆分乘法的控制：top1={audit['cases']['all_hermite_split_control']['matching_paragraphs']}/2185，相對PPL={audit['cases']['all_hermite_split_control']['relative_ppl_pct']:+.12f}%；相對原乘法僅差 {audit['split_control_relative_ppl_difference_pp']:+.12f} 個百分點。這個控制用來辨識拆分乘法捨入，沒有把控制成本當成原全Hermite成本。

## proving time 與 memory 的範圍

只證明上述 GELU 插值運算，不含矩陣乘法、整個GPT-2、上游輸入來源或在電路內執行逐權重門檻。公開輸入輸出與固定係數受約束；權重門檻、座標對應和重疊輸入由凍結資料驗證程式核對。不能將此表稱為整個模型的證明加速或完整模型記憶體。

使用相同精確模型首段最後位置的12×3072個輸入。輸入縮放2^24、係數／輸出2^40，最後只向下取整一次。這與上方未定點量化的模型PPL分開；未實測固定點整個模型的PPL。

PSE Halo2固定版本，4threads（執行緒,同時工作的計算單位）。六輪交替AB/BA，每組每輪獨立程序、一次暖機與一次正式；全Hermite一份、混合兩份，時間相加，兩份資料與金鑰同時常駐。共36份proof（證明,檢查指定計算確實成立的資料）驗證成功，其中18份正式。時間是六次中位數，不含建立參數、金鑰及驗證。混合 {cost['paired_faster_rounds']}/6 輪較快、{cost['paired_less_memory_rounds']}/6 輪最高抽樣RSS較少。

RSS（常駐記憶體,程序當時實際佔用的記憶體）包含參數、金鑰、輸入與保留配置。最高抽樣值不是瞬時尖峰保證；目標每5毫秒取樣，本次最長間隔 {1000*cost['max_sampling_gap_seconds']:.3f} 毫秒。本機非獨占，不外推其他實作或所有資料。

## 驗證及保留資料

每種證明電路769個邊界／鄰近刻度檢查，13類錯誤拒絕；全部Python/Rust整數結果一致，另以Fraction重算全部輸出及90位獨立端點方程求係數。直接逐邊相乘加總確認12層權重方向與選擇正確；float32投影差異通過保守捨入界。完整proof與錯誤公開值／損壞proof拒絕通過。另重新擷取全部36,864個證明輸入並逐位重現；三種近似配置各抽三段，用獨立NumPy插值重跑完整模型，全部logits逐位相同，保存的loss與top1亦重現。

plan.json、weight_statistics.json、model/、audit.json、model_audit.json、proof/保留跑前設定、原始分數、指紋、每輪proof與記憶體軌跡。

這個方法每個輸出方向可能採不同近似，無法表示成原總覽共用的單一GELU曲線。本輪以獨立比較表呈現，沿用先前逐通道方法的獨立報告方式；既有正式雙總覽及原始數據保持原狀。未以本輪分數調整門檻，未做新獨立資料驗證，不宣稱全域最佳。
'''
 (out/'RESULTS.md').write_text(text)
 ex.save(out/'completion_evidence.json',dict(passed=True,model_audit_sha256=ex.sha(out/'model_audit.json'),formula_audit_sha256=ex.sha(out/'audit.json'),model_replay_audit_sha256=ex.sha(out/'model_replay_audit.json'),cost_summary_sha256=ex.sha(out/'proof/summary.json'),comparison_sha256=ex.sha(out/'comparison.json'),all_four_model_runs_complete=True,all_six_cost_rounds_complete=True,old_overviews_modified=False))
 print(text[:2000],flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('action',choices=['model_audit','report']);p.add_argument('output',type=Path);a=p.parse_args();globals()[a.action](a.output.resolve())
