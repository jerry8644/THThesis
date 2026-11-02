"""Show search and untouched-data scores without mixing their baselines."""
import json,sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
out=Path(sys.argv[1]).resolve();summary=json.loads((out/'strategy_summary.json').read_text());history=json.loads((out/'root_search_history.json').read_text());f=json.loads((out/'candidate_freeze.json').read_text())
plt.rcParams.update({'font.family':'Arial Unicode MS','axes.unicode_minus':False,'font.size':11})
fig,axs=plt.subplots(1,3,figsize=(17,5.5));ax=axs[0];ordered=sorted(history,key=lambda x:x['k']);ax.plot([x['t'] for x in ordered],[x['delta_ppl_pct'] for x in ordered],'o-',color='#3564bb');ax.axhline(0,color='black',lw=.8);chosen=next(x for x in history if x['id']==summary['selected_id']);ax.scatter([chosen['t']],[chosen['delta_ppl_pct']],c='#c62828',s=100,zorder=5);ax.annotate(chosen['id'],(chosen['t'],chosen['delta_ppl_pct']),xytext=(5,-18),textcoords='offset points');ax.set(xlabel='[-1,0] 內點相對位置 k/65536',ylabel='相對 PPL（%）',title='固定11格，只調一個內點（點為實測）')
cal_summary=json.loads((out/'comparison_summary.json').read_text());cal={k:cal_summary['references'][k] for k in ['U2','U3','U4']};cal['candidate']=summary['calibration']
for ax,metrics,title in [(axs[1],cal,'搜尋資料：2,185段'),(axs[2],summary['heldout']['metrics'],f'未參與搜尋：{summary["heldout_data"]["paragraphs"]}段')]:
 ids=['U2','U3','U4','candidate'];values=[max(abs(metrics[k]['delta_ppl_pct']),1e-12) for k in ids];labels=['U2\n12格','U3\n24格','U4\n48格',summary['selected_id']+'\n11格'];display=[round(v,8) for v in values];best=min(display);bars=ax.bar(labels,values,color=['#c62828' if v==best and display.count(best)==1 else '#6c8fc3' for v in display]);bars[-1].set_edgecolor('black');bars[-1].set_linewidth(1.4);ax.set_yscale('log');ax.set_ylim(min(values)/3,max(values)*5)
 for i,k in enumerate(ids):ax.text(i,values[i]*1.2,f'{metrics[k]["delta_ppl_pct"]:+.8f}%',ha='center',fontsize=9)
 ax.set(title=title,ylabel='相對 PPL 絕對值（%，對數刻度）')
for ax in axs:ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
fig.suptitle('U1 單點策略重現：搜尋成功與獨立驗證分開判定',fontsize=17,y=.98)
fig.text(.5,.015,'兩份資料各自比較自己的精確 erf GELU baseline；候選在查看驗證結果前固定，之後沒有回頭調整。\n紅柱＝該份資料中相對PPL絕對值最小；黑框＝固定候選。',ha='center',fontsize=9)
fig.tight_layout(rect=[0,.06,1,.93]);fig.savefig(out/'strategy_validation.png',dpi=160);plt.close(fig)
print('Strategy validation figure created.')
