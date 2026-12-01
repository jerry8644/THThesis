"""Render the completed common-scale sweep, without rerunning measurements."""
from pathlib import Path
import hashlib
import json
import math
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'output/hermite-shared-scale-2026-11-18'
data=json.loads((OUT/'results.json').read_text())
audit=json.loads((OUT/'audit.json').read_text())
assert audit['all_160_settings_completed']
WIDTHS=[1.,.5,.25,.125]
PICKS={1.:14,.5:19,.25:22,.125:27}
START={1.:12,.5:16,.25:20,.125:23}
series={h:sorted([r for r in data['rows'] if r['h']==h and r['batch']=='confirm'],key=lambda r:r['power']) for h in WIDTHS}
plt.rcParams.update({'font.family':'Arial Unicode MS','font.size':11,'axes.unicode_minus':False,
                     'axes.spines.top':False,'axes.spines.right':False,'figure.facecolor':'white'})
BLUE='#146da6';GRAY='#697480';GOLD='#bf8818';ORANGE='#c3653b'

def axis(ax,rows):
    ax.grid(axis='y',color='#e5e9ee',lw=.8);ax.set_axisbelow(True)
    ps=[r['power'] for r in rows]
    ax.set_xticks(ps,[f'$2^{{{p}}}$' for p in ps])
    ax.set_xlabel('共同倍率 A：input / output / 端點值 / 斜率')

def curve(ax,rows,h,key):
    ax.plot([r['power'] for r in rows],[r[key] for r in rows],'-o',color=BLUE,lw=2,ms=4)
    p=PICKS[h];r=next(r for r in rows if r['power']==p)
    ax.scatter(p,r[key],s=110,facecolors='none',edgecolors=GOLD,lw=2,zorder=5)
    ax.axhline(r['U'] if key=='E' else 100,color=GRAY,ls='--',lw=1.2)

fig,axs=plt.subplots(2,2,figsize=(15,10))
fig.subplots_adjust(top=.85,bottom=.085,left=.08,right=.975,hspace=.48,wspace=.24)
fig.suptitle('重新量測：所有量化倍率統一為 A',fontsize=23,y=.97)
fig.text(.5,.925,'斜率倍率 C = A；input / output 使用同一倍率。沒有額外 float32 截斷。',ha='center',fontsize=13)
fig.text(.5,.886,'灰虛線：未量化 Hermite；金圈：改善趨緩的候選位置。圖中顯示候選附近的實測曲線。',ha='center',fontsize=11,color=GRAY)
for ax,h in zip(axs.flat,WIDTHS):
    rows=[r for r in series[h] if START[h]<=r['power']<=min(30,PICKS[h]+5)]
    curve(ax,rows,h,'E_over_U_pct');axis(ax,rows)
    ax.set_title(f'格寬 {h:g}：候選 $2^{{{PICKS[h]}}}$',loc='left',fontsize=16,pad=12)
    ax.set_ylabel('總平均誤差（未量化 Hermite = 100）')
    lo=min(100,min(r['E_over_U_pct'] for r in rows));hi=max(r['E_over_U_pct'] for r in rows)
    ax.set_ylim(lo-(hi-lo)*.09,hi+(hi-lo)*.13)
fig.savefig(OUT/'shared_scale_curves.png',dpi=160);fig.savefig(OUT/'shared_scale_curves.svg')
plt.close(fig)

fig,axs=plt.subplots(2,2,figsize=(15,10))
fig.subplots_adjust(top=.85,bottom=.085,left=.09,right=.975,hspace=.48,wspace=.24)
fig.suptitle('每提高一級精度，總誤差減少多少',fontsize=23,y=.97)
fig.text(.5,.925,'改善幅度 =（前一級總誤差 − 本級總誤差）÷ 原 Hermite 插值誤差 × 100%',ha='center',fontsize=12)
fig.text(.5,.886,'正值代表改善，負值代表回升；所有設定均使用完全相同的輸入樣本。',ha='center',fontsize=11,color=GRAY)
for ax,h in zip(axs.flat,WIDTHS):
    rows=[r for r in series[h] if START[h]<=r['power']<=min(30,PICKS[h]+5)]
    for r in rows:
        v=r['decrease_over_U_pct'];ax.bar(r['power'],v,width=.6,color=BLUE if v>=0 else ORANGE)
        ax.annotate(f'{v:+.3f}' if abs(v)<.1 else f'{v:+.2f}',(r['power'],v),xytext=(0,5 if v>=0 else -5),textcoords='offset points',ha='center',va='bottom' if v>=0 else 'top',fontsize=9)
    ax.axhline(0,color=GRAY,lw=.8);ax.margins(y=.24);axis(ax,rows)
    ax.set_title(f'格寬 {h:g}：提高到橫軸倍率的改善',loc='left',fontsize=15,pad=12)
    ax.set_ylabel('改善幅度（原插值誤差的 %）')
fig.savefig(OUT/'shared_scale_improvement.png',dpi=160);fig.savefig(OUT/'shared_scale_improvement.svg')
plt.close(fig)

fig,axs=plt.subplots(2,2,figsize=(15,10))
fig.subplots_adjust(top=.85,bottom=.085,left=.09,right=.975,hspace=.48,wspace=.24)
fig.suptitle('共同倍率完整掃描：四種格寬，各 20 級',fontsize=23,y=.97)
fig.text(.5,.92,'A = 2¹¹ 到 2³⁰；灰虛線：未量化 Hermite。縱軸為對數刻度。',ha='center',fontsize=12)
for ax,h in zip(axs.flat,WIDTHS):
    rows=series[h];curve(ax,rows,h,'E');axis(ax,rows[::2]+rows[-1:]);ax.set_yscale('log')
    ax.set_title(f'格寬 {h:g}',loc='left',fontsize=16,pad=12);ax.set_ylabel('總平均絕對誤差')
fig.savefig(OUT/'shared_scale_full_curves.png',dpi=160);plt.close(fig)

selected=[]
for h,p in PICKS.items():
    r=next(r for r in series[h] if r['power']==p)
    s=next(s for s in data['rows'] if s['batch']=='screen' and s['h']==h and s['power']==p)
    later=[a for a in series[h] if a['power']>p]
    selected.append(dict(h=h,power=p,A=2**p,C=2**p,E=r['E'],U=r['U'],Q=r['Q'],
                         E_over_U_pct=r['E_over_U_pct'],Q_over_U_pct=r['Q_over_U_pct'],
                         next_three_step_improvements_over_U_pct=[a['decrease_over_U_pct'] for a in later[:3]],
                         maximum_later_absolute_step_over_U_pct=max(abs(a['decrease_over_U_pct']) for a in later),
                         two_batch_E_difference_over_U_pct=100*abs(s['E']-r['E'])/r['U']))
(OUT/'candidates.json').write_text(json.dumps(dict(selection='Post-hoc descriptive candidates, not a fitted knee or declared optimal precision',candidates=selected),ensure_ascii=False,indent=2)+'\n')
lines=['# 統一倍率的新實驗','',
       '**input、output、端點值、斜率全部使用 A=2^p，斜率 C=A。**',
       '中間乘加使用完整整數，最後輸出向下取整一次。輸入、端點值與斜率採最近偶數取整。沒有額外 float32 轉換。',
       'A 是放大倍率，不是總位元數；整數部分仍須容納數值範圍。格寬 h 下 S=A×h 是格寬的整數表示，不是另一個斜率精度。','',
       'LUT [-64,64]；平均誤差評估 [-5,5]，均勻分層取樣。四種格寬，各測 2^11 到 2^30，共 80 種設定。',
       '第一批 81,920 點，第二批 163,840 點，合計 160 次評估；每批所有設定共用相同輸入。圖表與主表採第二批。',
       '與舊圖相比，本次同時統一斜率倍率並移除 float32 額外截斷；不能把新舊差異全歸因於其中一項。','',
       '## 供評估的候選位置','',
       '|格寬|共同倍率 A=C|總誤差 E|原插值誤差 U|總誤差／插值誤差|量化／插值誤差|下一級改善／U|',
       '|---|---|---:|---:|---:|---:|---:|']
for r in selected:
    lines.append(f"|{r['h']:g}|2^{r['power']} = {r['A']:,}|{r['E']:.10e}|{r['U']:.10e}|{r['E_over_U_pct']:.6f}%|{r['Q_over_U_pct']:.6f}%|{r['next_three_step_improvements_over_U_pct'][0]:+.6f}%|")
lines+=['','以上為看完完整曲線後整理的候選，未預設任意誤差百分比，也不宣稱唯一最佳。',
        '原插值誤差不是嚴格下限；量化有時會抵消插值誤差。總誤差略低於原 Hermite，不代表量化影響更小。',
        '0.125 的新曲線在 2^27 已接近原 Hermite；不再沿用舊 float32 曲線的停滯結論。','',
        '## 逐級完整數據','',
        'E=mean|f−Y|；Q=mean|H−Y|；U=mean|f−H|。U 使用既有高精度積分並另算樣本 U 核對。',
        '改善幅度＝（前一級 E−本級 E）÷U×100%。負值代表誤差回升，不刪除。','']
for h in WIDTHS:
    lines += [f'### 格寬 {h:g}','','|倍率|總平均誤差 E|E/U|Q/U|每級改善／U|較前級總誤差減少 %|','|---|---:|---:|---:|---:|---:|']
    for r in series[h]:
        delta='—' if r['decrease_over_U_pct'] is None else f"{r['decrease_over_U_pct']:+.6f}%"
        relative='—' if r['decrease_over_previous_E_pct'] is None else f"{r['decrease_over_previous_E_pct']:+.6f}%"
        lines.append(f"|2^{r['power']}|{r['E']:.12e}|{r['E_over_U_pct']:.6f}%|{r['Q_over_U_pct']:.6f}%|{delta}|{relative}|")
    lines.append('')
lines+=['## 核對與限制','',
        f"全部 {sum(x['exact_fraction_checks'] for x in audit['checks'])+audit['sampled_fraction_checks']:,} 次獨立有理數核對通過，包含完整 LUT 每個端點與前後一個輸入刻度。",
        '整數中間值上界小於 signed 128-bit 範圍；沒有整數溢位。兩批原始輸入、所有 LUT 係數、逐格誤差、輸出指紋、程式與跑前計畫均保存。',
        '兩批是取樣穩定性檢查，不是嚴格誤差上界或統計顯著性保證。小到與取樣變動相近的差異不作優劣宣稱。',
        '參考函數與係數生成採 float64；不宣稱任意高精度的精確實數計算。',
        '這次只測函數準確度，沒有重跑模型或 ZKP 成本；舊 ZKP 時間不能直接套到 C=A 的新電路。','',
        '|格寬|候選處兩批 E 差異／U|候選後全部已測步驟最大絕對變化／U|','|---|---:|---:|']
for r in selected:
    lines.append(f"|{r['h']:g}|{r['two_batch_E_difference_over_U_pct']:.6f}%|{r['maximum_later_absolute_step_over_U_pct']:.6f}%|")
(OUT/'REPORT.md').write_text('\n'.join(lines)+'\n')
(OUT/'source'/Path(__file__).name).write_bytes(Path(__file__).read_bytes())
print(json.dumps(selected,ensure_ascii=False,indent=2))
