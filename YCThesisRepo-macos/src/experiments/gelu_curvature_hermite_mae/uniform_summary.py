"""High-precision rankings and figures for both explicitly separated stages."""
import csv
import itertools
import json
from pathlib import Path
import mpmath as mp
from uniform_stage import ranks, save, write_csv


def read_csv(path):
    with open(path) as stream:return list(csv.DictReader(stream))


def spearman(xs,ys):
    if len(xs)<3 or len(set(xs))<2 or len(set(ys))<2:return None
    a,b=ranks(xs),ranks(ys);c=mp.mpf(len(xs)+1)/2
    return mp.fsum((x-c)*(y-c) for x,y in zip(a,b))/mp.sqrt(mp.fsum((x-c)**2 for x in a)*mp.fsum((y-c)**2 for y in b))


def in_scope(row,scope):
    a,b=mp.mpf(row['left']),mp.mpf(row['right'])
    return scope=='all' or (scope=='negative' and b<=0) or (scope=='nonnegative' and a>=0) or (scope=='center' and a>=-4 and b<=4)


def analyze(uniform, records=None):
    from numerics import decimal
    correlations=[];counterexamples=[]
    comparisons=[('stage1','shared','interval_mean_curvature','uniform_interval_mae',uniform,['all_intervals'])]
    if records:
        for layer,rows in records.items():
            for field in ['uniform_interval_mae','interval_mean_curvature']:
                comparisons.append(('stage2',layer,field,'empirical_mae',rows,['primary','all_nonempty']))
    for stage,layer,xf,yf,rows,thresholds in comparisons:
        for scope in ['all','negative','nonnegative','center']:
            scoped=[r for r in rows if in_scope(r,scope)]
            for threshold in thresholds:
                selected=[r for r in scoped if threshold=='all_intervals' or (int(r['count']) and
                    (threshold=='all_nonempty' or (int(r['count'])>=100 and int(r['paragraph_count'])>=10)))]
                xs=[mp.mpf(r[xf]) for r in selected];ys=[mp.mpf(r[yf]) for r in selected]
                # Compare full-precision values; exact ties are intentional.
                stable=all((b-a)/max(abs(a),abs(b))>mp.mpf('1e-20') for vals in [xs,ys]
                           for a,b in zip(sorted(set(vals)),sorted(set(vals))[1:]))
                rho=spearman(xs,ys) if stable else None
                total=sum(int(r.get('count',0)) for r in rows)
                scoped_total=sum(int(r.get('count',0)) for r in scoped)
                included=sum(int(r.get('count',0)) for r in selected)
                context={'stage':stage,'layer':layer,'scope':scope,'threshold':threshold,'x_metric':xf,'y_metric':yf}
                inverse=ties=equal_x=0
                if stable and stage=='stage2':
                    groups=[list(group) for _,group in itertools.groupby(sorted(selected,key=lambda r:mp.mpf(r[xf])),lambda r:mp.mpf(r[xf]))]
                    pairs=[]
                    for lo,hi in zip(groups,groups[1:]):
                        pairs.extend((a,b,False) for a in lo for b in hi)
                    for group in groups:
                        pairs.extend((a,b,True) for a,b in itertools.combinations(group,2))
                    for a,b,same_x in pairs:
                        ya,yb=mp.mpf(a[yf]),mp.mpf(b[yf])
                        if same_x:
                            kind='same_predictor_empirical_difference';equal_x+=1
                        elif yb<ya:kind='adjacent_rank_inversion';inverse+=1
                        elif yb==ya:kind='empirical_tie';ties+=1
                        else:continue
                        counterexamples.append({**context,'kind':kind,'interval_a':a['interval'],'interval_b':b['interval'],
                            'x_a':a[xf],'x_b':b[xf],'y_a':a[yf],'y_b':b[yf],'y_b_minus_y_a':decimal(yb-ya,100)})
                correlations.append({**context,'included_intervals':len(selected),'included_inputs':included if stage=='stage2' else '',
                    'input_coverage_fraction':decimal(mp.mpf(included)/total,60) if total else '',
                    'scope_input_coverage_fraction':decimal(mp.mpf(included)/scoped_total,60) if scoped_total else '',
                    'spearman':decimal(rho,60) if rho is not None else '',
                    'status':'unresolved' if not stable else ('ok' if rho is not None else 'not_computable'),
                    'reason':'' if rho is not None else ('numerical order unresolved' if not stable else 'fewer than 3 intervals or constant metric'),
                    'adjacent_rank_inversions':inverse,'empirical_ties':ties,'same_predictor_pairs':equal_x})
    return correlations,counterexamples


def figures(out,uniform,records=None):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter,MaxNLocator
    import numpy as np
    audit={'method':'positive quantities: arbitrary-precision log10, then float64; differences: linear signed axis; no epsilon',
           'positive_float64_underflows':[],'zeros':[],'missing':[]}
    def values(rows,field,log=False,label='shared'):
        result=[]
        for r in rows:
            val=r[field];loc={'layer':label,'interval':r['interval'],'field':field}
            if val=='':audit['missing'].append(loc);result.append(np.nan);continue
            v=mp.mpf(val)
            if v==0:audit['zeros'].append(loc)
            if v>0 and float(v)==0:audit['positive_float64_underflows'].append({**loc,'value':val})
            result.append(float(mp.log10(v)) if log and v>0 else (np.nan if log else float(v)))
        return np.array(result)
    def log_ticks(ax):
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v,pos:f'$10^{{{v:g}}}$'))
        ax.yaxis.set_major_locator(MaxNLocator(5))
    h = mp.mpf(uniform[0]['right'])-mp.mpf(uniform[0]['left'])
    x=np.array([float((mp.mpf(r['left'])+mp.mpf(r['right']))/2) for r in uniform])
    u=values(uniform,'uniform_interval_mae',True)
    k=values(uniform,'interval_mean_curvature',True)
    for view,limits in [('full',(-64,64)),('center',(-4,4))]:
        mask=(x>=limits[0])&(x<=limits[1])
        fig,axes=plt.subplots(2,1,figsize=(12,7),sharex=True,layout='constrained')
        for ax,y,label,color in zip(axes,[u,k],['Uniform interval MAE U','Mean curvature K (exploratory)'],['#bd4b29','#38689f']):
            ax.plot(x[mask],y[mask],'.-',ms=3,lw=1,color=color);log_ticks(ax)
            ax.set_ylabel(label);ax.grid(alpha=.2)
        axes[-1].set_xlabel('GELU interval midpoint x');axes[-1].set_xlim(limits)
        fig.suptitle(f'Input-independent cubic Hermite error | h = {h}')
        fig.savefig(out/f'figure1_uniform_{view}.png',dpi=150);plt.close(fig)
    if records:
        parsed={}
        for layer,rows in records.items():
            parsed[layer]={f:values(rows,f,f in ['empirical_mae'],layer) for f in ['empirical_mae','mae_difference','mae_ratio','count']}
        for view,limits in [('full',(-64,64)),('center',(-4,4))]:
            mask=(x>=limits[0])&(x<=limits[1])
            for layer,rows in records.items():
                d=parsed[layer]
                fig,axes=plt.subplots(4,1,figsize=(12,10),sharex=True,layout='constrained')
                axes[0].plot(x[mask],u[mask],color='#333333',label='Uniform U',lw=1)
                display=d['empirical_mae'].copy();display[~mask]=np.nan
                axes[0].plot(x,display,'.-',ms=3,color='#bd4b29',label='Empirical MAE');log_ticks(axes[0]);axes[0].legend()
                # Zero empirical errors are displayed separately, never shifted.
                zero=mask&np.array([r['empirical_mae']!='' and mp.mpf(r['empirical_mae'])==0 for r in rows])
                if zero.any():axes[0].scatter(x[zero],np.full(zero.sum(),.03),transform=axes[0].get_xaxis_transform(),marker='x',label='exact zero');axes[0].legend()
                axes[0].set_ylabel('Mean absolute error')
                for ax,field,label in zip(axes[1:],['mae_difference','mae_ratio','count'],['Empirical - U','Empirical / U','Input count']):
                    display=d[field].copy();display[~mask]=np.nan
                    if field=='count':display[display==0]=np.nan;ax.set_yscale('log')
                    ax.plot(x,display,'.-',lw=.9,ms=2,color='#38689f');ax.set_ylabel(label)
                    if field in ['mae_difference','mae_ratio']:ax.axhline(0 if field=='mae_difference' else 1,color='gray',lw=.7,ls='--')
                for ax in axes:ax.grid(alpha=.2)
                axes[-1].set_xlabel('GELU interval midpoint x');axes[-1].set_xlim(limits)
                fig.suptitle(f'GPT-2 layer {layer} | uniform baseline vs real input | {view}')
                fig.savefig(out/f'figure3_layer_{layer}_{view}.png',dpi=150);plt.close(fig)
            fig,axes=plt.subplots(3,4,figsize=(16,11),layout='constrained')
            for layer,ax in enumerate(axes.flat):
                d=parsed[str(layer)];valid=mask&np.isfinite(d['empirical_mae'])
                for sign,color in [(x<0,'#38689f'),(x>=0,'#bd4b29')]:
                    take=valid&sign;sizes=8+50*np.sqrt(d['count'][take]/max(d['count'].max(),1))
                    ax.scatter(u[take],d['empirical_mae'][take],s=sizes,color=color,alpha=.65)
                if valid.any():
                    lo=min(u[valid].min(),d['empirical_mae'][valid].min());hi=max(u[valid].max(),d['empirical_mae'][valid].max())
                    ax.plot([lo,hi],[lo,hi],ls='--',lw=.8,color='gray')
                zeros=sum(mask[j] and r['empirical_mae']!='' and mp.mpf(r['empirical_mae'])==0 for j,r in enumerate(records[str(layer)]))
                if zeros:ax.text(.02,.97,f'Exact zero MAE: {zeros} intervals (outside log axes)',transform=ax.transAxes,va='top',fontsize=7)
                log_ticks(ax);ax.xaxis.set_major_formatter(FuncFormatter(lambda v,pos:f'$10^{{{v:g}}}$'));ax.xaxis.set_major_locator(MaxNLocator(4))
                ax.set_xlabel('Uniform interval MAE U');ax.set_ylabel('Empirical MAE');ax.set_title(f'Layer {layer}');ax.grid(alpha=.2)
            fig.suptitle(f'Uniform vs empirical MAE | {view} | point size: count | dashed: equality')
            fig.savefig(out/f'figure2_scatter_{view}.png',dpi=150);plt.close(fig)
    save(out/'plot_conversions.json',audit)


def report(out,uniform,correlations,records=None):
    n = len(uniform)
    h = mp.mpf(uniform[0]['right'])-mp.mpf(uniform[0]['left'])
    ordered=sorted(uniform,key=lambda r:mp.mpf(r['uniform_mae_rank']))
    lines=['# GELU 固定格寬 Hermite：均勻區間 MAE 與真實輸入對照','',
           f'第一階段已完成：全部 {n} 格的均勻區間 MAE（平均絕對誤差,格內每個位置同等計入）直接積分、排序與數值驗證通過。',
           '第二階段：'+('已完成；經來源與原始陣列驗證後，重用既有實際輸入誤差批次並重新彙整對照。' if records else '未執行；本階段未載入模型或輸入資料。'),'',
           f'固定 h={h}，範圍 [-64,64]；目標為 erf GELU，近似為未量化三次端點 Hermite。',
           'U = (1/h)∫|H(x)-f(x)|dx。先取絕對值再積分；U 是均勻分布基準，不是未知真實分布 MAE 的預測或上限。未設定應用誤差門檻。','',
           '## 均勻基準：最高誤差區間','',
           '| 平均名次 | 區間 | U |','|---:|---|---:|']
    for r in ordered[:20]:lines.append(f"| {r['uniform_mae_rank']} | [{r['left']}, {r['right']}) | {mp.nstr(mp.mpf(r['uniform_interval_mae']),12)} |")
    lines+=['',f'全部 {n} 格均為正值，鏡像區間各自積分後通過相對差 ≤ 1e-20，合併成 {n//2} 組同值排名；同值採平均名次。完整數值與排序見 `uniform_interval_stats.csv`、`uniform_interval_ranking.csv`。',
            f"最小 U = {mp.nstr(min(mp.mpf(r['uniform_interval_mae']) for r in uniform),12)}；尾端小值保留高精度十進位字串。",'',
            '![均勻基準中心](figure1_uniform_center.png)','', '![均勻基準全範圍](figure1_uniform_full.png)','',
            '## 數值驗證','',
            f'- 全部 {n} 格獨立以 80、160 位積分，再於 160 位細分每個積分子區間重算；U 的重算亦改用 x 座標並除以 h，核對正規化。',
            '- 被積函數除以中點常態密度後自適應積分，再還原縮放；積分誤差估計相對值 < 1e-50。80/160 位與細分結果相對差 ≤ 1e-20。',
            '- 原始殘差在端點有雙重零點；依 Rolle 定理，內部零點數不超過四階導數的格內零點數。每格至多一個，因此用端點二階殘差的符號完整判定有無內部變號；如有則二分定位並分段積分。未以固定網格猜測同號。',
            '- 曲率遇到 ±sqrt(2) 時分段。全部端點、中點、端點值與斜率條件、鏡像誤差及排名分組均通過。正側解析消去可精確重現的線性項；曲率仍獨立計算。','']
    if records:
        coverage=json.loads((out/'coverage.json').read_text())
        lines+=['## 真實輸入對照','',
                f"固定 100 段、12 層，共 {coverage['pooled']['total']:,} 個輸入；表內 {coverage['pooled']['inside']:,}，表外 {coverage['pooled']['below']+coverage['pooled']['above']:,}。保留 GPT-2 原本 tanh GELU；只比較同一批輸入上的函數近似誤差。",
                f'逐層與合併表均保存 {n} 格；空格仍有 U、K，實際 MAE、差值、比值與位置摘要保持缺值。合併以總誤差除以輸入總數，段與文章以識別碼聯集去重。','',
                'Spearman correlation（等級相關,比較兩組數值的排名是否一致）逐格等權；主要門檻為至少 100 個輸入且涵蓋 10 段文字。以下比較 U 與實際 MAE；各側及中心的完整結果見 `correlations.csv`。','',
                '| 層 | 全範圍主要係數 | 納入格數 | 輸入涵蓋率 | 相鄰名次逆序 | 中心主要係數 |','|---|---:|---:|---:|---:|---:|']
        for layer in records:
            rs=[r for r in correlations if r['stage']=='stage2' and r['layer']==layer and r['x_metric']=='uniform_interval_mae' and r['threshold']=='primary']
            a=next(r for r in rs if r['scope']=='all');c=next(r for r in rs if r['scope']=='center')
            fmt=lambda r:mp.nstr(mp.mpf(r['spearman']),8) if r['spearman'] else r['status']
            lines.append(f"| {layer} | {fmt(a)} | {a['included_intervals']} | {float(a['input_coverage_fraction']):.5%} | {a['adjacent_rank_inversions']} | {fmt(c)} |")
        pooled=[r for r in records['pooled'] if r['empirical_mae']]
        largest=sorted(pooled,key=lambda r:abs(mp.mpf(r['mae_difference'])),reverse=True)[:8]
        lines+=['','合併資料中，以下區間的絕對差值最大；比值需和絕對差值一起看，不能只用極小 U 的比值判斷重要性。','',
                '| 區間 | U | 實際 MAE | 實際 − U | 實際 / U |','|---|---:|---:|---:|---:|']
        for r in largest:lines.append(f"| [{r['left']}, {r['right']}) | "+' | '.join(mp.nstr(mp.mpf(r[f]),9) for f in ['uniform_interval_mae','empirical_mae','mae_difference','mae_ratio'])+' |')
        lines+=['','`counterexamples.csv` 依相鄰不同預測指標名次組逐對檢查逆序，同 U 的鏡像格另列實際 MAE 差異；不判為 U 逆序。曲率輔助比較清楚標示為另一組指標。','',
                '![合併中心對照](figure3_layer_pooled_center.png)','', '![合併完整對照](figure3_layer_pooled_full.png)','',
                '![逐層中心散點](figure2_scatter_center.png)','',
                '## 資料重用證據','',
                '舊版結果保持原樣。`reuse_audit.json` 保存資料、模型、程式、計算後端、係數、原始陣列與批次檔指紋核對；`samples.json` 保存抽樣與定位資訊。本目錄 `raw/` 以相對符號連結引用已驗證原始檔，來源依賴明確記錄。',
                '所有原始陣列重新檢查形狀、有限值、逐格計數；批次總和與直接總和核對；重新驗證固定真實輸入的 80/160 位原公式誤差及原運算後端。既有 MAE 明確映射為 empirical_mae，未當成 U。',
                '完整點誤差沿用 GMP 384-bit 的有截斷界收斂級數，保留所有精確 float32 輸入與出現次數；不是重新抽樣、整數量化或固定網格均值。','']
    lines+=['## 曲率探索性比較與限制','',
            'K 與 U、K 與實際 MAE 的相關結果僅供探索。全範圍、負側、非負側及 [-4,4] 中心皆分開報告，避免僅依尾端共同衰減推論。','',
            '| 範圍 | K 對 U：全部區間 | K 對合併實際 MAE：主要門檻 |','|---|---:|---:|']
    for scope,label in [('all','全範圍'),('negative','負側'),('nonnegative','非負側'),('center','中心 [-4,4]')]:
        a=next(r for r in correlations if r['stage']=='stage1' and r['scope']==scope)
        b=next((r for r in correlations if r['stage']=='stage2' and r['layer']=='pooled' and r['scope']==scope and r['threshold']=='primary' and r['x_metric']=='interval_mean_curvature'),None)
        fmt=lambda r:mp.nstr(mp.mpf(r['spearman']),8) if r and r['spearman'] else '未執行或無法計算'
        lines.append(f'| {label} | {fmt(a)} | {fmt(b)} |')
    lines+=['',
            '本實驗只描述函數近似誤差與這批固定輸入的差異；不推論曲率因果關係、不計算顯著性，也不評估或推論 GPT-2 預測準確率。',
            '圖表正值先以高精度取 log10（以 10 為底的對數,讓極小與較大數值能同圖比較）再轉換；零值與缺值獨立處理，差值保留正負，不加任意小常數。','']
    (out/'report.md').write_text('\n'.join(lines))


def stage1_artifacts(out):
    mp.mp.dps=170
    rows=read_csv(out/'uniform_interval_stats.csv');correlations,_=analyze(rows)
    write_csv(out/'correlations.csv',correlations)
    figures(out,rows);report(out,rows,correlations)
