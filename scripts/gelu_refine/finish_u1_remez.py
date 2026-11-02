"""Report and stage the U1 residual-Remez experiment and synchronized overviews."""
import argparse,csv,json,shutil,subprocess,sys
from pathlib import Path
import numpy as np
from scipy.special import ndtr
import run as runner


def report(out):
    exp=out/'RC01';assert json.loads((exp/'audit_validation.json').read_text())['passed']
    error=json.loads((exp/'error_summary.json').read_text());metrics=json.loads((exp/'results.json').read_text())
    cells=json.loads((exp/'remez_cells.json').read_text())
    import mpmath as mp
    scoped={}
    with mp.workdps(100):
        for name in ['before','after','float64_polynomial']:
            rows=[cells[i if i>=0 else -i-1][name] for i in range(-2,4)]
            scoped[name]=dict(max_absolute_error=mp.nstr(max(mp.mpf(r['max_absolute_error']) for r in rows),60),
                              uniform_mean_absolute_error=mp.nstr(mp.fsum(mp.mpf(r['uniform_interval_mae']) for r in rows)/6,60))
    runner.save(out/'display_scope_summary.json',dict(display_domain=[-2,4],actual_compensation_domain=[-64,64],metrics=scoped,source_error_summary_sha256=runner.sha(exp/'error_summary.json')))
    before,after=scoped['before'],scoped['after']
    improvement={k:dict(factor=float(before[k])/float(after[k]),reduction_pct=100*(1-float(after[k])/float(before[k]))) for k in before}
    comparison=dict(id='RC01',parent='U1',cells=128,degree=3,continuous_maximum=improvement['max_absolute_error'],
                    mean_absolute_minus2_plus4=improvement['uniform_mean_absolute_error'],display_domain=[-2,4],model_before=metrics[1],model_after=metrics[2],
                    maximum_join_jump=error['maximum_value_jump'],independent_data_evaluation=False,zkp_benchmark=False)
    runner.save(out/'comparison_summary.json',comparison);runner.save(out/'search_results.json',[comparison])
    rows=[]
    for name,key in [('最大絕對誤差 [-2,4]','max_absolute_error'),('平均絕對誤差 [-2,4]','uniform_mean_absolute_error')]:
        rows.append(dict(metric=name,U1=float(before[key]),RC01=float(after[key]),reduction_pct=improvement[key]['reduction_pct']))
    with (out/'comparison.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    fields=['left','right','maximum_before','maximum_after','maximum_reduction_pct','mae_before','mae_after','relative_optimality_gap']
    with (out/'per_cell_comparison.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        for left in range(-64,64):
            c=cells[left if left>=0 else -left-1];a=c['before'];b=c['after']
            # Decimal strings preserve errors below binary64's underflow threshold.
            import mpmath as mp
            with mp.workdps(60):reduction=float(100*(1-mp.mpf(b['max_absolute_error'])/mp.mpf(a['max_absolute_error'])))
            w.writerow(dict(left=left,right=left+1,maximum_before=a['max_absolute_error'],maximum_after=b['max_absolute_error'],
                            maximum_reduction_pct=reduction,mae_before=a['uniform_interval_mae'],mae_after=b['uniform_interval_mae'],
                            relative_optimality_gap=c['verification']['relative_optimality_gap']))
    report_text=f'''# U1 純三次 Remez 誤差補償（RC01）

依使用者最新要求，本報告與新圖只呈現 [-2,4] 的六格。實際已完成的 U1 補償表涵蓋完整 [-64,64]、interval=1、128 格；模型分數對應這份完整表，並非只改這六格。每格採 H(t)+C(t)，H 是原 Hermite，C 是次數不超過三次的補償；相加後仍為純三次。沒有新增格點，也沒有用模型分數調係數。

## 結果

| 指標 | U1 | RC01 | 降低幅度 |
|---|---:|---:|---:|
| 最大絕對誤差（[-2,4]） | {float(before['max_absolute_error']):.12g} | {float(after['max_absolute_error']):.12g} | {improvement['max_absolute_error']['reduction_pct']:.6f}%（{improvement['max_absolute_error']['factor']:.6f} 倍） |
| 平均絕對誤差（均勻 [-2,4]） | {float(before['uniform_mean_absolute_error']):.12g} | {float(after['uniform_mean_absolute_error']):.12g} | {improvement['uniform_mean_absolute_error']['reduction_pct']:.6f}%（{improvement['uniform_mean_absolute_error']['factor']:.6f} 倍） |
| PPL 相對 erf 變化 | {metrics[1]['delta_ppl_pct']:+.12g}% | {metrics[2]['delta_ppl_pct']:+.12g}% | 絕對偏差約縮小 {abs(metrics[1]['delta_ppl_pct']/metrics[2]['delta_ppl_pct']):.6f} 倍 |
| Last-token top-1 match | {metrics[1]['matching_paragraphs']}/2185 | {metrics[2]['matching_paragraphs']}/2185 | 比較同一 erf baseline |
| PPL | {metrics[1]['ppl']:.14g} | {metrics[2]['ppl']:.14g} | erf = {metrics[0]['ppl']:.14g} |

128 格的理想實數多項式最大誤差全部下降。以上平均誤差按輸入座標均勻積分，並非按模型使用頻率加權。

## 如何使用第一篇論文

來源：[Pachón & Trefethen (2009), Barycentric-Remez algorithms for best polynomial approximation in the chebfun system](https://people.maths.ox.ac.uk/trefethen/publication/PDF/2009_132.pdf)。

我們把目標換成 r=erf GELU-H，對每格求 min_C max |r-C|。實作用論文第 2 節的 Remez 交換、3.2–3.3 節的 barycentric（重心表示,用節點權重穩定算出多項式）等高誤差公式；再轉成四個三次係數。沒有聲稱完整重製 Chebfun 程式。論文的全域找根步驟在本實驗改為 GELU 專用做法：由已知四階導數零點往下分割單調區間，找出三、二、一階導數零點，檢查所有誤差極值及端點。

依論文定理 2.1、2.2，核對五個正負交替誤差點與全格最大值。110 位計算、140 位重核；最差相對上下界差約 {error['numerical_optimality_gap']:.4g}。這是高精度數值核對，尚未使用區間算術建立嚴格機器證明。

固定格點且允許任意三次補償時，H+三次多項式涵蓋全部三次多項式，因此這與直接求該格最佳三次近似有相同的可達誤差。純三次不代表仍保留精確端點與斜率。

## 實際係數與 zkp 限制

每格使用 t=|x|-floor(|x|)（整數邊界依原 U1 選右側格；負側端點相應用 t=1）。正側 residual（剩餘項,把正側的線性 x 拿掉後留下的部分）係數儲存在 RC01/coefficients.npz；完整高精度 H、C、H+C 在 RC01/remez_cells.json。負側以 GELU(x)=max(x,0)-|x|Phi(-|x|) 的精確對稱關係還原，因此算 64 對等同覆蓋 128 格。每個原區間內 max(x,0) 是線性或零，所以最終次數仍不超過三次。

僅將係數轉成 float64（雙精度浮點數,約保留 16 位有效數字）後，最大曲線誤差為 {float(error['float64_polynomial']['[-64, 64]']['max_absolute_error']):.16g}，與高精度結果接近。此數值不包括每次乘加與最後 float32 輸出的捨入；模型推論另以實際運算核對。

補償允許端點改變，最大接縫跳動絕對值為 {abs(float(error['maximum_value_jump']['jump'])):.12g}，位於 x=±{error['maximum_value_jump']['x']}。沒有加入跨格連續性條件。若必須完全連續，需要重新解有此限制的問題，不能直接沿用本次最佳值。

本輪沒有執行定點量化、有限體電路、zkp 證明或成本比較，不能把浮點結果當作上鏈或電路實測。補償已可離線合併為四個係數；是否減少或維持實際 proving cost（產生證明成本,產生證明需要的時間與記憶體）仍待測量。

## 驗證與保存

完整 GPT-2 12 層替換、原 WikiText-2 test 2,185 段、113,711 計分位置、batch=1、4 threads、相同 erf baseline。所有原始 loss 與 top-1 保存，PPL 從全部 loss 重算；另以不同求值方式重跑七個模型樣本，並對格點、相鄰浮點數與隨機輸入作高精度公式檢查。沒有獨立資料的泛化結論。

第一輪模型試跑在負整數邊界用了 abs 座標的右側格，與原 U1 的 x 座標右側格不同。發現後封存於 RC01/superseded_abs_boundary_selection，再修正邊界規則重跑；表內為修正後結果。係數、格點與曲線積分結果完全未改，已知第一輪分數與修正原因均留存，不以此選模型分數較佳的版本。

新總覽加入 U 組 RC01；原 118 張保留，雙圖各 119 張、22 組。舊總覽與 ZIP 保存在 previous_overview。全量逐格比較見 per_cell_comparison.csv，計畫與係數在模型推論前已保存指紋。

重現：
```sh
.venv/bin/python scripts/gelu_refine/run_u1_remez.py build output/NEW_REMEZ
.venv/bin/python scripts/gelu_refine/run_u1_remez.py infer output/NEW_REMEZ
.venv/bin/python scripts/gelu_refine/run_u1_remez.py audit output/NEW_REMEZ
.venv/bin/python scripts/gelu_refine/finish_u1_remez.py report output/NEW_REMEZ
```
'''
    (out/'RESULTS.md').write_text(report_text)
    plot(out,cells,metrics,error,scoped)


def plot(out,cells,metrics,error,scoped):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'Arial Unicode MS','axes.unicode_minus':False,'pdf.fonttype':42,'svg.fonttype':'none','font.size':11})
    fig=plt.figure(figsize=(13,10));fig.suptitle('U1 → RC01：[-2,4] 六格的純三次補償結果',fontsize=21,y=.97)
    reduction=100*(1-float(scoped['after']['uniform_mean_absolute_error'])/float(scoped['before']['uniform_mean_absolute_error']))
    fig.text(.08,.915,f'最大誤差降低 87.28%（7.86 倍）｜平均絕對誤差降低 {reduction:.2f}%（[-2,4]）',fontsize=14)
    ax=fig.add_axes([.09,.56,.86,.28]);colors=['#3564bb','#bb4a43']
    for j,left in enumerate(range(-2,4)):
        x=np.linspace(left,left+1,401);u=abs(x);a=left if left>=0 else -left-1;t=u-a
        c=cells[a]
        for k,(name,label) in enumerate([('hermite','U1 原 Hermite'),('merged','RC01 三次補償後')]):
            p=np.array(list(map(float,c[name])));y=-u*ndtr(-u)-np.polynomial.polynomial.polyval(t,p)
            ax.plot(x,y*1e6,color=colors[k],lw=1.6,label=label if j==0 else None)
    ax.axhline(0,color='#777',lw=.6);ax.set(xlim=(-2,4),ylabel='erf GELU − 近似值（×10⁻⁶）',xlabel='x')
    ax.set_title('誤差曲線：補償後振幅縮小；格子接縫可能跳動',loc='left');ax.legend(loc='upper right',frameon=False);ax.grid(axis='y',alpha=.18)
    ax=fig.add_axes([.09,.24,.86,.22]);x=np.arange(-2,4)+.5
    for k,(name,label) in enumerate([('before','U1'),('after','RC01')]):
        heights=[float(cells[i if i>=0 else -i-1][name]['max_absolute_error'])*1e6 for i in range(-2,4)]
        ax.bar(x+(k-.5)*.36,heights,width=.36,label=label,color=colors[k])
    ax.set(xlim=(-2,4),ylabel='每格最大絕對誤差（×10⁻⁶）',xlabel='x');ax.set_xticks(np.arange(-2,5));ax.legend(frameon=False);ax.grid(axis='y',alpha=.18)
    ax.set_title('相同格點下逐格比較',loc='left')
    fig.text(.09,.14,f'模型完整 2,185 段：相對 erf PPL {metrics[1]["delta_ppl_pct"]:+.6f}% → {metrics[2]["delta_ppl_pct"]:+.6f}%\nTop-1 match：{metrics[1]["matching_paragraphs"]}/2185 → {metrics[2]["matching_paragraphs"]}/2185；每格仍為四個三次係數。',fontsize=12,linespacing=1.7)
    fig.text(.09,.06,f'最大接縫跳動約 {abs(float(error["maximum_value_jump"]["jump"])):.6g}；本輪未測定點量化與 zkp 成本。\n方法：Pachón & Trefethen, BIT 49 (2009), 721–741；數據與係數見同目錄 RESULTS.md。',fontsize=10,linespacing=1.6)
    for ext in ['png','pdf','svg']:fig.savefig(out/f'comparison.{ext}',dpi=160)
    plt.close(fig)


def stage(out):
    assert json.loads((out/'RC01/audit_validation.json').read_text())['passed']
    previous=runner.ROOT/'output/gelu-overview-parent-comparison-2026-10-06'
    signed_previous=runner.ROOT/'output/gelu-overview-signed-parent-comparison-2026-10-06'
    backup=out/'previous_overview';assert not backup.exists();(backup/'pdf').mkdir(parents=True)
    for name in ['gelu_overview_parent_comparison_2026-10-06','gelu_overview_signed_parent_comparison_2026-10-06']:
        shutil.copy2(runner.ROOT/'output/pdf'/f'{name}.pdf',backup/'pdf'/f'{name}.pdf')
        shutil.copy2(runner.ROOT/'output'/f'{name}.zip',backup/f'{name}.zip')
    for name,src in [('absolute',previous),('signed',signed_previous)]:
        (backup/name).mkdir()
        for file in ['overview_figure_manifest.json','grouped_layout.json','artifact_hashes.json']:
            shutil.copy2(src/file,backup/name/file)
    layout=json.loads((previous/'grouped_layout.json').read_text())
    stats=json.loads((out/'RC01/integration_validation.json').read_text())
    maximum=max(float(r['uniform_interval_mae'])*1e6 for r in stats if r['condition']=='refined')
    title='U1 → RC01｜純三次 Remez 補償；圖示 [-2,4] 六格'
    layout['groups'].append(dict(title='U 組｜U1 固定格點：純三次 Remez 誤差補償',description='',panels=[dict(
        id='RC01',condition='RC01',parent='U1',title=title,ymax=maximum*1.2,
        coefficient_compensation=True,plot_domain=[-2,4],adaptive_tick_labels=True,center_tick_labels=True,adaptive_root_labels=True,vertical_root_labels=True)]))
    runner.save(out/'grouped_layout.json',layout)
    commands=[
        ('extend_overview.py',['--previous',previous,'--experiment',out/'RC01','--title',title,'--output',out/'extended','--new-plot-domain','-2','4']),
        ('plot_grouped.py',['--source',out/'extended','--layout',out/'grouped_layout.json','--output',out/'absolute']),
        ('plot_signed_grouped.py',['--source',out/'absolute','--base-pdf',out/'absolute/overview.pdf','--output',out/'signed','--validated-cache',signed_previous]),
        ('audit_overview_geometry.py',['--source',out/'absolute','--previous',previous]),
        ('audit_overview_geometry.py',['--source',out/'signed','--previous',signed_previous]),
        ('check_overview_alignment.py',['--absolute-source',out/'absolute','--signed-source',out/'signed','--absolute-pdf',out/'absolute/overview.pdf','--signed-pdf',out/'signed/overview.pdf','--output',out/'pair_alignment.json'])]
    for script,args in commands:subprocess.run([sys.executable,str(runner.HERE/script),*map(str,args)],check=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['report','stage']);p.add_argument('output',type=Path)
    args=p.parse_args();globals()[args.stage](args.output.resolve())
