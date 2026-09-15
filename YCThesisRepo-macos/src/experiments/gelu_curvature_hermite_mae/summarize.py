"""Audit, aggregate, rank in high precision, and render descriptive results."""
import csv
import json
import math
from pathlib import Path
import mpmath as mp
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MaxNLocator
from collect import OUT, save, sha
from numerics import decimal, error
from run import initialize, native_one


def read_csv(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def write_csv(path,rows):
    with open(path,'w') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def new_stat():
    return {'n':0,'sum':mp.mpf(0),'max':mp.mpf(0),'position':mp.mpf(0),'samples':set(),'articles':set()}


def ranks(values):
    order=sorted(range(len(values)),key=lambda i:values[i]);result=[mp.mpf(0)]*len(values)
    start=0
    while start<len(order):
        end=start+1
        while end<len(order) and values[order[end]]==values[order[start]]:end+=1
        rank=mp.mpf(start+1+end)/2
        for i in order[start:end]:result[i]=rank
        start=end
    return result


def spearman(xs,ys):
    if len(xs)<3 or len(set(xs))<2 or len(set(ys))<2:return None
    rx,ry=ranks(xs),ranks(ys);center=mp.mpf(len(xs)+1)/2
    return mp.fsum((x-center)*(y-center) for x,y in zip(rx,ry))/mp.sqrt(mp.fsum((x-center)**2 for x in rx)*mp.fsum((y-center)**2 for y in ry))


def precision_real(manifest,stats,series):
    initialize();candidates={}
    for p in manifest['samples']:
        done=json.loads((OUT/'batches'/f"sample_{p['sample_id']:03d}"/'done.json').read_text())
        for j,rows in done['validation_candidates'].items():
            candidates.setdefault(j,[])
            candidates[j]=(candidates[j]+rows)[:10]
    checks=[]
    for j,rows in sorted(candidates.items(),key=lambda item:int(item[0])):
        for source in rows:
            x=float(np.array(source['float32_bits'],dtype=np.uint32).view(np.float32))
            assert x.hex()==source['x_hex']
            low=error(x,80);high=error(x,160);native=native_one(x)
            rel=abs(low-high)/high if high else abs(low)
            nr=abs(native-high)/high if high else abs(native)
            assert rel<=mp.mpf('1e-20') and nr<=mp.mpf('1e-20'),(j,x,rel,nr)
            checks.append({'interval':int(j),**source,'error_80':decimal(low),
                           'error_160':decimal(high,165),'native_error':decimal(native,105),
                           'relative_difference':decimal(rel),'native_relative_difference':decimal(nr),'passed':True})
    assert set(map(int,candidates))=={j for j,s in enumerate(stats['pooled']) if s['n']}
    # Adversarial float32 values test exact binary conversion and boundaries.
    boundary=[]
    for x in [np.nextafter(np.float32(0),np.float32(1)),np.nextafter(np.float32(0),np.float32(-1)),
              np.float32(1e-10),np.float32(-1e-10),np.nextafter(np.float32(.25),np.float32(0)),
              np.nextafter(np.float32(-.25),np.float32(0)),np.float32(-64),np.float32(64)]:
        high=error(float(x),160);native=native_one(x)
        rel=abs(native-high)/high if high else abs(native)
        assert rel<=mp.mpf('1e-20'),(x,rel)
        boundary.append({'x_hex':float(x).hex(),'native_relative_difference':decimal(rel),'passed':True})
    checks_json={
        'requested_error_dps':80,'reference_dps':160,'native_precision_bits':384,
        'native_minimum_decimal_digits':115,'saved_significant_digits':100,
        'algorithm':'mpmath erf/erfc reference; GMP 384-bit evaluation of a certified Taylor expansion of the exact cubic Hermite residual divided by the endpoint factor; no integer quantization or input subsampling',
        'integration':{'method':'mpmath Gauss-Legendre','maxdegree':9,'split_at':['-sqrt(2)','sqrt(2)'],
                       'scaling':'divide integrand by midpoint normal density, restore afterward',
                       'estimated_relative_quadrature_error_required':'1e-60','cross_precision_relative_tolerance':'1e-20'},
        'adjustments':[{'reason':'Direct mpmath erfc at every occurrence would dominate runtime',
                        'action':'Evaluate an analytically identical residual through a certified convergent series, at 384-bit precision; retain mpmath 80/160-digit checks and save every interval tail bound.'},
                       {'reason':'Pilot code review found double coordinate subtraction could lose input bits near zero',
                        'action':'Convert exact float32 to GMP before subtraction; rebuild and recompute pilot. Superseded pilot outputs preserved in diagnostics/.'}],
        'curvature':json.loads((OUT/'curvature_checks.json').read_text()),
        'endpoints_and_midpoints':json.loads((OUT/'reference_checks.json').read_text()),
        'real_inputs':checks,'adversarial_float32':boundary,
        'series_certificates':[{k:v for k,v in s.items() if k!='coefficients'} for s in series],
        'all_passed':True,
    }
    save(OUT/'precision_checks.json',checks_json)
    return checks_json


def main():
    mp.mp.dps=110
    manifest=json.loads((OUT/'manifest.json').read_text());assert len(manifest['collection'])==100
    curvature=read_csv(OUT/'interval_curvature.csv');assert len(curvature)==512
    curvature_checks=json.loads((OUT/'curvature_checks.json').read_text())
    series=json.loads((OUT/'series.json').read_text())
    k=[mp.mpf(r['interval_mean_curvature']) for r in curvature]
    kb=[2*abs(mp.mpf(c['value_80'])-mp.mpf(c['value_160']))+abs(k[j])*mp.mpf('1e-78') for j,c in enumerate(curvature_checks)]
    eb=[]
    for j in range(512):
        s=series[min(j,511-j)]
        # Conservative guard covers series truncation and arithmetic roundoff,
        # including up to the full 422 million additions, with >10 spare digits.
        qnorm=mp.fsum(abs(mp.mpf(v))*mp.mpf('.5')**i for i,v in enumerate(s['coefficients']))
        eb.append((mp.mpf(s['quotient_absolute_tail_bound'])+qnorm*mp.mpf('1e-95'))/16)
    stats={str(layer):[new_stat() for _ in range(512)] for layer in range(12)}
    stats['pooled']=[new_stat() for _ in range(512)]
    coverage={str(layer):{'total':0,'inside':0,'below':0,'above':0,'direct_sum':mp.mpf(0)} for layer in range(12)}
    for p in manifest['samples']:
        base=OUT/'batches'/f"sample_{p['sample_id']:03d}"
        done=json.loads((base/'done.json').read_text())
        assert done['evaluator_sha256']==sha(Path(__file__).with_name('evaluate.dylib'))
        for layer in range(12):
            key=str(layer);rows=read_csv(base/f'layer_{layer:02d}.csv');assert len(rows)==512
            meta=json.loads((base/f'layer_{layer:02d}.csv.json').read_text())
            cov=coverage[key];cov['total']+=p['effective_length']*3072
            cov['below']+=meta['below'];cov['above']+=meta['above'];cov['direct_sum']+=mp.mpf(meta['direct_sum_abs_error'])
            for j,r in enumerate(rows):
                assert int(r['interval'])==j
                n=int(r['count']);cov['inside']+=n
                if not n:continue
                for target in [stats[key][j],stats['pooled'][j]]:
                    target['n']+=n;target['sum']+=mp.mpf(r['sum_abs_error'])
                    target['max']=max(target['max'],mp.mpf(r['max_abs_error']))
                    target['position']+=mp.mpf(r['sum_position'])
                    target['samples'].add(p['sample_id']);target['articles'].add(p['article']['id'])
    records={}
    for layer,items in stats.items():
        records[layer]=[]
        for j,s in enumerate(items):
            n=s['n'];s['mae']=s['sum']/n if n else None
            records[layer].append({'layer':layer,**curvature[j], 'count':n,
                                   'paragraph_count':len(s['samples']),'article_count':len(s['articles']),
                                   'sum_abs_error':decimal(s['sum'],100) if n else '',
                                   'mae':decimal(s['mae'],100) if n else '',
                                   'max_abs_error':decimal(s['max'],100) if n else '',
                                   'mean_t2_one_minus_t2':decimal(s['position']/n,100) if n else '',
                                   'primary_eligible':n>=100 and len(s['samples'])>=10,
                                   'mae_numerical_absolute_guard':decimal(eb[j],100) if n else ''})
        # Grouped and direct high precision sums are independent accumulation orders.
        total=mp.fsum(s['sum'] for s in items)
        direct=mp.fsum(c['direct_sum'] for c in coverage.values()) if layer=='pooled' else coverage[layer]['direct_sum']
        assert abs(total-direct)<=abs(total)*mp.mpf('1e-90')
        n=sum(s['n'] for s in items)
        if layer!='pooled':
            c=coverage[layer];assert c['inside']==n and c['total']==n+c['below']+c['above']
            c['direct_sum']=decimal(direct,100)
        else:
            # Use saved strings after per-layer serialization.
            pass
    write_csv(OUT/'interval_stats.csv',[r for layer in range(12) for r in records[str(layer)]])
    write_csv(OUT/'pooled_interval_stats.csv',records['pooled'])
    print('aggregation passed',flush=True)
    checks=precision_real(manifest,stats,series)
    print('precision checks passed',flush=True)
    correlations=[];counterexamples=[];unresolved=0
    for layer,items in stats.items():
        for side in ['all','negative','nonnegative']:
            side_ids=[j for j in range(512) if side=='all' or (side=='negative' and j<256) or (side=='nonnegative' and j>=256)]
            for threshold in ['primary','all_nonempty']:
                ids=[j for j in side_ids if items[j]['n'] and (threshold=='all_nonempty' or (items[j]['n']>=100 and len(items[j]['samples'])>=10))]
                stable=True;reasons=[]
                for values,bounds,name in [(k,kb,'curvature'),([s['mae'] for s in items],eb,'mae')]:
                    ordered=sorted(ids,key=lambda j:values[j])
                    for a,b in zip(ordered,ordered[1:]):
                        if values[a]==values[b]==0:continue
                        if values[b]-values[a]<=bounds[a]+bounds[b]:
                            stable=False;reasons.append(f'{name}:{a},{b}')
                rho=spearman([k[j] for j in ids],[items[j]['mae'] for j in ids]) if stable else None
                total=sum(s['n'] for s in items);side_total=sum(items[j]['n'] for j in side_ids)
                included=sum(items[j]['n'] for j in ids)
                decreases=ties=kties=0
                if stable:
                    ordered=sorted(ids,key=lambda j:k[j])
                    for a,b in zip(ordered,ordered[1:]):
                        if k[a]==k[b]:kties+=1;continue
                        ma,mb=items[a]['mae'],items[b]['mae']
                        if mb<=ma:
                            kind='mae_tie' if ma==mb else 'counterexample'
                            if ma==mb:ties+=1
                            else:decreases+=1
                            counterexamples.append({'layer':layer,'side':side,'threshold':threshold,'kind':kind,
                                'lower_curvature_interval':a,'higher_curvature_interval':b,
                                'lower_K':decimal(k[a]),'higher_K':decimal(k[b]),
                                'mae_at_lower_K':decimal(ma,100),'mae_at_higher_K':decimal(mb,100)})
                else:unresolved+=1
                correlations.append({'layer':layer,'side':side,'threshold':threshold,'included_intervals':len(ids),
                    'included_inputs':included,'input_coverage_fraction':decimal(mp.mpf(included)/total) if total else '',
                    'side_input_coverage_fraction':decimal(mp.mpf(included)/side_total) if side_total else '',
                    'spearman':decimal(rho,40) if rho is not None else '',
                    'status':'unresolved' if not stable else ('ok' if rho is not None else 'not_computable'),
                    'reason':';'.join(reasons) if not stable else ('fewer than 3 intervals or constant ranks' if rho is None else ''),
                    'adjacent_counterexamples':decreases,'adjacent_mae_ties':ties,'adjacent_curvature_ties':kties})
    write_csv(OUT/'correlations.csv',correlations)
    if counterexamples:write_csv(OUT/'counterexamples.csv',counterexamples)
    for key,items in stats.items():
        if key not in coverage:coverage[key]={'total':sum(c['total'] for c in coverage.values()),'inside':sum(s['n'] for s in items),
                                            'below':sum(c['below'] for c in coverage.values()),'above':sum(c['above'] for c in coverage.values())}
        coverage[key].update({'empty_intervals':sum(s['n']==0 for s in items),
                             'sparse_nonempty_intervals':sum(bool(s['n']) and (s['n']<100 or len(s['samples'])<10) for s in items),
                             'primary_intervals':sum(s['n']>=100 and len(s['samples'])>=10 for s in items),
                             'weighted_mae':decimal(mp.fsum(s['sum'] for s in items)/sum(s['n'] for s in items),100)})
    assert coverage['pooled']['total']==sum(p['effective_length']*3072*12 for p in manifest['samples'])
    coverage['checks']={'all_inputs_accounted_for':True,'independent_numpy_bin_counts_match':True,
                        'direct_vs_grouped_relative_tolerance':'1e-90','paragraph_article_unions':True,
                        'curvature_identical_across_layers':True,'unresolved_analyses':unresolved}
    save(OUT/'coverage.json',coverage)
    conversions=plot(records,correlations)
    save(OUT/'plot_conversions.json',conversions)
    report(manifest,coverage,correlations,counterexamples,checks,conversions)
    manifest['analysis_status']='complete'
    manifest['numerical_evaluation']={'reference':'mpmath 80/160 dps','full_input_backend':'GMP 384-bit certified series',
        'gmp_version':'6.3.0','series_certificates':'series.json','source_sha256':{p.name:sha(p) for p in Path(__file__).parent.iterdir() if p.suffix in ['.py','.cpp']},
        'native_binary_sha256':sha(Path(__file__).with_name('evaluate.dylib')),'precision_checks':'precision_checks.json'}
    manifest['status']='complete';save(OUT/'manifest.json',manifest)
    print('report and figures complete',flush=True)


def plot(records,correlations):
    conversions={'positive_to_zero_underflows':[],'zero_values':[],
                 'method':'Audit direct decimal-to-float64 underflow; plot positive K and MAE via high precision log10 before float conversion, so even underflowing original values remain visible. Tick labels show powers of ten. No epsilon; statistics untouched.'}
    def convert(value,layer,j,field):
        if value=='':return np.nan
        high=mp.mpf(value);low=float(high)
        if high>0 and low==0:
            conversions['positive_to_zero_underflows'].append({'layer':layer,'interval':j,'field':field,'value':value})
        if high==0:conversions['zero_values'].append({'layer':layer,'interval':j,'field':field})
        if field in ['interval_mean_curvature','mae']:
            return float(mp.log10(high)) if high>0 else np.nan
        return low
    parsed={layer:{field:np.array([convert(r[field],layer,j,field) for j,r in enumerate(rows)]) for field in ['interval_mean_curvature','mae','count']} for layer,rows in records.items()}
    x=np.arange(512)*.25-64+.125
    for view in ['full','center']:
        lim=(-64,64) if view=='full' else (-4,4)
        mask=(x>=lim[0])&(x<=lim[1])
        # A pooled overview plus all 12 layers; each has three aligned panels.
        for layer in records:
            fig,axes=plt.subplots(3,1,figsize=(12,8),sharex=True,layout='constrained')
            for ax,field,label,color in zip(axes,['interval_mean_curvature','mae','count'],['Mean curvature K','Mean absolute error','Input count'],['#345e99','#cf5b32','#338377']):
                y=parsed[layer][field];positive=np.isfinite(y) if field!='count' else y>0
                display=y.copy();display[~mask|~positive]=np.nan
                ax.plot(x,display,'.-',lw=.9,ms=2,color=color)
                if field=='count':ax.set_yscale('log')
                else:
                    ax.yaxis.set_major_formatter(FuncFormatter(lambda v,pos:f'$10^{{{v:g}}}$'))
                    ax.yaxis.set_major_locator(MaxNLocator(nbins=5,integer=True))
                ax.set_ylabel(label);ax.grid(alpha=.2)
                zeros=mask&np.array([r[field]!='' and mp.mpf(r[field])==0 for r in records[layer]])
                if zeros.any():
                    ax.scatter(x[zeros],np.full(zeros.sum(),.03),marker='x',s=10,transform=ax.get_xaxis_transform(),color='gray',label='zero (baseline marker)')
                    ax.legend(fontsize=8,loc='upper right')
            axes[-1].set_xlabel('GELU input interval midpoint x');axes[-1].set_xlim(lim)
            fig.suptitle(f'GPT-2 layer {layer} | h = 0.25 | {view} view')
            fig.savefig(OUT/f'figure1_layer_{layer}_{view}.png',dpi=150);plt.close(fig)
        fig,axes=plt.subplots(3,4,figsize=(16,11),layout='constrained')
        for layer,ax in enumerate(axes.flat):
            d=parsed[str(layer)];valid=mask&np.isfinite(d['mae'])&np.isfinite(d['interval_mean_curvature'])
            for sign,color in [(x<0,'#345e99'),(x>=0,'#cf5b32')]:
                take=valid&sign
                sizes=8+50*np.sqrt(d['count'][take]/max(d['count'].max(),1))
                ax.scatter(d['interval_mean_curvature'][take],d['mae'][take],s=sizes,alpha=.65,color=color)
            for axis in [ax.xaxis,ax.yaxis]:
                axis.set_major_formatter(FuncFormatter(lambda v,pos:f'$10^{{{v:g}}}$'))
                axis.set_major_locator(MaxNLocator(nbins=4,integer=True))
            ax.grid(alpha=.15);ax.set_title(f'Layer {layer}')
            ax.set_xlabel('Mean curvature K');ax.set_ylabel('MAE')
        fig.suptitle(f'Fixed curvature vs observed MAE | {view}: x in {lim} | blue: negative, orange: nonnegative | size: count')
        fig.savefig(OUT/f'figure2_scatter_{view}.png',dpi=150);plt.close(fig)
    return conversions


def report(manifest,coverage,correlations,counterexamples,checks,conversions):
    primary=[r for r in correlations if r['side']=='all' and r['threshold']=='primary']
    pooled=next(r for r in primary if r['layer']=='pooled')
    positive=sum(bool(r['spearman']) and mp.mpf(r['spearman'])>0 for r in primary if r['layer']!='pooled')
    lines=['# 固定區間平均曲率與 Hermite 局部 MAE：實驗結果','',
        f'完成日期：2026-09-09。固定 h = 0.25，範圍 [-64,64]，原始 GPT-2 全部 12 層。', '',
        f'主要門檻下，{positive}/12 層呈正向 Spearman correlation（等級相關，排名是否同向變動）；合併係數為 {float(pooled["spearman"]):.6f}。'
        f'合併結果存在 {pooled["adjacent_counterexamples"]} 組相鄰曲率排名反例，因此正向整體趨勢不代表嚴格單調，也不能解釋為曲率造成誤差。','',
        '## 資料與範圍','',
        f'- 固定抽取 100 段，共 {len(set(p["article"]["id"] for p in manifest["samples"]))} 篇文章、{sum(p["effective_length"] for p in manifest["samples"]):,} 個有效文字位置。',
        f'- 完整收集 {coverage["pooled"]["total"]:,} 個 float32 輸入；表內 {coverage["pooled"]["inside"]:,} 個，低於表範圍 {coverage["pooled"]["below"]:,} 個，高於表範圍 {coverage["pooled"]["above"]:,} 個。',
        '- 每段依原始行號排序，保存文字、文章、標題、token ID、原始陣列與檔案指紋。模型保留 gelu_new（原本的 tanh GELU），未替換。',
        '- MAE 是實際輸入的平均絕對誤差；K 是依區間寬度均勻積分的 erf GELU 曲率。K 不依賴輸入，空格仍保留 K。',
        '- 每格至少 100 個輸入且涵蓋至少 10 段文字，才納入主要分析。另報告全部非空格與正負側結果。', '',
        '## 逐層主要結果','',
        '| 層 | 納入格數 | 輸入涵蓋比例 | Spearman | 相鄰排名反例 |','|---|---:|---:|---:|---:|']
    for r in primary:
        lines.append(f'| {r["layer"]} | {r["included_intervals"]} | {float(r["input_coverage_fraction"]):.4%} | {float(r["spearman"]):.6f} | {r["adjacent_counterexamples"]} |')
    lines+=['','## 正負側與敏感度','', '| 層 | 負側主要 | 非負側主要 | 全部非空格 |','|---|---:|---:|---:|']
    for layer in [str(i) for i in range(12)]+['pooled']:
        def value(side,threshold):
            r=next(r for r in correlations if r['layer']==layer and r['side']==side and r['threshold']==threshold)
            return f'{float(r["spearman"]):.6f} (n={r["included_intervals"]})' if r['spearman'] else r['status']
        lines.append(f'| {layer} | {value("negative","primary")} | {value("nonnegative","primary")} | {value("all","all_nonempty")} |')
    lines+=['','## 反例','', '以下列出合併主要分析中的反例；完整逐層與各門檻清單見 `counterexamples.csv`。', '',
            '| 曲率較低的格子 | 曲率較高的格子 | K 的變化 | MAE 的變化 |','|---|---|---|---|']
    for r in [r for r in counterexamples if r['layer']=='pooled' and r['side']=='all' and r['threshold']=='primary' and r['kind']=='counterexample']:
        a,b=r['lower_curvature_interval'],r['higher_curvature_interval']
        lines.append(f'| [{-64+a*.25:g}, {-64+(a+1)*.25:g}) | [{-64+b*.25:g}, {-64+(b+1)*.25:g}) | {float(r["lower_K"]):.5g} → {float(r["higher_K"]):.5g} | {float(r["mae_at_lower_K"]):.5g} → {float(r["mae_at_higher_K"]):.5g} |')
    lines+=['','## 數值方法與驗收','',
        '- 512 格 K 以 mpmath 80 位積分，全部以 160 位重算；在 ±sqrt(2) 分段，並依中點常態密度縮放尾端積分。全部 K > 0。',
        '- 計算成本調整：完整輸入使用 GMP 384-bit（至少 115 位十進位有效精度）計算 Hermite 誤差的收斂級數；係數以 mpmath 160 位產生。這是原公式的高精度數值求值方式，沒有整數量化，也沒有重新抽樣。',
        '- 級數先解析消去可精確重現的線性與三次項，再抽出端點因子；每格保存 Cauchy 尾項界。正側誤差使用 f(x)=x+f(-x) 消去線性項；曲率仍分正負側獨立計算。',
        f'- 所有端點與中點、四個端點值／斜率條件、{len(checks["real_inputs"])} 個固定真實輸入，以及極小 float32 與邊界測試均通過；誤差的 80/160 位重算及原公式對加速計算的相對差均 ≤ 1e-20。',
        '- 每段每層以獨立 NumPy 計數核對分格；每個輸入恰好計入一格或表外。逐格加總與直接逐值加總在相對差 1e-90 內一致。',
        '- 合併 MAE 使用總誤差除以總數；段數、文章數跨層取聯集。空格的 MAE、最大誤差與位置平均保持缺值。',
        f'- 排名直接比較高精度數字，並檢查相鄰數值差距超過數值不確定範圍；未解析分析數：{coverage["checks"]["unresolved_analyses"]}。同值使用平均名次；不計算顯著性。',
        f'- 直接轉為 float64 會造成 {len(conversions["positive_to_zero_underflows"])} 個正值欄位下溢（包含各層引用同一 K），已完整記錄。圖表先以高精度取 log10 再轉換，刻度以 10 的冪次呈現，連最小尾端值也可見；CSV 原值保持完整。零值以獨立基線符號標示。', '',
        '## 圖表','', '三圖面以相同 x 軸對齊固定曲率、MAE 與數量；逐層版本亦已輸出。散點大小代表輸入數量。','',
        '![合併中心圖](figure1_layer_pooled_center.png)','', '![合併全範圍圖](figure1_layer_pooled_full.png)','',
        '![逐層中心散點](figure2_scatter_center.png)','', '![逐層全範圍散點](figure2_scatter_full.png)','',
        '## 限制','',
        '三次 Hermite 誤差同時受四階導數與區間內位置影響。正向相關可能受共同的尾端衰減主導，不能把 K 當作誤差的單一決定因素。各層的實際輸入分布不同，因此 K 完全相同時，MAE 仍可不同。', '',
        '同一文章可能有多段文字，本次僅做描述性比較，不把數億個數值視為彼此獨立的統計樣本。不包含 GPT-2 accuracy（預測準確率）的測量，也不推論模型預測表現變化。','',
        '## 重跑與檔案','',
        '重跑指令、依賴及續跑說明見原始碼目錄的 `README.md`。`manifest.json` 提供資料、模型與程式指紋；`precision_checks.json` 提供逐項數值證據；`coverage.json` 提供總數與覆蓋檢查。','']
    (OUT/'report.md').write_text('\n'.join(lines))


if __name__=='__main__':main()
