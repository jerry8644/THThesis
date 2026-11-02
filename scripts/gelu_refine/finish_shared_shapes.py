"""Report error/storage/arithmetic and stage the synchronized GELU overview."""
import argparse,csv,json,shutil,subprocess,sys
from pathlib import Path
import mpmath as mp
import numpy as np
import run as runner
import polynomial_gelu as pg
from run_shared_shapes import IDS,PARENT,load_coeff,Approx,library


class Count:
    """Instrument the documented scalar schedules; not compiler instructions."""
    mul=add=0
    def __init__(self,v):self.v=float(v)
    def __add__(self,b):Count.add+=1;return Count(self.v+(b.v if isinstance(b,Count) else b))
    __radd__=__add__
    def __sub__(self,b):Count.add+=1;return Count(self.v-(b.v if isinstance(b,Count) else b))
    def __rsub__(self,b):Count.add+=1;return Count(b-self.v)
    def __mul__(self,b):Count.mul+=1;return Count(self.v*(b.v if isinstance(b,Count) else b))
    __rmul__=__mul__


def horner(c,t):
    y=c[-1]
    for a in c[-2::-1]:y=y*t+a
    return y


def schedule(base,shapes,mixing,t,endpoint=False):
    if endpoint:
        ya,yb,ma,mb=base;u=1-t;tt=t*t;uu=u*u;z=2*t
        h00=uu*(1+z);h10=t*uu;h01=tt*(3-z);h11=tt*u
        H=h00*ya+h10*ma+h01*yb-h11*mb
    else:H=horner(base,t)
    if not shapes:return H
    if not endpoint:u=1-t;tt=t*t;uu=u*u
    w=tt*uu;z=None
    for shape,alpha in zip(shapes,mixing):
        v=alpha*horner(shape,t);z=v if z is None else z+v
    return H+w*z


def costs():
    result=[]
    for rank in [0,1,2,3,4,8]:
        row=dict(id='U1' if rank==0 else ('RM08' if rank==8 else f'SS0{rank}'),rank=rank)
        for endpoint in [False,True]:
            Count.mul=Count.add=0
            if rank==8:horner([Count(1)]*9,Count(.3))
            else:schedule([Count(1)]*4,[[Count(1)]*5 for _ in range(rank)],[Count(1)]*rank,Count(.3),endpoint)
            prefix='endpoint' if endpoint else 'compiled'
            row[prefix+'_multiplications']=Count.mul;row[prefix+'_additions']=Count.add
            row[prefix+'_stored_numbers']=61 if rank==8 else (26 if endpoint else 31)+11*rank
        if rank<8:
            assert row['compiled_multiplications']==(3 if rank==0 else 7+5*rank)
            assert row['compiled_additions']==(3 if rank==0 else 4+5*rank)
            assert row['endpoint_multiplications']==(11 if rank==0 else 13+5*rank)
            assert row['endpoint_additions']==6+5*rank
        result.append(row)
    return result


def stored_rounding_bound(exp):
    """Uniform coefficient perturbation bound; evaluate no floating operations."""
    c=load_coeff(exp);rows=[r for r in json.loads((exp/'integration_validation.json').read_text()) if r['condition']=='refined'];bounds=[]
    with mp.workdps(110):
        for row in rows:
            left=row['left'];j=left+64;idx=left+2
            ideal=list(map(mp.mpf,row['positive_residual_coefficients']))
            if left<0:ideal=pg.reflect(ideal)
            if int(c['mode'].item())==8:actual=[mp.mpf(float(v)) for v in c['polynomial'][idx]]
            else:
                v=c['values'];s=c['cell_slopes'].reshape(-1,2)
                ya,yb,ma,mb=map(lambda x:mp.mpf(float(x)),[v[j],v[j+1],s[j,0],s[j,1]])
                actual=[ya,ma,-3*ya+3*yb-2*ma-mb,2*ya-2*yb+ma+mb]+[mp.mpf(0)]*5
                for d in range(5):
                    q=mp.fsum(mp.mpf(float(c['shape'][k,d]))*mp.mpf(float(c['mixing'][idx,k])) for k in range(int(c['mode'].item())))
                    actual[d+2]+=q;actual[d+3]-=2*q;actual[d+4]+=q
            bound=mp.fsum(abs(a-b) for a,b in zip(actual,ideal));bounds.append(dict(left=left,uniform_perturbation_bound=mp.nstr(bound,50)))
    return dict(max_uniform_perturbation_bound=max(float(r['uniform_perturbation_bound']) for r in bounds),cells=bounds,
                includes_arithmetic_roundoff=False,definition='sum of absolute coefficient differences bounds perturbation for 0<=t<=1')


def export_layouts(out):
    """Minimal six-cell tables, without analysis copies or full-domain arrays."""
    directory=out/'lookup_tables';directory.mkdir(exist_ok=True);counts=[]
    for ID in ['U1']+IDS:
        c=load_coeff(out/('SS01' if ID=='U1' else ID));rank=0 if ID=='U1' else int(c['mode'].item())
        for representation in ['endpoint','compiled']:
            data=dict(nodes=c['nodes'][62:69])
            if rank==8:data['polynomial']=c['polynomial']
            else:
                v=c['values'][62:69];s=c['cell_slopes'].reshape(-1,2)[62:68]
                if representation=='endpoint':data.update(values=v,slopes=s)
                else:
                    with mp.workdps(100):
                        base=[]
                        for j in range(6):
                            ya,yb,ma,mb=map(lambda x:mp.mpf(float(x)),[v[j],v[j+1],s[j,0],s[j,1]])
                            base.append([float(y) for y in [ya,ma,-3*ya+3*yb-2*ma-mb,2*ya-2*yb+ma+mb]])
                    data['hermite_polynomial']=np.array(base)
                if rank:data.update(shape=c['shape'],mixing=c['mixing'])
            path=directory/f'{ID}_{representation}.npz';np.savez(path,**data)
            expected=next(r for r in costs() if r['id']==ID)[representation+'_stored_numbers']
            count=sum(a.size for a in data.values());assert count==expected
            counts.append(dict(id=ID,representation=representation,values=count,payload_bytes=sum(a.nbytes for a in data.values()),
                               file=str(path.relative_to(out)),sha256=runner.sha(path)))
    runner.save(out/'lookup_table_validation.json',dict(passed=True,tables=counts,
                excludes='NPZ archive headers; report counts numeric payload only',
                compiled_cubic_rounding='Offline conversion of stored endpoint data adds binary64 coefficient rounding; model uses the endpoint layout'))


def joins(out):
    results={}
    with mp.workdps(100):
        import remez_cubic as rc
        for ID in IDS:
            rows=[r for r in json.loads((out/ID/'integration_validation.json').read_text()) if r['condition']=='refined']
            coeff={r['left']:list(map(mp.mpf,r['positive_residual_coefficients'])) for r in rows}
            def value(left,x):
                a=left if left>=0 else -left-1
                c=coeff.get(left,rc.hermite(a))
                return pg.poly(c,abs(mp.mpf(x))-a)
            entries=[dict(x=x,right_minus_left=mp.nstr(value(x,x)-value(x-1,x),70)) for x in range(-2,5)]
            results[ID]=dict(joins=entries,max_absolute_jump=max(abs(float(v['right_minus_left'])) for v in entries),
                            definition='Ideal real polynomial; outer sides at -2 and 4 use unchanged U1; shared-shape zeros may leave only high-precision arithmetic residue')
    runner.save(out/'join_validation.json',results)
    return results


def report(out):
    cs=costs();rows=[];percell=[];baseline=None;bounds={}
    export_layouts(out);join_data=joins(out)
    for ID in IDS:
        exp=out/ID;assert json.loads((exp/'audit_validation.json').read_text())['passed']
        numeric=json.loads((exp/'integration_validation.json').read_text());metrics=json.loads((exp/'results.json').read_text())
        for cond,name in [('original','U1'),('refined',ID)]:
            cells=[r for r in numeric if r['condition']==cond]
            if name=='U1' and baseline is not None:continue
            with mp.workdps(90):
                maximum=float(max(mp.mpf(r['max_absolute_error']) for r in cells));mae=float(mp.fsum(mp.mpf(r['uniform_interval_mae']) for r in cells)/6)
            cost=next(r for r in cs if r['id']==name)
            metric=metrics[1 if name=='U1' else 2]
            row=dict(id=name,max_absolute_error=maximum,mean_absolute_error=mae,**{k:v for k,v in cost.items() if k!='id'},
                     ppl=metric['ppl'],delta_ppl_pct=metric['delta_ppl_pct'],matching_paragraphs=metric['matching_paragraphs'])
            if name=='U1':baseline=row
            row.update(max_error_factor=baseline['max_absolute_error']/maximum,max_error_reduction_pct=100*(1-maximum/baseline['max_absolute_error']),
                       mean_error_factor=baseline['mean_absolute_error']/mae,mean_error_reduction_pct=100*(1-mae/baseline['mean_absolute_error']))
            if name!='U1':
                sample=json.loads((exp/'kernel_validation.json').read_text())['float32_dense']
                row.update(float32_sampled_max=sample['max_absolute_error'],float32_sampled_mae=sample['mean_absolute_error'])
                bounds[ID]=stored_rounding_bound(exp)
            else:
                import torch
                from scipy.special import ndtr
                c=load_coeff(exp);c['mode']=np.array(0);xx=np.linspace(-2,4,240007).astype(np.float32)
                actual=Approx(c,library(exp))(torch.from_numpy(xx)).numpy();exact=(xx.astype(float)*ndtr(xx.astype(float))).astype(np.float32)
                err=abs(actual.astype(float)-exact.astype(float));row.update(float32_sampled_max=float(err.max()),float32_sampled_mae=float(err.mean()))
            rows.append(row)
            for r in cells:percell.append(dict(id=name,left=r['left'],right=r['right'],max_absolute_error=r['max_absolute_error'],mean_absolute_error=r['uniform_interval_mae']))
    runner.save(out/'storage_rounding_bounds.json',bounds)
    runner.save(out/'cost_validation.json',dict(passed=True,rows=cs,method='operator-counted explicit scalar schedules',
                included='all scalar additions/subtractions/multiplications, including constant multiplications',
                excluded='interval selection, coordinate t=x-left, max(x,0), final residual+linear addition, table selection, range checks, fixed-point rescaling',
                node_storage='7 explicit boundary numbers; implicit uniform indexing can remove these 7 for every row',
                compiled='6 separate cubic coefficient vectors plus rank shared P4 vectors and per-cell mixing, or 6 degree-eight vectors',
                endpoint='7 residual values plus 12 one-sided residual slopes; original U1 lookup format',
                no_symmetry_compression=True,not_zkp_constraint_or_time_measurement=True))
    runner.save(out/'comparison_summary.json',dict(rows=rows,scope=[-2,4],six_cells_fixed=True,all_candidates_degree=8,
                continuous_ideal_error=True,stored_binary64_perturbation_bounds=bounds,training_points_per_cell=1001,
                independent_dense_points=240007,model_tuning=False,independent_model_data=False,zkp_measured=False))
    runner.save(out/'search_results.json',rows[1:])
    for name,data in [('comparison.csv',rows),('per_cell_comparison.csv',percell)]:
        with (out/name).open('w') as f:
            w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
    labels={'U1':'原 U1','SS01':'1 個形狀','SS02':'2 個形狀','SS03':'3 個形狀','SS04':'4 個形狀','RM08':'八次 Remez'}
    lines=['# U1 固定 [-2,4] 六格：共用形狀與八次 Remez','',
           '只修改 [-2,4] 的六個長度 1 區間。完整表仍為 [-64,64] 的 128 格；範圍外沿用原 U1。所有係數在模型評分前固定，沒有用 PPL 選係數。',
           '', '## 曲線誤差：連續區間，不只抽樣', '',
           '| 方法 | 最大絕對誤差 | 最大誤差縮小倍數 | 降低幅度 | 均勻平均絕對誤差 |',
           '|---|---:|---:|---:|---:|']
    for r in rows:lines.append(f'| {labels[r["id"]]} | {r["max_absolute_error"]:.10g} | {r["max_error_factor"]:.3f} | {r["max_error_reduction_pct"]:.8f}% | {r["mean_absolute_error"]:.10g} |')
    lines+=['','共用形狀沿用先前方法②：每格 H_j(t)+t²(1−t)²Σ α_jk P_k(t)，P_k 為四次多項式，總次數不超過八次。先用每格 1001 點形成 6×1001 的誤差矩陣，再做 SVD（奇異值分解,把多條誤差曲線拆成可共用的形狀），將前四個形狀用帶 t²(1−t)² 的四次 Chebyshev 基底擬合，四種組別截取同一組形狀的前 1～4 個。形狀與權重以 float64 保存。',
             '', '研究依據：[Eckart–Young (1936)](https://doi.org/10.1007/BF02288367) 的最佳低秩近似。其最優性只對抽樣矩陣的平方誤差成立；不保證連續最大誤差、後續多項式擬合或這整套方法為全域最佳。本輪 1→4 個形狀的實測誤差有下降，不能推成所有問題都必然如此。',
             '', '八次 Remez 使用 [Pachón & Trefethen (2009)](https://people.maths.ox.ac.uk/trefethen/publication/PDF/2009_132.pdf) 的等高誤差與交換方法，逐格直接求最佳八次 residual（剩餘項,把正側線性 x 扣掉後的部分）。等同對原 H 加一個八次補償後合併。每格核對十個正負交替極值和上下界差；最差相對差小於 1e-35。',
             '', f'**限制不同：**共用形狀保留原端點值與斜率；Remez 不保留這些條件。本輪 Remez 最大接縫跳動為 {join_data["RM08"]["max_absolute_jump"]:.12g}，已包含 -2、4 與未修改 U1 的接縫。兩者同為八次、同為六格，但可選的函數空間不同。',
             '', '連續誤差以 110 位計算、140 位重核；由 GELU 九階導數的全部實根往下隔離各階誤差根，檢查端點及全部極值，並將誤差依零點切段積分，與獨立數值積分核對。三次 baseline 使用四階導數。這是高精度數值驗證，並非區間算術的嚴格機器證明。',
             '', '## 儲存與單次運算：兩種一致的表示方式', '',
             '以下只算六格，不用整份實驗檔案大小當成 lookup 表成本。主表採每格預存多項式係數，使用 Horner（逐層乘加,不用分別算每個次方）求值；共用形狀保持共用，不預先展成每格八次。所有方法均含 7 個邊界數值，不利用對稱壓縮。', '',
             '| 方法 | 儲存數值 | float64 位元組 | 乘法 | 加減法 |', '|---|---:|---:|---:|---:|']
    for r in rows:lines.append(f'| {labels[r["id"]]} | {r["compiled_stored_numbers"]} | {8*r["compiled_stored_numbers"]} | {r["compiled_multiplications"]} | {r["compiled_additions"]} |')
    lines+=['', '計算方式：U1 為 7+6×4=31 個數值；r 個共用形狀為 31+6r+5r=31+11r；Remez 為 7+6×9=61。共用形狀的乘法數 7+5r，加減法數 4+5r；已包含 t²(1−t)²、權重與加回 Hermite。表中把常數乘法也算一次。',
             '', '若維持你目前以「端點值＋斜率」儲存原 Hermite 的格式，基底需 7 邊界＋7 值＋12 單側斜率＝26 個數值；以下採可重用 t²、(1−t)² 的運算排列。', '',
             '| 方法 | 儲存數值 | 乘法 | 加減法 |', '|---|---:|---:|---:|']
    for r in rows:lines.append(f'| {labels[r["id"]]} | {r["endpoint_stored_numbers"]} | {r["endpoint_multiplications"]} | {r["endpoint_additions"]} |')
    lines+=['','先前「三個形狀共 59 個數值」是此端點格式；不能把 59 個數值與另一種預存四係數、只需三次乘法的 Hermite 算法混為同一成本。',
             '', '兩表共同省略選格、t=x−左端點、正側線性項及其加回、lookup 約束與定點縮放；固定 interval=1，不需變數除法。邊界若由固定等距索引生成，每列可同減 7 個數值。以上為以程式計數核對的標量運算安排，不是 CPU 指令數或 zkp 實測。lookup_tables/ 提供兩種最小數值表，已核對陣列數值個數及8位元組格式；壓縮檔表頭不算 lookup 數值。模型共用形狀使用原端點格式；另提供的預合併三次格式會多一次離線係數捨入。',
             '', '可再選擇的儲存方式：把 H 與補償離線合成每格九係數，五組都可用 61 個數值、8 乘8加，但不再保留共用形狀的壓縮方式。Remez 還能利用 GELU(−x)=GELU(x)−x，只保留四組正側係數，共 36 個係數（加 7 邊界為43）；需相應修改索引與座標反射。主表沒有混用此對稱優化。',
             '', '## zkp 如何解讀', '',
             '先看最直接的比較：四個共用形狀在目前格式存70個數值，八次 Remez 存61個，且 Remez 的標量乘加更少、最大誤差更小。三個形狀存59個，只比61個少2個，但精度差距很大。若有固定端點與斜率需求，這項需求仍可能使共用形狀有價值。',
             '', 'zkp 內公開常數乘法、秘密選格後取出的係數乘法、lookup、range check（範圍檢查,證明整數沒有越界）與定點截斷成本不同；共用的公開形狀也可改用預算 t 的次方與線性組合。因此表中的乘法數不能直接換成約束數或證明時間。尚未做有限體或定點實驗；不能宣稱實際證明已更快。',
             '', '## float32 實際輸出與模型評分', '',
             '以下另建密集驗證網格，共240,007個座標，再轉 float32 輸入；內部 float64、最後 float32，和同座標 erf GELU 的雙精度函數值轉 float32 比較。此網格沒有用來調整係數，部分邊界座標會與訓練網格重合。這是抽樣，不是連續上界。', '',
             '| 方法 | float32 抽樣最大差 | float32 抽樣平均差 |', '|---|---:|---:|']
    for r in rows:lines.append(f'| {labels[r["id"]]} | {r["float32_sampled_max"]:.10g} | {r["float32_sampled_mae"]:.10g} |')
    lines+=['','高精度曲線誤差不等於 float32 最終輸出差。即使曲線差遠小於一個 float32 刻度，跨過捨入中點仍可能輸出相鄰數字。storage_rounding_bounds.json 另外保存「只儲存 float64 係數」的擾動上界，不含每次運算捨入。', '',
             '五組均跑同一 GPT-2、原 WikiText-2 test 2,185 段／113,711 計分位置、全部12層，沿用同一 erf GELU baseline。只修六格，其餘 U1 誤差仍存在，所以整體模型分數不等於這六格的曲線精度排序。', '',
             '| 方法 | PPL | 相對 erf PPL | top-1 match |', '|---|---:|---:|---:|']
    for r in rows:lines.append(f'| {labels[r["id"]]} | {r["ppl"]:.14g} | {r["delta_ppl_pct"]:+.10g}% | {r["matching_paragraphs"]}/2185 |')
    lines+=['','所有原始結果、未量化係數、擬合矩陣、奇異值、跑前計畫與指紋都保存；每組全量 loss 重算 PPL，七段以另一種多項式求值方式重跑。每組6,385個邊界／鄰近浮點數／隨機點與100位公式核對，範圍外與原Hermite運算逐位相同。未新增獨立模型資料驗證。', '',
             '雙圖加入 V 組五個新面板，只顯示 [-2,4] 六格，保留既有119張；同步後各124張、23組。', '',
             '重現：依序執行 run_shared_shapes.py build、infer、audit，再執行 finish_shared_shapes.py report、stage；參數均為全新實驗目錄。']
    (out/'RESULTS.md').write_text('\n'.join(lines)+'\n')
    plot(out,rows,percell,labels)
    print(json.dumps(rows,ensure_ascii=False,indent=2),flush=True)


def plot(out,rows,percell,labels):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'Arial Unicode MS','axes.unicode_minus':False,'pdf.fonttype':42,'svg.fonttype':'none','font.size':11})
    fig,axes=plt.subplots(2,2,figsize=(14,10),layout='constrained');fig.suptitle('U1 固定 [-2,4] 六格：共用形狀與八次 Remez',fontsize=21)
    colors=['#707780','#4782bb','#32a4ac','#64a664','#db9f35','#b34a58'];names=[labels[r['id']] for r in rows];xs=np.arange(6)
    ax=axes[0,0];ax.bar(xs,[r['max_absolute_error'] for r in rows],color=colors);ax.set_yscale('log');ax.set_xticks(xs,names,rotation=20);ax.set_ylabel('最大絕對誤差（對數刻度）');ax.set_title('連續區間的最大誤差')
    for i,r in enumerate(rows):ax.text(i,r['max_absolute_error']*1.5,f'{r["max_absolute_error"]:.2e}',ha='center',fontsize=9)
    ax.set_ylim(1e-10,.02);ax.grid(axis='y',alpha=.15)
    ax=axes[0,1]
    for r,col in zip(rows,colors):
        data=[p for p in percell if p['id']==r['id']];ax.plot(np.arange(-2,4)+.5,[float(p['max_absolute_error']) for p in data],marker='o',label=labels[r['id']],color=col)
    ax.set(yscale='log',xticks=np.arange(-2,5),xlabel='x',ylabel='每格最大絕對誤差',title='六格逐一核對');ax.legend(fontsize=9,ncol=2,frameon=False);ax.grid(axis='y',alpha=.15)
    ax=axes[1,0]
    ax.bar(xs-.18,[r['compiled_stored_numbers'] for r in rows],width=.36,color='#4782bb',label='預存多項式係數')
    ax.bar(xs+.18,[r['endpoint_stored_numbers'] for r in rows],width=.36,color='#db9f35',label='保留端點 Hermite 格式')
    for i,r in enumerate(rows):
        for off,k in [(-.18,'compiled_stored_numbers'),(.18,'endpoint_stored_numbers')]:ax.text(i+off,r[k]+1,str(r[k]),ha='center',fontsize=9)
    ax.set_xticks(xs,names,rotation=20);ax.set(ylabel='需儲存的數值個數',ylim=(0,90),title='六格儲存：皆含 7 個邊界，不做對稱壓縮');ax.legend(frameon=False,fontsize=10)
    ax=axes[1,1]
    ax.bar(xs-.18,[r['compiled_multiplications'] for r in rows],width=.36,color='#4782bb',label='乘法')
    ax.bar(xs+.18,[r['compiled_additions'] for r in rows],width=.36,color='#db9f35',label='加減法')
    for i,r in enumerate(rows):
        for off,k in [(-.18,'compiled_multiplications'),(.18,'compiled_additions')]:ax.text(i+off,r[k]+.4,str(r[k]),ha='center',fontsize=9)
    ax.set_xticks(xs,names,rotation=20);ax.set(ylabel='一次求值的標量運算數',ylim=(0,34),title='預存係數的 Horner 求值成本');ax.legend(frameon=False)
    fig.supxlabel('運算數含常數乘法；省略共同選格、座標、正側線性項。尚未量化或實測 zkp 約束／證明時間。',fontsize=11)
    for ext in ['png','pdf','svg']:fig.savefig(out/f'comparison.{ext}',dpi=160)
    plt.close(fig)


def stage(out):
    for ID in IDS:assert json.loads((out/ID/'audit_validation.json').read_text())['passed']
    previous=runner.ROOT/'output/gelu-overview-parent-comparison-2026-10-06';signed_previous=runner.ROOT/'output/gelu-overview-signed-parent-comparison-2026-10-06'
    backup=out/'previous_overview';assert not backup.exists();(backup/'pdf').mkdir(parents=True)
    for stem in ['gelu_overview_parent_comparison_2026-10-06','gelu_overview_signed_parent_comparison_2026-10-06']:
        shutil.copy2(runner.ROOT/'output/pdf'/f'{stem}.pdf',backup/'pdf'/f'{stem}.pdf');shutil.copy2(runner.ROOT/'output'/f'{stem}.zip',backup/f'{stem}.zip')
    for kind,src in [('absolute',previous),('signed',signed_previous)]:
        (backup/kind).mkdir()
        for f in ['overview_figure_manifest.json','grouped_layout.json','artifact_hashes.json']:shutil.copy2(src/f,backup/kind/f)
    layout=json.loads((previous/'grouped_layout.json').read_text());plan=json.loads((out/'search_plan.json').read_text());panels=[];extend=['--previous',previous]
    for item in plan['experiments']:
        ID=item['id'];stats=json.loads((out/ID/'integration_validation.json').read_text());maximum=max(float(r['uniform_interval_mae'])*1e6 for r in stats if r['condition']=='refined')
        panels.append(dict(id=ID,condition=ID,parent='U1',title=item['title'],ymax=maximum*1.2,coefficient_compensation=True,
                           plot_domain=[-2,4],adaptive_tick_labels=True,center_tick_labels=True,adaptive_root_labels=True,vertical_root_labels=True))
        extend+=['--experiment',out/ID,'--title',item['title']]
    layout['groups'].append(dict(title=plan['group_title'],description='',panels=panels));runner.save(out/'grouped_layout.json',layout)
    extend+=['--output',out/'extended','--new-plot-domain','-2','4']
    commands=[('extend_overview.py',extend),('plot_grouped.py',['--source',out/'extended','--layout',out/'grouped_layout.json','--output',out/'absolute']),
              ('plot_signed_grouped.py',['--source',out/'absolute','--base-pdf',out/'absolute/overview.pdf','--output',out/'signed','--validated-cache',signed_previous]),
              ('audit_overview_geometry.py',['--source',out/'absolute','--previous',previous]),('audit_overview_geometry.py',['--source',out/'signed','--previous',signed_previous]),
              ('check_overview_alignment.py',['--absolute-source',out/'absolute','--signed-source',out/'signed','--absolute-pdf',out/'absolute/overview.pdf','--signed-pdf',out/'signed/overview.pdf','--output',out/'pair_alignment.json'])]
    for script,args in commands:subprocess.run([sys.executable,str(runner.HERE/script),*map(str,args)],check=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['report','stage']);p.add_argument('output',type=Path)
    args=p.parse_args();globals()[args.stage](args.output.resolve())
