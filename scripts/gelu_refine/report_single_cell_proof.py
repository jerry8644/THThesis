"""Verify the nine single-cell measurements and append to the six-case table."""
import argparse
import csv
import json
from pathlib import Path
import shutil
import statistics

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from run_proof_benchmark import ROOT,sha,save
from prepare_single_cell_proof import ORDER

AGGREGATES=['RESULTS.md','comparison.csv','comparison_summary.json','comparison.png',
            'raw_measurements.csv','measurement_validation.json','artifact_hashes.json']


def audit(out):
    assert json.loads((out/'run_complete.json').read_text())['all_cases_completed']
    for name,digest in json.loads((out/'input_freeze.json').read_text()).items():
        assert sha(out/name)==digest,name
    freeze=json.loads((out/'execution_freeze.json').read_text())
    assert sha(out/'execution_freeze.json')==(out/'execution_freeze.sha256').read_text().strip()
    for name,digest in freeze['source_files'].items():assert sha(out/name)==digest,name
    plan=json.loads((out/'plan.json').read_text())
    base=Path(plan['input_source'])
    assert sha(base/'H1.json')==plan['source_case_sha256']
    inputs=json.loads((base/'H1.json').read_text())['inputs']
    assert sha(out/'selected_inputs.npz')==sha(base/'selected_inputs.npz')
    assert sha(out/'params/k15.bin')==sha(base/'params/k15.bin')==freeze['shared_original_params_sha256']
    old_fits=Path(plan['reused_frozen_fits']) if plan.get('reused_frozen_fits') else None
    if old_fits:
        for d in range(3,11):assert sha(out/'fits'/f'degree{d}.json')==sha(old_fits/'fits'/f'degree{d}.json')
    rows=[];raw=[];checks=[]
    for name in plan.get('order',ORDER):
        case=json.loads((out/f'{name}.json').read_text())
        width=case['interval'];cells=6//width
        assert width in [2,3,6] and case['inputs']==inputs and case['cells']==cells
        r=json.loads((out/'runs'/name/'results.json').read_text())
        d=case['degree'];assert r['degree']==d and r['cells']==cells and r['interval']==width
        assert r['operations']==16384 and r['k']==15 and r['threads']=='4'
        assert r['checks']['passed'] and len(r['checks']['rejected_mutations'])==(15 if d>=9 else 11)
        assert r['proof_tamper_and_wrong_public_output_rejected']
        assert r['extra_modulo_bits']==(48 if d>=9 else 0)
        assert [t['trial'] for t in r['trials']]==[0,1,2,3]
        for t in r['trials']:
            n=t['trial'];folder=out/'runs'/name
            assert t==json.loads((folder/f'trial_{n}.json').read_text())
            assert t['verified'] and t['warmup']==(n==0)
            assert (folder/f'trial_{n}.proof').stat().st_size==t['proof_bytes']
            trace=json.loads((folder/f'trial_{n}_memory.json').read_text())
            times=[v['seconds'] for v in trace]
            assert len(trace)==t['memory_samples']>3 and times==sorted(times)
            assert times[0]==0 and times[-1]==t['proving_seconds']
            assert max(v['resident_bytes'] for v in trace)==t['peak_proving_resident_bytes']
            assert trace[0]['resident_bytes']==t['resident_before_bytes']
            assert trace[-1]['resident_bytes']==t['resident_after_bytes']
            assert t['incremental_peak_bytes']==t['peak_proving_resident_bytes']-t['resident_before_bytes']
            checks.append(dict(id=name,trial=n,proof_sha256=sha(folder/f'trial_{n}.proof'),
                trace_sha256=sha(folder/f'trial_{n}_memory.json'),max_sample_gap_seconds=max(b-a for a,b in zip(times,times[1:]))))
            raw.append(dict(id=name,**t))
        measured=[t for t in r['trials'] if not t['warmup']];assert len(measured)==3
        times=[t['proving_seconds'] for t in measured];mem=[t['peak_proving_resident_bytes'] for t in measured]
        label=f'Hermite，interval={width}' if name==f'H{width}' else f'Hermite + Remez {d}次，interval={width}'
        rows.append(dict(id=name,method=label,cells=cells,polynomial_degree=d,operations=16384,k=15,
            advice_columns=r['advice_columns'],constraint_degree=r['constraint_degree'],
            proving_seconds_median=statistics.median(times),proving_seconds_min=min(times),proving_seconds_max=max(times),
            proving_peak_rss_bytes_max=max(mem),proving_peak_rss_bytes_median=statistics.median(mem),
            proving_peak_rss_mib_max=max(mem)/1048576,
            pre_proving_rss_mib_median=statistics.median(t['resident_before_bytes'] for t in measured)/1048576,
            incremental_peak_mib_max=max(t['incremental_peak_bytes'] for t in measured)/1048576))
    return rows,raw,checks,freeze


def write_csv(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def ratios(h,r):
    return dict(hermite=h['id'],remez=r['id'],proving_ratio=r['proving_seconds_median']/h['proving_seconds_median'],
                peak_rss_ratio=r['proving_peak_rss_bytes_max']/h['proving_peak_rss_bytes_max'])


def render(rows,path):
    fig,axes=plt.subplots(1,2,figsize=(12,8),layout='constrained')
    labels=[]
    for r in rows:
        i=r['id']
        labels.append({'H1':'Hermite h=1','H05':'Hermite h=0.5','H025':'Hermite h=0.25','H6':'Hermite h=6'}.get(i,
            f"h={'6' if i.startswith('H6R') else '1'} + Remez d={r['polynomial_degree']}"))
    colors=['#3069a1' if r['id'] in ['H1','H05','H025','H6'] else '#d98232' for r in rows]
    ys=np.arange(len(rows))
    for ax,key,title,xlabel in [(axes[0],'proving_seconds_median','Proving time','Seconds, median of 3'),
                                (axes[1],'proving_peak_rss_mib_max','Peak proving memory','MiB, maximum sampled peak of 3')]:
        values=[r[key] for r in rows]
        error=None
        if ax is axes[0]:error=np.array([[r[key]-r['proving_seconds_min'] for r in rows],[r['proving_seconds_max']-r[key] for r in rows]])
        bars=ax.barh(ys,values,color=colors,xerr=error,capsize=2,height=.65)
        if ax is axes[0]:
            padding=max(r['proving_seconds_max'] for r in rows)*.012
            for y,r in zip(ys,rows):
                ax.text(r['proving_seconds_max']+padding,y,f"{r[key]:.2f}",va='center',fontsize=8)
        else:
            ax.bar_label(bars,fmt='%.0f',padding=4,fontsize=8)
        ax.set_yticks(ys,labels if ax is axes[0] else ['']*len(rows));ax.invert_yaxis()
        ax.axhline(5.5,color='#bbbbbb',linewidth=.7)
        ax.set_title(title);ax.set_xlabel(xlabel);ax.set_xlim(0,ax.get_xlim()[1]*1.15)
        ax.spines[['top','right','left']].set_visible(False);ax.tick_params(axis='y',length=0)
    fig.suptitle('GPT-2 GELU [-4,2] | 16,384 shared inputs | Apple M4 Pro, 4 threads',fontsize=12)
    fig.savefig(path,dpi=170);plt.close(fig)


def combine(base,out):
    if (base/'extensions.json').exists():
        extensions=json.loads((base/'extensions.json').read_text())
        if extensions.get('multicell'):
            from report_multicell_proof import combine as combine_all
            return combine_all(base,Path(extensions['multicell']))
    new_rows,new_raw,checks,freeze=audit(out)
    archive=base/'previous_six_case_report'
    if not archive.exists():
        # Freeze the previous published table before replacing any aggregate.
        original_hashes=json.loads((base/'artifact_hashes.json').read_text())
        for name,digest in original_hashes.items():assert sha(base/name)==digest,name
        archive.mkdir()
        for name in AGGREGATES:shutil.copy2(base/name,archive/name)
    original=json.loads((archive/'comparison_summary.json').read_text())
    assert len(original['rows'])==6
    assert freeze['cpu']==original['hardware']['cpu'] and freeze['threads']==original['hardware']['threads']
    for name,digest in json.loads((archive/'artifact_hashes.json').read_text()).items():
        path=archive/name if name in AGGREGATES else base/name
        assert sha(path)==digest,name
    rows=original['rows']+new_rows
    pairs=original['pairs']+[ratios(new_rows[0],r) for r in new_rows[1:]]
    summary=dict(original,rows=rows,pairs=pairs,total_proofs=60,timed_proofs=45,
        single_cell_extension=str(out),extension_hardware=freeze,original_six_rows_unchanged=True,
        high_degree_integer_check='degrees 9/10 include an extra bounded modulo 2^48 chain; coefficient/input/output precision and one final floor unchanged')
    assert summary['rows'][:6]==original['rows']
    new_summary=dict(rows=new_rows,pairs=pairs[3:],total_proofs=36,timed_proofs=27,all_proofs_verified=True,
                     hardware=freeze,shared_input_count=16384)
    save(out/'comparison_summary.json',new_summary)
    write_csv(out/'comparison.csv',new_rows);write_csv(out/'raw_measurements.csv',new_raw)
    save(out/'measurement_validation.json',dict(all_passed=True,proofs=36,formal_measurements=27,
        old_inputs_reused_exactly=True,original_and_new_parameters_identical=True,
        original_fitted_coefficients_unchanged=True,raw_checks=checks))
    old_raw=list(csv.DictReader((archive/'raw_measurements.csv').open()))
    write_csv(base/'comparison.csv',rows);write_csv(base/'raw_measurements.csv',old_raw+new_raw)
    save(base/'comparison_summary.json',summary)
    lines=['# GPT-2 GELU：Hermite 與 Hermite + Remez 的 proving time、memory size','',
        '更新為15種設定；原6種數值保持不變，新增9種把整個[-4,2]當成一格的設定。所有方法使用完全相同的16,384個GPT-2真實輸入。','',
        '時間取3次正式量測的中位數。記憶體取3次中證明期間觀察到的最高程序RSS（常駐記憶體,當時留在實體記憶體中的資料），包含當時留存的參數、金鑰與輸入。MiB=1,048,576 bytes。','',
        '| 方法 | 格數 | 合併後次數 | proving time（秒） | 三次時間範圍（秒） | memory size（MiB） |',
        '|---|---:|---:|---:|---:|---:|']
    for r in rows:
        lines.append(f"| {r['method']} | {r['cells']} | {r['polynomial_degree']} | {r['proving_seconds_median']:.3f} | {r['proving_seconds_min']:.3f}–{r['proving_seconds_max']:.3f} | {r['proving_peak_rss_mib_max']:.1f} |")
    lines+=['','## interval=6 的新增配對','',
        '共同對照為H6：只用一條原始三次Hermite覆蓋[-4,2]。每個Remez都重新在完整六單位寬區間擬合補償，不是拼接原六格，也不是沿用六格的其中一條。','',
        '| 補償次數 | 時間 / H6 | 記憶體 / H6 |','|---|---:|---:|']
    for r,p in zip(new_rows[1:],pairs[3:]):
        lines.append(f"| {r['polynomial_degree']} | {p['proving_ratio']:.3f} 倍 | {p['peak_rss_ratio']:.3f} 倍 |")
    lines+=['','## 量測口徑與限制','',
        '- Apple M4 Pro、48 GiB、4個工作執行緒；PSE Halo2 v0.3.0固定版本、BN254 KZG SHPLONK；相同參數檔、k=15。',
        '- 每組獨立程序，一次暖機加三次正式；共60份proof全部驗證，45份納入表格。新舊分兩輪執行，未覆寫舊量測。',
        '- proving time僅包含create_proof至finalize，不含參數產生、金鑰準備、寫檔與驗證。',
        '- 記憶體目標每5毫秒抽樣；抽樣可能漏掉更短尖峰，不是整個流程最高值、表格大小或proof檔案大小。',
        f"- 新9組最大實際抽樣間隔為{1000*max(c['max_sample_gap_seconds'] for c in checks):.1f}毫秒；各次原始紀錄全部保留。",
        '- 六種舊設定使用前次原始數字；新設定沿用完全相同16,384個輸入，取自同一64-token段落之12層exact-erf GPT-2。不是完整模型、全部資料或全部GELU操作的證明。',
        '- 所有設定都預先合併係數，以t=x-left求值；輸入縮放2^24，係數與輸出縮放2^40，精確整數計算後最後向下取整一次。Hermite加d次Remez後仍是最高d次，不是3+d次。',
        '- 新一格Hermite使用[-4,2]兩端值與導數；Remez對整格residual作110位擬合，140位重核全部誤差極值與交替條件，沒有使用GPT-2分數調係數。屬高精度數值驗證，非區間算術嚴格證明。',
        '- 寬6的局部座標需要更大的範圍檢查；此成本已包含在新9組中。',
        '- 八次另跨過Halo2內部運算容量級距：依固定版本的domain.rs規則與本次已記錄的限制式次數推得，七次使用262,144個延伸運算位置，八次增加至524,288個。因此時間與記憶體不一定隨次數平滑增加；這是容量規則的推導，不是另一輪實測。',
        '- 九次與十次需要額外的整數檢查。原多項式等式在有限體成立之外，另檢查同一整數在2^48下的餘數，並以整數界證明答案唯一。這保持原精度與最後一次取整；成本包含在量測中。',
        '- 因此九次、十次的成本增加同時包含次數與這項必要的檢查，不能解讀為所有Remez或所有zkp系統的固定倍率。未宣稱本電路最優或正式密碼學安全稽核。',
        '- 九次、十次另測試刻意構造的「有限體等式正確、整數答案錯誤」案例，程式成功拒絕；普通邊界、係數、選格、商與餘數、公開輸出改錯測試亦通過。',
        '- 這是證明成本比較，不代表各組有相同GELU誤差或模型品質；沒有新增PPL分數，也不將局部證明資料混入正式模型雙總覽。',
        '- 只有三次正式量測；小差異可能來自排程與記憶體配置，不直接認定穩定優勢。','',
        '## 保存與重現','',
        f'- 新9組完整資料：`{out}`；包含原始proof、每次時間、記憶體軌跡、係數與高精度檢查。',
        '- 舊6組主表、圖與指紋封存在previous_six_case_report；舊的逐次資料與proof原封不動。',
        '- 初次準備的額外整數範圍不足以覆蓋十次，程式已在產生proof前停止；原始係數、失敗原因與計畫留在沒有-v2的資料夾。v2改用2^48，係數指紋完全相同，全部重核後才開始量測。',
        '- 重現見scripts/gelu_proof_bench/README.md；獨立結果與合併主表皆保留。','']
    text='\n'.join(lines)
    (base/'RESULTS.md').write_text(text)
    (out/'RESULTS.md').write_text(text)
    render(rows,base/'comparison.png');shutil.copy2(base/'comparison.png',out/'comparison.png')
    shutil.copy2(__file__,out/'source'/Path(__file__).name)
    save(base/'extensions.json',dict(single_cell=str(out)))
    save(base/'combined_validation.json',dict(all_passed=True,original_six_rows_unchanged=True,
        original_raw_files_unchanged=True,cases=15,proofs=60,formal_measurements=45,
        extension_validation=str(out/'measurement_validation.json')))
    for folder in [out,base]:
        save(folder/'artifact_hashes.json',{str(p.relative_to(folder)):sha(p) for p in sorted(folder.rglob('*'))
             if p.is_file() and p!=folder/'artifact_hashes.json'})
    print(json.dumps({'added_rows':new_rows,'all_cases':15,'proofs_verified':60},ensure_ascii=False,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('extension',type=Path)
    p.add_argument('--base',type=Path,default=ROOT/'output/gelu-hermite-remez-proof-benchmark-2026-11-02')
    a=p.parse_args();combine(a.base.resolve(),a.extension.resolve())
