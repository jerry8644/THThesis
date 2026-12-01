"""Quick YC uniform endpoint/slope port versus the unchanged TH tail circuit.

Same 10,000 inputs and shared precision; balanced two-round fresh measurements.
YC original C=S^2 arithmetic is adapted to C=A, as explicitly requested.
"""
import argparse
from fractions import Fraction
import json
import math
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import numpy as np
import mpmath as mp
from benchmark_tail_specialized import ROOT, SETUP, TAILS, read, save, sha, cell, direct

PRIOR=ROOT/'output/gelu-exp-tail-specialized-2026-11-18'
RUST=ROOT/'scripts/gelu_proof_bench'
BINS={'TH':RUST/'target/release/tail_specialized_bench','YC':RUST/'target/release/yc_uniform_shared_dual_bench'}
REF=ROOT/'YCThesisRepo-macos/reference/zk-gelu-research-hermiteLUT-main/rust_halo2/src'

def oracle(c,x,A,s):
    t=Fraction(x-c['left'],s);h=Fraction(s,A)
    y=(2*t**3-3*t*t+1)*c['vl']+(-2*t**3+3*t*t)*c['vr']+h*((t**3-2*t*t+t)*c['ml']+(t**3-t*t)*c['mr'])
    return y.numerator//y.denominator

def prepare(out):
    out.mkdir(exist_ok=False)
    for n in ['source','cases','params']:(out/n).mkdir()
    prior_plan=read(PRIOR/'plan.json');assert sha(BINS['TH'])==prior_plan['binary_sha256']
    assert sha(RUST/'src/bin/tail_specialized_bench.rs')==prior_plan['source_hashes']['scripts/gelu_proof_bench/src/bin/tail_specialized_bench.rs']
    shutil.copy2(PRIOR/'params/k14.bin',out/'params/k14.bin')
    shutil.copy2(PRIOR/'input_selection.json',out/'input_selection.json')
    shutil.copy2(PRIOR/'selected_original_values.npz',out/'selected_original_values.npz')
    real=np.load(PRIOR/'selected_original_values.npz');entries=[];checks=[];mp.mp.dps=70
    for h in [.5,.25]:
        th_path=PRIOR/'cases'/f'specialized_h{h:g}.json';th=read(th_path)
        frozen=next(e for e in prior_plan['entries'] if e['id']==th['id']);assert sha(th_path)==frozen['case_sha256']
        A=1<<th['power'];step=A>>th['shift'];tab_path=SETUP/f'tables/h{h:g}.json';tab=read(tab_path);cells=[]
        for j,left in enumerate(tab['knots'][:-1]):
            cells.append(dict(kind=1,left=round(left*A),vl=tab['values'][j],vr=tab['values'][j+1],ml=tab['slopes'][j],mr=tab['slopes'][j+1]))
        exp_left=min(c['left'] for c in th['cells'] if c['kind']==2)//A
        for left in np.arange(exp_left,0,h):
            vl=int(mp.nint(mp.exp(mp.mpf(float(left)))*A));vr=int(mp.nint(mp.exp(mp.mpf(float(left+h)))*A))
            cells.append(dict(kind=2,left=round(left*A),vl=vl,vr=vr,ml=vl,mr=vr))
        groups={k:[c for c in cells if c['kind']==k] for k in [1,2]}
        def statement(kind,x):
            group=groups[kind];i=min((x-group[0]['left'])//step,len(group)-1);assert i>=0;c=group[i];assert c['left']<=x<=c['left']+step
            y=oracle(c,x,A,step)
            # Independent polynomial encoding used by TH, exact integers.
            converted=cell(kind,c['left'],step,[c['vl'],c['vr'],c['ml'],c['mr']],A,0,c['left'],c['left']+step)
            assert y==direct(converted,x,A)
            if kind==2:assert y>=0
            return dict(kind=kind,x=x,y=y)
        inputs=[statement(r['kind'],r['x']) for r in th['inputs']];boundaries=[]
        for kind,group in groups.items():
            lo=group[0]['left'];hi=group[-1]['left']+step
            points=sorted({x for c in group for edge in [c['left'],c['left']+step] for x in [edge-1,edge,edge+1] if lo<=x<=hi})
            boundaries.extend(statement(kind,x) for x in points)
        # Preserve every TH hot endpoint, raw slope and output (including exp -8).
        hot_rows=0
        for c in th['cells']:
            if c['mode']!=0:continue
            yc=next(z for z in groups[c['kind']] if z['left']==c['left'])
            converted=cell(c['kind'],yc['left'],step,[yc['vl'],yc['vr'],yc['ml'],yc['mr']],A,0,c['lo'],c['hi'])
            assert converted==c;hot_rows+=1
        diff={};tail_diffs={}
        for kind in [1,2]:
            a=[r for r in inputs if r['kind']==kind];b=[r for r in th['inputs'] if r['kind']==kind]
            assert len(a)==len(b)==5000 and [r['x'] for r in a]==[r['x'] for r in b]
            ds=[abs(x['y']-y['y']) for x,y in zip(a,b)];diff[str(kind)]={'different_outputs':sum(d!=0 for d in ds),'max_difference_ticks':max(ds)}
            for x,y in zip(a,b):
                region=next(c for c in th['cells'] if c['kind']==kind and c['lo']<=x['x']<=c['hi'])
                if region['mode']==0:assert x['y']==y['y']
            real_x=real['gelu'] if kind==1 else real['exp_score']-real['exp_row_max']
            errors={}
            for name,arr in [('YC',a),('TH',b)]:
                er=[abs(r['y']/A-float(mp.mpf(float(x))*mp.erfc(-mp.mpf(float(x))/mp.sqrt(2))/2 if kind==1 else mp.exp(mp.mpf(float(x))))) for r,x in zip(arr,real_x)]
                errors[name]={'mae':statistics.mean(er),'max_abs_error':max(er)}
            tail_diffs[str(kind)]=errors
        yc=dict(id=f'YC_h{h:g}',power=th['power'],shift=th['shift'],cells=cells,inputs=inputs,boundaries=boundaries)
        for method,case in [('YC',yc),('TH',th)]:
            name=f'{method}_h{h:g}';path=out/'cases'/f'{name}.json'
            if method=='TH':shutil.copy2(th_path,path);assert sha(path)==sha(th_path)
            else:save(path,case)
            entries.append(dict(id=name,method=method,interval=h,power=case['power'],A=A,gelu_table_rows=sum(c['kind']==1 for c in case['cells']),exp_table_rows=sum(c['kind']==2 for c in case['cells']),case_sha256=sha(path),boundary_count=len(case.get('boundaries',case.get('boundary_inputs',[])))))
        checks.append(dict(interval=h,same_10000_quantized_inputs=True,same_shared_input_output_endpoint_slope_scale=True,TH_case_byte_identical_to_previous=True,all_YC_outputs_and_boundaries_Fraction_checked=True,all_hot_coefficients_and_outputs_equal=True,matched_hot_rows=hot_rows,output_differences=diff,sample_error_vs_original_real_input=tail_diffs))
    order=[]
    for turn in [1,2]:
        for h in ([.5,.25] if turn==1 else [.25,.5]):
            for method in (['YC','TH'] if (turn==1)==(h==.5) else ['TH','YC']):order.append(dict(round=turn,interval=h,method=method,id=f'{method}_h{h:g}'))
    sources=[Path(__file__),ROOT/'scripts/thesis_comparison/benchmark_tail_specialized.py',RUST/'src/bin/tail_specialized_bench.rs',RUST/'src/bin/yc_uniform_shared_dual_bench.rs',RUST/'Cargo.toml',RUST/'Cargo.lock',TAILS,REF/'hermite.rs',REF/'circuits/full_circuit_public.rs']
    for p in sources:shutil.copy2(p,out/'source'/p.name)
    plan=dict(rounds=2,threads=4,warmup_per_process=1,formal_per_process=1,fresh_process_each=True,serial_measurement=True,entries=entries,order=order,binary_hashes={k:sha(v) for k,v in BINS.items()},source_hashes={str(p.relative_to(ROOT)):sha(p) for p in sources},params_sha256=sha(out/'params/k14.bin'),TH_previous_summary_sha256=sha(PRIOR/'summary.json'),prior_times_not_pooled=True,YC_definition='Uniform full-domain endpoint/raw-slope Hermite; original YC basis and integer quotient/remainder method ported to C=A, same two-table/public kind,x,y interface and 16-row digit lookup. Not an unmodified original YC executable benchmark.',precision='h0.5 A=2^18; h0.25 A=2^22; input/output/endpoint/raw slopes all share A',domains={'GELU':[-64,64],'exp':[exp_left,0]},TH_unchanged=True,tail_policy='TH GELU 0/x approved boundaries; exp zero x<-8 with no upward shift. YC evaluates uniform Hermite on entire domains.',timing='create_proof through finalize; excludes keygen/witness/verification/writes',memory='Whole process sampled RSS during proof, 1ms target; includes keys and allocator retention',limitations=['Two paired rounds, non-exclusive computer; quick comparison only.','Matched numeric scales are not matched approximation errors.','No complete softmax/model proof.'])
    save(out/'preparation_validation.json',dict(passed=True,checks=checks));save(out/'plan.json',plan);(out/'plan.sha256').write_text(sha(out/'plan.json')+'\n')
    print('PREPARED same 10000 input integers and scales; TH case unchanged.',flush=True)
    return plan

def report(out,plan,results):
    rows=[]
    for e in plan['entries']:
        rs=[r for r in results if r['id']==e['id']];assert len(rs)==2
        t=[r['trials'][1] for r in rs]
        rows.append(dict(**e,seconds=[x['seconds'] for x in t],median_seconds=statistics.median(x['seconds'] for x in t),rss_peaks_mib=[x['peak_rss_bytes']/2**20 for x in t],median_peak_rss_mib=statistics.median(x['peak_rss_bytes']/2**20 for x in t),max_peak_rss_mib=max(x['peak_rss_bytes']/2**20 for x in t),advice_columns=rs[0]['advice_columns'],lookup_arguments=rs[0]['lookup_arguments'],degree=rs[0]['degree'],k=rs[0]['k'],domain_rows=rs[0]['domain_rows'],max_sampling_gap_ms=max(x['max_sampling_gap_seconds'] for x in t)*1000))
    comparisons=[]
    for h in [.5,.25]:
        y=next(r for r in rows if r['interval']==h and r['method']=='YC');t=next(r for r in rows if r['interval']==h and r['method']=='TH')
        comparisons.append(dict(interval=h,TH_time_change_percent=100*(t['median_seconds']/y['median_seconds']-1),TH_median_peak_memory_change_percent=100*(t['median_peak_rss_mib']/y['median_peak_rss_mib']-1),TH_max_peak_memory_change_percent=100*(t['max_peak_rss_mib']/y['max_peak_rss_mib']-1),paired_time_change_percent=[100*(a/b-1) for a,b in zip(t['seconds'],y['seconds'])]))
    save(out/'summary.json',dict(passed=True,formal_proofs=8,warmup_proofs=8,independently_verified_proofs=16,rows=rows,comparisons=comparisons,plan_sha256=sha(out/'plan.json')))
    lines=['# 尾部專用電路 vs YC 同精度移植版','',
        '每份proof同一批GELU 5,000筆＋exp 5,000筆，分開兩張函數lookup table。每interval兩方法的公開input整數與精度完全相同，TH案例及電路二進位保持上一輪不變；兩方法時間均於本輪重新測量，不混用歷史時間。',
        f'interval 0.5：input/output/端點/原始斜率A=2^18，TH GELU邊界±5；0.25：A=2^22，邊界±6。TH exp維持x<-8輸出0、[-8,0]三次式，沒有向上平移。YC對完整GELU[-64,64]、exp[{plan["domains"]["exp"][0]},0]均勻使用指定interval的Hermite。',
        '**YC定義**：保留原YC的均勻端點／斜率Hermite與商餘數求值法，為相同精度將原硬編碼C=S²改為C=A，改為兩函數獨立表、同一4-bit/16列範圍表，公開綁定kind/x/y並限制輸出整數與exp非負。因此是YC方法的同精度移植版，不是原YC可執行檔原封重跑，也不是上一輪寬範圍通用控制版。','',
        '| interval | 方法 | proving time中位秒 | 兩次正式秒 | RSS峰值中位MiB | 最高RSS MiB | GELU/exp表格數 | 電路列數 | advice欄數 |',
        '|---|---|---:|---|---:|---:|---:|---:|---:|']
    for r in rows:lines.append(f"| {r['interval']} | {r['method']} | {r['median_seconds']:.4f} | {r['seconds'][0]:.4f}, {r['seconds'][1]:.4f} | {r['median_peak_rss_mib']:.2f} | {r['max_peak_rss_mib']:.2f} | {r['gelu_table_rows']}/{r['exp_table_rows']} | {r['domain_rows']} | {r['advice_columns']} |")
    lines+=['','正數表示TH比YC多：','', '| interval | TH時間變化 | TH記憶體峰值中位變化 |','|---|---:|---:|']
    for c in comparisons:lines.append(f"| {c['interval']} | {c['TH_time_change_percent']:+.2f}% | {c['TH_median_peak_memory_change_percent']:+.2f}% |")
    lines+=['','YC寬度是固定常數，無尾部分支；端點／斜率公式可精確約去共同因子，餘數上界為固定2次方，只需一組精確位數檢查。TH上一輪專用版仍保留寬度、區域上下界、分支與餘數補數等通用欄位。這次比較反映兩份實作的成本，不能單由表格數或此結果推論頭尾方法的理論極限。',
        '同精度不等於同近似誤差：熱區係數與全部熱區output完全一致，尾部算法不同，output差異與同批資料數值誤差另存preparation_validation.json。不宣稱整個exp尾部或熱區符合一刻度誤差界。',
        '兩輪AB/BA，每新程序先暖機1次再正式1次，固定4threads。8份暖機＋8份正式proof全部另一程序驗證；所有輸入與邊界由獨立Fraction公式核對，含精確餘數最高位、非法digits、錯誤商及TH尾部分支拒絕檢查。',
        '時間只包含create_proof到finalize，不含準備/keygen/驗證/寫檔；memory為證明期間整個程序RSS抽樣峰值，非表格bytes或瞬時峰值保證。本機非獨占，兩輪只供快速評估。不是完整softmax或GPT模型證明，沒有本輪模型PPL結果。','']
    (out/'RESULTS.md').write_text('\n'.join(lines))
    print(json.dumps({'rows':[{k:r[k] for k in ['id','median_seconds','median_peak_rss_mib','advice_columns']} for r in rows],'comparisons':comparisons},indent=2),flush=True)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('output',type=Path);out=ap.parse_args().output.resolve();plan=prepare(out);env=dict(os.environ,RAYON_NUM_THREADS='4')
    def call(action,e,target):
        case=out/'cases'/f"{e['id']}.json";binary=BINS[e['method']]
        assert sha(case)==e['case_sha256'] and sha(binary)==plan['binary_hashes'][e['method']]
        assert sha(out/'params/k14.bin')==plan['params_sha256']
        with (out/f'{target.name}.{action}.log').open('w') as log:subprocess.run([str(binary),action,str(case),str(target),str(out/'params/k14.bin')],check=True,env=env,stdout=log,stderr=subprocess.STDOUT)
    for e in plan['entries']:
        target=out/f"check_{e['id']}";call('check',e,target);assert read(target/'checks.json')['passed'];print('CHECK '+e['id']+' passed',flush=True)
    results=[]
    for task in plan['order']:
        e=next(e for e in plan['entries'] if e['id']==task['id']);target=out/f"round_{task['round']}_{e['id']}";call('bench',e,target);call('verify',e,target)
        r=read(target/'timing.json');assert r['inputs']==10000 and r['k']==14 and read(target/'independent_verification.json')['passed']
        assert read(target/'public.json')==read(out/'cases'/f"{e['id']}.json")['inputs']
        for j,t in enumerate(r['trials']):
            trace=read(target/f'trial_{j}_rss.json');assert trace[0][0]==0 and trace[-1][0]==t['seconds'] and max(x[1] for x in trace)==t['peak_rss_bytes'];assert t['verified'] and t['wrong_output_rejected'] and t['corrupt_proof_rejected']
            assert max(b[0]-a[0] for a,b in zip(trace,trace[1:]))==t['max_sampling_gap_seconds']
        r.update(task);results.append(r);save(out/'raw_timings.json',results);print(f"ROUND {task['round']} {e['id']}: {r['trials'][1]['seconds']:.4f}s / {r['trials'][1]['peak_rss_bytes']/2**20:.2f} MiB",flush=True)
    report(out,plan,results)
if __name__=='__main__':main()
