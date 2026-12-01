"""Frozen, two-round AB/BA comparison; same 10,000 original positions.

The legacy generic layout is ported to the APPROVED shared-scale relation.
It is not the archived 2048/262144 HR fit or original YC implementation.
Only tail evaluation/range capacities differ between the two timed methods.
"""
import argparse
from fractions import Fraction
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import numpy as np
import mpmath as mp

ROOT=Path(__file__).resolve().parents[2]
PRIOR=ROOT/'output/gelu-exp-dual-table-repeat-2026-11-18'
SETUP=ROOT/'output/hermite-precision-setup-2026-11-18'
TAILS=ROOT/'scripts/hermite_precision_bench/tail_boundaries.json'
SAMPLE=ROOT/'output/thesis-two-scenarios-2026-11-12/ranges/proof_sample.npz'
SOURCE=ROOT/'scripts/gelu_proof_bench/src/bin/tail_specialized_bench.rs'
BINARY=ROOT/'scripts/gelu_proof_bench/target/release/tail_specialized_bench'
def read(p):return json.loads(p.read_text())
def save(p,v):p.write_text(json.dumps(v,indent=2,ensure_ascii=False)+'\n')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def cell(kind,left,width,values,A,mode,lo,hi):
    vl,vr,ml,mr=map(int,values)
    coefficients=[A*vl,width*ml,3*A*(vr-vl)-width*(2*ml+mr),2*A*(vl-vr)+width*(ml+mr)]
    return dict(kind=kind,left=int(left),width=int(width),coefficients=coefficients,mode=mode,lo=int(lo),hi=int(hi))
def direct(c,x,A):
    t=x-c['left'];w=c['width'];n=sum(z*t**i*w**(3-i) for i,z in enumerate(c['coefficients']))
    return n//(A*w**3)
def oracle(c,x,A,values):
    if c['mode']==1:return 0
    if c['mode']==2:return x
    vl,vr,ml,mr=values;t=Fraction(x-c['left'],c['width']);h=Fraction(c['width'],A)
    f=(2*t**3-3*t*t+1)*vl+(-2*t**3+3*t*t)*vr+h*((t**3-2*t*t+t)*ml+(t**3-t*t)*mr)
    return f.numerator//f.denominator

def prepare(out):
    out.mkdir(exist_ok=False)
    for name in ['cases','source','params']:(out/name).mkdir()
    prior=read(PRIOR/'input_selection.json');assert sha(SAMPLE)==prior['source_sha256']
    data=np.load(SAMPLE);gelu=[];exp=[];maxima=[]
    for i in range(12):
        gelu.append(data[f'gelu_{i}'].reshape(-1).astype(np.float64))
        valid=data[f'valid_{i}'];scores=data[f'scores_{i}'].astype(np.float64)
        maximum=np.max(np.where(valid,scores,-np.inf),axis=-1,keepdims=True)
        exp.append(scores[valid]);maxima.append(np.broadcast_to(maximum,scores.shape)[valid])
    g=np.concatenate(gelu);e=np.concatenate(exp);em=np.concatenate(maxima)
    gi=np.array(prior['selections']['1']['indices']);ei=np.array(prior['selections']['2']['indices'])
    assert len(g)==prior['selections']['1']['pool_count'] and len(e)==prior['selections']['2']['pool_count']
    assert len(gi)==len(ei)==5000
    G=g[gi];E=e[ei];M=em[ei]
    old=[[1,int(x)] for x in np.rint(G*2048)]+[[2,int(x)] for x in np.rint(E*2048)-np.rint(M*2048)]
    assert old==prior['selected']
    np.savez(out/'selected_original_values.npz',gelu=G,exp_score=E,exp_row_max=M,gelu_indices=gi,exp_indices=ei)
    save(out/'input_selection.json',dict(source_sha256=sha(SAMPLE),prior_selection_sha256=sha(PRIOR/'input_selection.json'),exact_original_indices_reused=True,old_2048_inputs_exactly_reproduced=True,selections=prior['selections'],exp_preprocessing='round score and row maximum at current A, then subtract; outside the circuit; no upward output constant shift'))
    exp_left=math.floor(min(float(np.min(e-em)),-8))
    assert -256<exp_left<-8
    configs=read(SETUP/'precision_config.json')['configs'];tails=read(TAILS)['configs'];entries=[];validation=[]
    mp.mp.dps=70
    for h in [.5,.25]:
        cfg=next(c for c in configs if c['interval']==h);p=cfg['power'];A=cfg['A'];shift=round(-math.log2(h));tail=next(c for c in tails if c['A']==A);B=tail['right_boundary']
        table_path=SETUP/cfg['table'];assert sha(table_path)==cfg['table_sha256'];tab=read(table_path);cells=[];vals=[]
        def add(c,v):cells.append(c);vals.append(tuple(map(int,v)))
        add(cell(1,-64*A,(64-B)*A,[0,0,0,0],A,1,-64*A,-B*A),[0,0,0,0])
        for left in np.arange(-B,B,h):
            j=round((left+64)/h);v=[tab['values'][j],tab['values'][j+1],tab['slopes'][j],tab['slopes'][j+1]];L=round(left*A);w=round(h*A)
            # Independent 70-digit validation of the shared endpoint/slopes.
            for z,value,slope in [(mp.mpf(float(left)),v[0],v[2]),(mp.mpf(float(left+h)),v[1],v[3])]:
                f=z*mp.erfc(-z/mp.sqrt(2))/2;df=mp.erfc(-z/mp.sqrt(2))/2+z*mp.exp(-z*z/2)/mp.sqrt(2*mp.pi)
                assert int(mp.nint(f*A))==value and int(mp.nint(df*A))==slope
            add(cell(1,L,w,v,A,0,max(L,-B*A+1),L+w-1),v)
        add(cell(1,B*A,(64-B)*A,[B*A,64*A,A,A],A,2,B*A,64*A),[B*A,64*A,A,A])
        add(cell(2,exp_left*A,(-8-exp_left)*A,[0,0,0,0],A,1,exp_left*A,-8*A-1),[0,0,0,0])
        for left in np.arange(-8,0,h):
            vl=int(mp.nint(mp.exp(mp.mpf(float(left)))*A));vr=int(mp.nint(mp.exp(mp.mpf(float(left+h)))*A));v=[vl,vr,vl,vr];L=round(left*A);w=round(h*A)
            add(cell(2,L,w,v,A,0,L,L+w if left+h==0 else L+w-1),v)
        selected=[(1,int(x)) for x in np.rint(G*A)]+[(2,int(x)) for x in np.rint(E*A)-np.rint(M*A)]
        def statement(kind,x):
            js=[j for j,c in enumerate(cells) if c['kind']==kind and c['lo']<=x<=c['hi']];assert len(js)==1
            j=js[0];c=cells[j];y=direct(c,x,A);assert y==oracle(c,x,A,vals[j]);assert kind!=2 or y>=0
            return dict(kind=kind,x=x,y=y)
        inputs=[statement(k,x) for k,x in selected];boundary=[]
        for kind in [1,2]:
            group=[c for c in cells if c['kind']==kind]
            points=sorted({x for c in group for edge in [c['lo'],c['hi']] for x in [edge-1,edge,edge+1] if group[0]['lo']<=x<=group[-1]['hi']})
            boundary.extend(statement(kind,x) for x in points)
        # Both circuits must see exactly the same table and ALL public statements.
        counts={f'{kind}_{mode}':sum(any(c['kind']==kind and c['mode']==mode and c['lo']<=r['x']<=c['hi'] for c in cells) for r in inputs if r['kind']==kind) for kind in [1,2] for mode in [0,1,2]}
        err=[abs(r['y']/A-float(x*mp.erfc(-mp.mpf(float(x))/mp.sqrt(2))/2)) for r,x in zip(inputs[:5000],G) if r['x']<=-B*A or r['x']>=B*A]
        assert not err or max(err)<=1/A
        for specialized in [False,True]:
            method='specialized' if specialized else 'generic';name=f'{method}_h{h:g}'
            case=dict(id=name,power=p,shift=shift,specialized=specialized,cells=cells,inputs=inputs,boundary_inputs=boundary)
            save(out/'cases'/f'{name}.json',case)
            entries.append(dict(id=name,method=method,interval=h,power=p,A=A,gelu_boundary=B,gelu_table_rows=sum(c['kind']==1 for c in cells),exp_table_rows=sum(c['kind']==2 for c in cells),counts=counts,case_sha256=sha(out/'cases'/f'{name}.json'),boundary_count=len(boundary)))
        validation.append(dict(interval=h,all_10000_outputs_match_independent_fraction=True,all_boundary_neighbours_match=True,hot_endpoint_slope_mp70_checked=True,tail_max_observed_error_ticks=max(err,default=0)*A,tail_counts=counts,gelu_tail_guarantee_source=tail['verified_worst_error_in_output_ticks'],exp_zero_domain=[exp_left,-8],exp_zero_boundary_inclusive=False,hot_and_exp_one_tick_guarantee_not_claimed=True))
    shutil.copy2(PRIOR/'params/k14.bin',out/'params/k14.bin')
    sources=[SOURCE,Path(__file__),TAILS,SETUP/'precision_config.json',ROOT/'scripts/gelu_proof_bench/Cargo.toml',ROOT/'scripts/gelu_proof_bench/Cargo.lock']
    for pth in sources:shutil.copy2(pth,out/'source'/pth.name)
    order=[]
    for turn in [1,2]:
        for h in ([.5,.25] if turn==1 else [.25,.5]):
            methods=['generic','specialized'] if (turn==1)==(h==.5) else ['specialized','generic']
            for method in methods:order.append(dict(round=turn,interval=h,method=method,id=f'{method}_h{h:g}'))
    plan=dict(rounds=2,reason='User requests quick result; fixed two paired rounds with opposite order, no result-based stopping.',threads=4,warmup_per_process=1,formal_per_process=1,order=order,entries=entries,source_hashes={str(p.relative_to(ROOT)):sha(p) for p in sources},binary_sha256=sha(BINARY),params_sha256=sha(out/'params/k14.bin'),baseline='Port of the original generic cubic/radix structure to the current shared-scale endpoint/slope relation; NOT the archived HR-cubic/2048 relation and NOT YC.',same_original_10000_positions=True,same_table_and_integer_outputs_per_pair=True,gelu_tail_config=str(TAILS),exp_policy='Keep left-zero x<-8, hot raw Hermite [-8,0], no upward constant shift. High precision exp-tail one-tick accuracy is NOT asserted.',timing='create_proof through finalize; excludes witness, keygen, verification',memory='Whole-process sampled RSS during proof; 1ms target; includes keys and allocator retention',limitations=['Two repetitions are a quick comparison, not a stable universal speed guarantee.','Not a complete softmax/model proof.','The generic control was adapted to identical new semantics; old benchmark times are not pooled.'])
    save(out/'preparation_validation.json',dict(passed=True,checks=validation));save(out/'plan.json',plan);(out/'plan.sha256').write_text(sha(out/'plan.json')+'\n')
    print('PREPARED: same original 10000 positions, same integer outputs in each pair.',flush=True)
    return plan

def report(out,plan,results):
    rows=[]
    for e in plan['entries']:
        rs=[r for r in results if r['id']==e['id']];assert len(rs)==2
        ts=[r['trials'][1] for r in rs]
        rows.append(dict(**e,seconds=[t['seconds'] for t in ts],median_seconds=statistics.median(t['seconds'] for t in ts),peak_rss_mib=[t['peak_rss_bytes']/2**20 for t in ts],median_peak_rss_mib=statistics.median(t['peak_rss_bytes']/2**20 for t in ts),max_peak_rss_mib=max(t['peak_rss_bytes']/2**20 for t in ts),advice_columns=rs[0]['advice_columns'],lookup_arguments=rs[0]['lookup_arguments'],degree=rs[0]['degree'],k=rs[0]['k'],domain_rows=rs[0]['domain_rows'],range_group_bits=rs[0]['range_group_bits'],max_sampling_gap_ms=max(t['max_sampling_gap_seconds'] for t in ts)*1000))
    pairs=[]
    for h in [.5,.25]:
        a=next(r for r in rows if r['interval']==h and r['method']=='generic');b=next(r for r in rows if r['interval']==h and r['method']=='specialized')
        pairs.append(dict(interval=h,time_reduction_percent=100*(1-b['median_seconds']/a['median_seconds']),median_peak_rss_reduction_percent=100*(1-b['median_peak_rss_mib']/a['median_peak_rss_mib']),max_peak_rss_reduction_percent=100*(1-b['max_peak_rss_mib']/a['max_peak_rss_mib']),paired_time_reductions_percent=[100*(1-y/x) for x,y in zip(a['seconds'],b['seconds'])]))
    save(out/'summary.json',dict(passed=True,formal_proofs=8,warmup_proofs=8,independently_verified_proofs=16,rows=rows,comparisons=pairs,plan_sha256=sha(out/'plan.json')))
    lines=['# GELU＋exp 尾部專用電路：同條件快速比較','',
        '每份 proof 同時包含 GELU 5,000 筆、exp 5,000 筆，兩張各自獨立的函數表。原抽樣位置逐一重現；依最新共同倍率重新量化，非將舊 2048 整數放大。',
        'interval 0.5：input/output/端點/原始斜率 A=2^18，GELU 邊界 ±5。interval 0.25：A=2^22，邊界 ±6。GELU 左尾0、右尾x；exp沿用 x<-8 輸出0，[-8,0] 熱區，沒有向上平移常數。',
        '**比較基準**：把原通用「每筆完整三次式＋位置／商餘數範圍驗證」結構移植到最新共同精度與0/x設定，再與專用分支比較。同一interval兩邊表格、input、output完全相同。這不是舊2048/262144補償三次式的原封重跑，也不是YC對照；不能與舊約9秒結果直接算加速。',
        '專用版保留每筆輸入與區域邊界驗證，尾部免除三次式商餘數計算；熱區才使用三次式。依固定熱區最大寬度縮小餘數欄位，輸出範圍也按固定精度縮小。兩張函數表仍保留完整區域描述。','',
        '| interval | 電路 | proving time 中位秒 | 正式兩次秒 | RSS峰值中位 MiB | 最高RSS MiB | 電路列數 | advice欄數 |',
        '|---|---|---:|---|---:|---:|---:|---:|']
    for r in rows:lines.append(f"| {r['interval']} | {r['method']} | {r['median_seconds']:.4f} | {r['seconds'][0]:.4f}, {r['seconds'][1]:.4f} | {r['median_peak_rss_mib']:.2f} | {r['max_peak_rss_mib']:.2f} | {r['domain_rows']} | {r['advice_columns']} |")
    lines+=['','| interval | 時間減少 | RSS峰值中位減少 | 最高RSS減少 |','|---|---:|---:|---:|']
    for r in pairs:lines.append(f"| {r['interval']} | {r['time_reduction_percent']:.2f}% | {r['median_peak_rss_reduction_percent']:.2f}% | {r['max_peak_rss_reduction_percent']:.2f}% |")
    lines+=['','每設定2次正式量測，先後順序互換；每個新程序先暖機1次，固定4 threads。8份正式、8份暖機proof均由另一程序驗證；錯誤公開輸出與破損proof遭拒。所有10,000筆及邊界相鄰刻度由獨立Fraction公式核對，並檢查尾部偽裝、非法數字、修改區域、輸出與餘數。',
        '時間僅包含產生proof到finalize；不含setup/keygen/輸入準備/寫檔/驗證。memory是產生proof時整個程序的RSS抽樣峰值，非純表格大小，也非瞬時峰值保證。本機非獨占，兩次重複僅供快速評估。',
        '本次只確認電路等價與成本。GELU尾部沿用已核准含input取整的一刻度界；不宣稱熱區、exp左側在新倍率下也有一刻度誤差界，不含完整softmax除法或模型PPL。',
        '原始資料、全部proof、記憶體軌跡、編譯來源與凍結計畫均在本目錄，舊結果未改。','']
    (out/'RESULTS.md').write_text('\n'.join(lines))
    print(json.dumps(dict(rows=[{k:r[k] for k in ['id','median_seconds','median_peak_rss_mib','advice_columns','domain_rows']} for r in rows],comparisons=pairs),indent=2),flush=True)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('output',type=Path);args=parser.parse_args();out=args.output.resolve();plan=prepare(out)
    env=dict(os.environ,RAYON_NUM_THREADS='4')
    def call(action,entry,target):
        case=out/'cases'/f"{entry['id']}.json";assert sha(case)==entry['case_sha256'] and sha(BINARY)==plan['binary_sha256'];assert sha(out/'params/k14.bin')==plan['params_sha256']
        with (out/f'{target.name}.{action}.log').open('w') as log:subprocess.run([str(BINARY),action,str(case),str(target),str(out/'params/k14.bin')],env=env,check=True,stdout=log,stderr=subprocess.STDOUT)
    for e in plan['entries']:
        call('check',e,out/f"check_{e['id']}");assert read(out/f"check_{e['id']}"/'checks.json')['passed'];print(f"CHECK {e['id']} passed",flush=True)
    results=[]
    for task in plan['order']:
        e=next(e for e in plan['entries'] if e['id']==task['id']);target=out/f"round_{task['round']}_{e['id']}"
        call('bench',e,target);call('verify',e,target)
        r=read(target/'timing.json');assert r['inputs']==10000 and r['k']==14 and read(target/'independent_verification.json')['passed']
        assert read(target/'public.json')==read(out/'cases'/f"{e['id']}.json")['inputs']
        for j,t in enumerate(r['trials']):
            trace=read(target/f'trial_{j}_rss.json');assert trace[0][0]==0 and trace[-1][0]==t['seconds']
            assert max(x[1] for x in trace)==t['peak_rss_bytes'] and t['verified']
            assert max(b[0]-a[0] for a,b in zip(trace,trace[1:]))==t['max_sampling_gap_seconds']
        r.update(task);results.append(r);save(out/'raw_timings.json',results)
        print(f"ROUND {task['round']} {e['id']}: {r['trials'][1]['seconds']:.4f}s, {r['trials'][1]['peak_rss_bytes']/2**20:.2f} MiB",flush=True)
    report(out,plan,results)
if __name__=='__main__':main()
