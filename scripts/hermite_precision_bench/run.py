"""Prepare, check, measure and summarize twelve precision-dependent ZKP cases."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
from fractions import Fraction
import statistics
import subprocess
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT/'scripts/gelu_proof_bench/src/bin/hermite_precision_bench.rs'
BINARY = ROOT/'scripts/gelu_proof_bench/target/release/hermite_precision_bench'
ENV = dict(os.environ, RAYON_NUM_THREADS='4')


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def save(p, data):
    Path(p).write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)+'\n')


def evaluate(cells, x, A, S):
    j = min((x+64*A)//S, len(cells)-1)
    assert 0 <= j < len(cells)
    c = cells[j];d=x-c['left']
    assert 0 <= d <= S
    n = c['vl']*S*(2*d**3-3*d*d*S+S**3)+c['vr']*S*(-2*d**3+3*d*d*S)
    n += c['ml']*(d**3-2*d*d*S+d*S*S)+c['mr']*(d**3-d*d*S)
    y = n//S**4
    # Independent normalized Hermite endpoint formula with exact rationals.
    t=Fraction(d,S)
    oracle=(2*t**3-3*t*t+1)*c['vl']+(-2*t**3+3*t*t)*c['vr']
    oracle+=(t**3-2*t*t+t)*Fraction(c['ml'],S)+(t**3-t*t)*Fraction(c['mr'],S)
    assert y == oracle.numerator//oracle.denominator
    return dict(x=x,y=y)


def prepare(out):
    out.mkdir(exist_ok=False)
    for name in ['cases','checks','sessions','source']:(out/name).mkdir()
    original=ROOT/'output/gelu-quantization-threshold-2026-09-22/experiment.py'
    sample=ROOT/'output/thesis-two-scenarios-2026-11-12/ranges/proof_sample.npz'
    arrays=np.load(sample)
    all_x=np.concatenate([arrays[f'gelu_{i}'].ravel() for i in range(12)])
    eligible=np.flatnonzero((all_x>=-5)&(all_x<=5))
    ids=eligible[np.linspace(0,len(eligible)-1,512,dtype=np.int64)]
    real=all_x[ids].astype(np.float64)
    np.save(out/'shared_real_inputs.npy',real)
    np.save(out/'source_flat_indices.npy',ids)
    # Same fits and samples, except no extra float32 casts around fixed arithmetic.
    definitions=original.read_text().split("save('protocol.json'")[0]
    definitions=definitions.replace('for xf in x.astype(np.float32):','for xf in x:')
    definitions=definitions.replace('ys.append(np.float32((num//s4)/A))','ys.append((num//s4)/A)')
    assert 'x.astype(np.float32)' not in definitions
    (out/'source/fixed_accuracy_definitions.py').write_text(definitions)
    ns={'__file__':str(original)}
    exec(compile(definitions,str(original),'exec'),ns)
    history=ROOT/'output/hermite-mean-quantization-threshold-2026-11-18'
    previous={}
    for row in json.loads((history/'results.json').read_text())['selected']:
        if row['first_passing']:
            r=row['first_passing'];previous[r['h'],r['power']]=r['ratio']
    for filename in ['one_level_higher.json','two_levels_higher.json','three_levels_higher.json']:
        for r in json.loads((history/filename).read_text())['results']:previous[r['h'],r['power']]=r['ratio']
    entries=[];audit=[]
    for shift,base in [(0,14),(1,18),(2,22)]:
        h=2.**-shift
        for level in range(4):
            p=base+level;A=2**p;S=A>>shift;C=S*S
            name=f'h{h:g}_p{p}'
            knots=np.arange(-64,64+h/2,h)
            values=[round(float(x)*(.5*(1+math.erf(float(x)/math.sqrt(2))))*A) for x in knots]
            slopes=[round((.5*(1+math.erf(float(x)/math.sqrt(2)))+float(x)*math.exp(-float(x)**2/2)/math.sqrt(2*math.pi))*C) for x in knots]
            cells=[dict(left=-64*A+j*S,vl=values[j],vr=values[j+1],ml=slopes[j],mr=slopes[j+1]) for j in range(len(knots)-1)]
            inputs=[evaluate(cells,round(float(x)*A),A,S) for x in real]
            boundaries=sorted({x for b in range(-64*A,64*A+1,S) for x in [b-1,b,b+1] if -64*A<=x<=64*A})
            boundaries=[evaluate(cells,x,A,S) for x in boundaries]
            # Bound each field equation using allowed witness ranges, not only genuine outputs.
            ybits=4*math.ceil((p+8)/4);ybias=2**(ybits-1)
            maxv=max(abs(v) for v in values);maxm=max(abs(v) for v in slopes)
            bound=11*maxv*S**4+6*maxm*S**3+ybias*S**4+S**4
            modulus=21888242871839275222246405745257275088548364400416034343698204186575808495617
            assert bound<2**150<modulus
            case=dict(id=name,power=p,shift=shift,cells=cells,inputs=inputs,boundaries=boundaries)
            save(out/'cases'/f'{name}.json',case)
            metric,details=ns['calculate'](h,p,8192,317)
            u=math.fsum(r['ideal_mae'] for r in details)/len(details)
            q=math.fsum(r['quantization_extra_mae'] for r in details)/len(details)
            total=math.fsum(r['total_mae'] for r in details)/len(details)
            save(out/'cases'/f'{name}_accuracy.json',dict(metrics=metric,cells=details))
            entry=dict(id=name,h=h,power=p,level=level,A=A,C=C,table_rows=len(cells),
                fixed_pipeline_mean_quantization_error=q,ideal_mean_error=u,
                fixed_pipeline_error_ratio=q/u,total_mean_error=total,
                previous_float32_ratio=previous[h,p],case_sha256=sha(out/'cases'/f'{name}.json'))
            entries.append(entry)
            audit.append(dict(id=name,fraction_checks=len(inputs)+len(boundaries),
                no_field_wrap_bound=str(bound),boundary_count=len(boundaries),passed=True))
            print('prepared',name,'fixed error ratio',q/u,flush=True)
    # Four balanced orders and their reverses: each precision in every position twice.
    orders=[[0,1,3,2],[1,2,0,3],[2,3,1,0],[3,0,2,1]]
    orders+= [list(reversed(x)) for x in orders]
    schedule=[]
    for rnd,order in enumerate(orders,1):
        for shift in ([0,1,2] if rnd%2 else [2,1,0]):
            for level in order:
                e=next(e for e in entries if e['h']==2.**-shift and e['level']==level)
                schedule.append(dict(round=rnd,id=e['id']))
    for p in [SOURCE,Path(__file__),ROOT/'scripts/gelu_proof_bench/Cargo.lock',original]:
        target=out/'source'/('historical_experiment.py' if p==original else p.name)
        target.write_bytes(p.read_bytes())
    plan=dict(entries=entries,schedule=schedule,rounds=8,proof_inputs=512,
        warmup_per_session=1,formal_per_session=1,threads=4,
        table_domain=[-64,64],accuracy_domain=[-5,5],range_table_rows=16,
        rounding='nearest even inputs/endpoints/slopes; exact integer intermediate; floor output once',
        representation='original endpoint/slope values; A input/output; C=(A*h)^2 slopes',
        sizing='max(full table rows,512 inputs)+64 rounded to next power of two; same k10 for all cases',
        arithmetic_capacity='precision-dependent four-bit decompositions; all counts recorded',
        timing='create_proof through transcript.finalize only; no setup/keygen/witness/verification/I/O',
        memory='whole-process RSS sampled at 1ms during proving; includes keys/params/witness/allocator retention; not guaranteed instantaneous peak',
        scope='local GELU integer interpolation proofs; no entire GPT-2 or float32 casts proved',
        source_input=str(sample),source_input_sha256=sha(sample),input_sha256=sha(out/'shared_real_inputs.npy'),
        rust_sha256=sha(SOURCE),driver_sha256=sha(Path(__file__)),historical_source_sha256=sha(original))
    save(out/'plan.json',plan);(out/'plan.sha256').write_text(sha(out/'plan.json')+'\n')
    save(out/'python_audit.json',dict(all_passed=True,cases=audit))


def call(args,log):
    with open(log,'w') as f:subprocess.run([str(BINARY),*map(str,args)],check=True,stdout=f,stderr=subprocess.STDOUT,env=ENV)


def measure(out):
    plan=json.loads((out/'plan.json').read_text())
    assert sha(SOURCE)==plan['rust_sha256'] and sha(Path(__file__))==plan['driver_sha256']
    assert sha(out/'plan.json')==(out/'plan.sha256').read_text().strip()
    binary_sha=sha(BINARY)
    save(out/'binary.json',dict(sha256=binary_sha))
    for e in plan['entries']:
        case=out/'cases'/f"{e['id']}.json";assert sha(case)==e['case_sha256']
        dest=out/'checks'/e['id']
        call(['check',case,dest,out/'params_k10.bin'],out/'checks'/f"{e['id']}.log")
        print('checked',e['id'],flush=True)
    save(out/'preflight.json',dict(passed=True,cases=12,binary_sha256=binary_sha,params_sha256=sha(out/'params_k10.bin')))
    for item in plan['schedule']:
        assert sha(BINARY)==binary_sha
        name=item['id'];dest=out/'sessions'/f"r{item['round']:02d}_{name}"
        call(['bench',out/'cases'/f'{name}.json',dest,out/'params_k10.bin'],dest.with_suffix('.log'))
        call(['verify',out/'cases'/f'{name}.json',dest,out/'params_k10.bin'],dest.with_suffix('.verify.log'))
        print('measured',item['round'],name,flush=True)


def report(out):
    plan=json.loads((out/'plan.json').read_text());rows=[]
    for e in plan['entries']:
        formal=[]
        for rnd in range(1,9):
            folder=out/'sessions'/f"r{rnd:02d}_{e['id']}"
            assert json.loads((folder/'independent_verification.json').read_text())['passed']
            d=json.loads((folder/'timing.json').read_text());assert d['k']==10 and d['inputs']==512
            trial=d['trials'][1];assert trial['verified'] and not trial['warmup']
            trace=json.loads((folder/'trial_1_rss.json').read_text())
            assert max(r[1] for r in trace)==trial['peak_rss_bytes']
            formal.append(trial)
        row=dict(e,median_seconds=statistics.median(r['seconds'] for r in formal),
            min_seconds=min(r['seconds'] for r in formal),max_seconds=max(r['seconds'] for r in formal),
            max_rss_mib=max(r['peak_rss_bytes'] for r in formal)/2**20,
            median_rss_mib=statistics.median(r['peak_rss_bytes'] for r in formal)/2**20,
            max_sampling_gap_seconds=max(r['max_sampling_gap_seconds'] for r in formal),
            advice_columns=d['advice_columns'],lookup_arguments=d['lookup_arguments'],degree=d['degree'],formal= formal)
        rows.append(row)
    for r in rows:
        b=next(b for b in rows if b['h']==r['h'] and b['level']==0)
        r['time_change_percent']=100*(r['median_seconds']/b['median_seconds']-1)
        r['rss_change_percent']=100*(r['max_rss_mib']/b['max_rss_mib']-1)
        r['slower_rounds_than_base']=sum(x['seconds']>y['seconds'] for x,y in zip(r['formal'],b['formal']))
        r['paired_time_ratios']=[x['seconds']/y['seconds'] for x,y in zip(r['formal'],b['formal'])]
    save(out/'summary.json',dict(all_verified=True,proofs=192,formal_proofs=96,rows=rows))
    lines=['Hermite 精度與局部 ZKP 成本比較','每份512個相同來源輸入，8輪，新程序1次暖機+1次正式。',
           '時間為8次正式中位數；記憶體為證明時段整個程序最高抽樣值。',
           '誤差比例用相同8192點/格重新評估整數流程，不含額外float32輸入輸出轉換。',
           '範圍：完整[-64,64]表；誤差評估[-5,5]。不是完整模型證明或PPL評估。','',
           '格寬 | 倍率 | 原float32誤差比例 | 整數流程誤差比例 | 時間(ms) | 最高記憶體(MiB) | 相對最低倍率時間變化']
    for r in rows:lines.append(f"{r['h']:g} | 2^{r['power']} | {r['previous_float32_ratio']*100:.3f}% | {r['fixed_pipeline_error_ratio']*100:.3f}% | {r['median_seconds']*1000:.3f} | {r['max_rss_mib']:.3f} | {r['time_change_percent']:+.2f}%")
    lines+=['','取整倍率與儲存位數會改變範圍檢查欄位數；本次16列四位元範圍表固定。',
            '所有電路k=10、1024列；未宣稱最小電路或所有ZKP實作都具有同樣成本。',
            '記憶體為目標1ms抽樣，可能漏掉短暫峰值。非獨占電腦，沒有排除慢結果。',
            '高精度誤差由原Hermite積分基準；新整數流程平均偏差是有限樣本估計，不是逐點最大保證。']
    (out/'RESULTS.txt').write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','measure','report']);p.add_argument('out',type=Path)
    a=p.parse_args();globals()[a.action](a.out.resolve())
