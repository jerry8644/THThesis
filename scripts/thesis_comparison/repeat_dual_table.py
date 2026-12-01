"""Frozen, order-balanced repetitions of two-function, two-table proofs.

GELU 5000 + exp 5000 in one circuit. Eight NEW paired rounds per interval.
Previous GELU-only measurements remain historical, not pooled with these data.
"""
import argparse
import hashlib
import itertools
import json
import math
import os
import platform
import shutil
import statistics
import subprocess
from pathlib import Path

import numpy as np
from numerics import save
from prove import statement
from benchmark_large_inputs import independent_y

ROOT=Path(__file__).resolve().parents[2]
PRIOR=ROOT/'output/gelu-large-inputs-head-tail-2026-11-18'
TABLES=ROOT/'output/thesis-empirical-inputs-2026-11-12/cases'
SAMPLE=ROOT/'output/thesis-two-scenarios-2026-11-12/ranges/proof_sample.npz'
SOURCE=ROOT/'scripts/gelu_proof_bench/src/bin/dual_table_repeat_bench.rs'
BINARY=ROOT/'scripts/gelu_proof_bench/target/release/dual_table_repeat_bench'


def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def system_snapshot():
    processes=subprocess.check_output(['ps','-Ao','pid,pcpu,comm'],text=True).splitlines()[1:]
    top=sorted(processes,key=lambda l:float(l.split()[1]),reverse=True)[:8]
    return dict(load=os.getloadavg(),top_cpu_processes=top)


def summarize(out,plan,results):
    measurements=[];comparisons=[]
    for e in plan['entries']:
        rs=[r for r in results if r['id']==e['id']]
        assert len(rs)==8
        ts=[r['trials'][1] for r in rs]
        measurements.append(dict(id=e['id'],interval=e['interval'],method=e['method'],
            gelu_rows=e['gelu_rows'],exp_rows=e['exp_rows'],
            domain_rows=rs[0]['domain_rows'],k=rs[0]['k'],
            advice_columns=rs[0]['advice_columns'],fixed_columns=rs[0]['fixed_columns'],
            lookup_arguments=rs[0]['lookup_arguments'],degree=rs[0]['constraint_degree'],
            seconds=[t['seconds'] for t in ts],median_seconds=statistics.median(t['seconds'] for t in ts),
            min_seconds=min(t['seconds'] for t in ts),max_seconds=max(t['seconds'] for t in ts),
            peak_rss_mib=[t['peak_rss_bytes']/2**20 for t in ts],
            median_peak_rss_mib=statistics.median(t['peak_rss_bytes']/2**20 for t in ts),
            max_peak_rss_mib=max(t['peak_rss_bytes']/2**20 for t in ts),
            maximum_sampling_gap_ms=1000*max(t['max_sampling_gap_seconds'] for t in ts)))
    for h in [0.5,0.25]:
        pairs=[]
        for turn in range(1,9):
            a=next(r for r in results if r['round']==turn and r['interval']==h and r['method']=='H_uniform')
            b=next(r for r in results if r['round']==turn and r['interval']==h and r['method']=='HR_tails')
            ta,tb=a['trials'][1],b['trials'][1]
            pairs.append(dict(round=turn,order=a['pair_order'],yc_seconds=ta['seconds'],th_seconds=tb['seconds'],
                time_change_percent=100*(tb['seconds']/ta['seconds']-1),
                peak_rss_change_percent=100*(tb['peak_rss_bytes']/ta['peak_rss_bytes']-1),
                yc_peak_rss_mib=ta['peak_rss_bytes']/2**20,th_peak_rss_mib=tb['peak_rss_bytes']/2**20))
        differences=[math.log(p['th_seconds']/p['yc_seconds']) for p in pairs]
        rng=np.random.default_rng(20261118)
        boot=np.mean(rng.choice(differences,size=(20000,len(differences)),replace=True),axis=1)
        ci=np.expm1(np.quantile(boot,[0.025,0.975]))*100
        worse=sum(v>0 for v in differences);n=len(differences)
        sign_p=min(1.,2*sum(math.comb(n,i) for i in range(min(worse,n-worse)+1))/2**n)
        comparisons.append(dict(interval=h,pairs=pairs,th_slower_pairs=worse,total_pairs=n,
            paired_geometric_time_change_percent=100*math.expm1(statistics.mean(differences)),
            median_paired_time_change_percent=statistics.median(p['time_change_percent'] for p in pairs),
            paired_bootstrap_95_interval_percent=ci.tolist(),two_sided_sign_p=sign_p,
            order_subgroups={order:statistics.mean(p['time_change_percent'] for p in pairs if p['order']==order) for order in ['YC_TH','TH_YC']},
            limitation='Eight pairs from one non-exclusive local session; bootstrap and sign summaries do not establish a universal causal effect or strict independent sampling.'))
    summary=dict(passed=True,measurements=measurements,comparisons=comparisons,
        formal_proofs=32,warmup_proofs=32,correctness_proofs=4,
        prior_gelu_only_results_not_pooled=True,plan_sha256=sha(out/'plan.json'))
    save(out/'summary.json',summary)
    lines=['# GELU＋exp：雙表同電路，交錯重複量測','',
        '每份證明GELU 5,000筆＋exp 5,000筆，共10,000筆；兩個函數各自有一張係數lookup table，共用16列範圍表。',
        'YC與TH都採相同輸入倍率2048、係數倍率262144、輸出倍率2048、4 threads、k14與64列保留量。',
        'YC為先前共同四係數控制版，非原YC endpoint/slope程式逐位重跑。TH為既有GELU頭尾＋熱區H＋R及exp左側零區＋熱區H＋R；exp沒有常數平移。',
        'exp輸入保留原softmax減去每列最大值的前處理；這與抬高近似曲線的常數修正不同。前處理不在證明範圍內。',
        '每設定8次正式值，每次新程序先暖機一次。YC先跑及TH先跑各4次，兩種interval也交換先後。全部成功與較慢結果均保留。','',
        '| interval | 方法 | GELU表列數 | exp表列數 | 電路列數 | 時間中位秒 | 時間範圍秒 | 記憶體峰值中位MiB | 記憶體最高MiB |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for m in measurements:
        label='YC對照' if m['method']=='H_uniform' else 'TH頭尾＋熱區'
        lines.append(f"| {m['interval']} | {label} | {m['gelu_rows']} | {m['exp_rows']} | {m['domain_rows']} | {m['median_seconds']:.4f} | {m['min_seconds']:.4f}–{m['max_seconds']:.4f} | {m['median_peak_rss_mib']:.2f} | {m['max_peak_rss_mib']:.2f} |")
    lines+=['','同一輪TH相對YC的時間差：','',
        '| interval | 八組配對時間差的中位數 | TH較慢次數 | YC先跑時平均差 | TH先跑時平均差 |','|---|---:|---:|---:|---:|']
    for c in comparisons:
        lines.append(f"| {c['interval']} | {c['median_paired_time_change_percent']:+.2f}% | {c['th_slower_pairs']}/8 | {c['order_subgroups']['YC_TH']:+.2f}% | {c['order_subgroups']['TH_YC']:+.2f}% |")
    lines+=['','時間只計create_proof至finalize，排除setup/keygen/準備/驗證/寫檔。記憶體為整個程序在產生證明期間的RSS，目標每1ms抽樣；含參數、金鑰、輸入及配置器保留用量，不保證瞬時峰值。',
        '本輪加入exp並改成兩張獨立係數表，和上一輪GELU-only通用電路不同。不能將這輪直接當成原4%差距的完全同設定重現；舊結果另存且不混算。',
        '兩方法精度倍率相同，不代表逐點輸出或近似誤差相同。本輪不重新評估模型品質，不是完整softmax或GPT-2證明。',
        '4份正確性證明、32份暖機及32份正式證明均由另一程序驗證。全部整數輸出及邊界相鄰刻度與獨立Fraction公式/舊輸出核對；16種原竄改及兩種函數的6種路由竄改拒絕通過。','']
    (out/'RESULTS.md').write_text('\n'.join(lines))
    return summary


def main(out):
    out=out.resolve();out.mkdir(exist_ok=False)
    for name in ['source','cases','params']:(out/name).mkdir()
    paths=[SOURCE,Path(__file__),ROOT/'scripts/thesis_comparison/benchmark_large_inputs.py',
        ROOT/'scripts/thesis_comparison/prove.py',ROOT/'scripts/thesis_comparison/numerics.py',
        ROOT/'scripts/gelu_proof_bench/Cargo.toml',ROOT/'scripts/gelu_proof_bench/Cargo.lock']
    hashes={str(p):sha(p) for p in paths+[SAMPLE,PRIOR/'params/k14.bin']}
    for p in paths:shutil.copyfile(p,out/'source'/p.name)
    shutil.copyfile(PRIOR/'params/k14.bin',out/'params/k14.bin')
    raw=np.load(SAMPLE);pools={1:[],2:[]}
    for i in range(12):
        pools[1].extend(np.rint(raw[f'gelu_{i}'].reshape(-1).astype(np.float64)*2048).astype(np.int64).tolist())
        valid=raw[f'valid_{i}'];scores=raw[f'scores_{i}'].astype(np.float64)
        q=np.rint(np.where(valid,scores,0)*2048).astype(np.int64)
        maximum=np.max(np.where(valid,q,np.iinfo(np.int64).min),axis=-1,keepdims=True)
        pools[2].extend((q-maximum)[valid].tolist())
    selected=[];selections={}
    for kind in [1,2]:
        indices=np.linspace(0,len(pools[kind])-1,5000,dtype=np.int64).tolist()
        assert len(set(indices))==5000
        selected.extend((kind,pools[kind][i]) for i in indices)
        selections[str(kind)]=dict(pool_count=len(pools[kind]),indices=indices)
    save(out/'input_selection.json',dict(source_sha256=sha(SAMPLE),rule='5000 evenly spaced distinct original positions per function; natural repeated values preserved',selections=selections,selected=selected))
    entries=[]
    for h in [0.5,0.25]:
        for method in ['H_uniform','HR_tails']:
            name=f'{method}_h{h:g}';cells=[];outputs={};counts={}
            for kind,tag in [('gelu',1),('exp',2)]:
                p=TABLES/f'{kind}_{name}.json';hashes[str(p)]=sha(p)
                data=read(p);counts[kind]=len(data['cells'])
                assert all(c.get('exp_constant_adjustment_units',0)==0 for c in data['cells'])
                if kind=='exp' and method=='HR_tails':
                    assert data['cells'][0]['coefficients']==[0,0,0,0]
                    assert data['cells'][0]['left']+data['cells'][0]['width']==-8*2048
                cells.extend({k:c[k] for k in ['kind','left','width','coefficients','left_value','right_value']} for c in data['cells'])
                p=TABLES/f'{kind}_{name}_outputs.npy';hashes[str(p)]=sha(p);outputs[tag]=np.load(p)
            inputs=[statement(cells,k,x) for k,x in selected];boundary=[]
            for kind in [1,2]:
                group=[c for c in cells if c['kind']==kind];lo=group[0]['left'];hi=group[-1]['left']+group[-1]['width']
                assert all(a['left']+a['width']==b['left'] and a['right_value']==b['left_value'] for a,b in zip(group,group[1:]))
                points=sorted({x for c in group for edge in [c['left'],c['left']+c['width']] for x in [edge-1,edge,edge+1] if lo<=x<=hi})
                these=[statement(cells,kind,x) for x in points];boundary.extend(these)
                for item in [r for r in inputs if r['kind']==kind]+these:
                    c=next(c for c in group if c['left']<=item['x']<=c['left']+c['width'])
                    assert independent_y(c,item['x'])==item['y']==int(outputs[kind][item['x']-lo])
                    if kind==2:assert item['y']>=0
            case=dict(id=name,cells=cells,inputs=inputs,boundary_inputs=[])
            save(out/'cases'/f'{name}.json',case)
            check=dict(case,inputs=inputs[:8]+inputs[5000:5008],boundary_inputs=boundary)
            save(out/'cases'/f'{name}_check.json',check)
            entries.append(dict(id=name,method=method,interval=h,gelu_rows=counts['gelu'],exp_rows=counts['exp'],
                case_sha256=sha(out/'cases'/f'{name}.json'),check_sha256=sha(out/'cases'/f'{name}_check.json'),boundary_count=len(boundary)))
    order=[]
    for turn in range(1,9):
        for h in ([0.5,0.25] if turn%2 else [0.25,0.5]):
            yc_first=(turn%2==1)==(h==0.5)
            methods=['H_uniform','HR_tails'] if yc_first else ['HR_tails','H_uniform']
            for method in methods:order.append(dict(round=turn,interval=h,method=method,id=f'{method}_h{h:g}',pair_order='YC_TH' if yc_first else 'TH_YC'))
    plan=dict(created_date='2026-11-18',scope='One circuit, GELU and exp in independent coefficient tables, 5000 inputs each',
        supersedes_pending_gelu_only_repeat=True,prior_results=str(PRIOR),prior_results_pooled=False,
        precision=dict(input=2048,coefficients=262144,output=2048),exp_constant_shifts=0,
        rounds=8,threads=4,warmups_per_process=1,formal_per_process=1,fresh_process_each=True,
        range_table_rows=16,digit_bits=4,k=14,rows=16384,
        timing='create_proof through finalize; unchanged warmup and memory sampler',
        memory='Whole-process peak sampled RSS during proof, 1ms target; report both median of peaks and maximum, never equate to pure table size',
        statistics='Pair TH with YC in same round/interval. Report all raw, median times, paired ratios, direction counts, order subgroups. Secondary paired-log bootstrap 20000 seed 20261118 and exact sign count are descriptive only.',
        exclusions='No result-based exclusions, retries, or early stop. Failures retained and stop the batch.',
        diagnosis='Reproduction first; no circuit/precision tuning during timing. Original single-function 4% is a historical reference, not directly retested by this modified scope.',
        minimize_skipped='User explicitly fixes input count and precision; reducing them would answer a different question.',
        binary_sha256=sha(BINARY),source_hashes=hashes,entries=entries,order=order,
        parameter_sha256=sha(out/'params/k14.bin'),environment=dict(platform=platform.platform(),machine=platform.machine()),
        before_system=system_snapshot())
    save(out/'plan.json',plan);(out/'plan.sha256').write_text(sha(out/'plan.json')+'\n')
    save(out/'preparation_validation.json',dict(passed=True,integer_outputs_checked=40000,all_boundary_neighbours_checked=True,independent_fraction_and_archived_outputs_match=True,all_cases_share_function_and_input_sequence=True,exp_constant_shift_absent=True,independent_tables=2))
    print('Frozen: 4 cases, 5000 GELU + 5000 exp, two independent tables, 8 paired rounds.',flush=True)
    env=dict(os.environ,RAYON_NUM_THREADS='4',RANGE_DIGIT_BITS='4')
    def call(args,log):
        with log.open('a') as f:subprocess.run([str(BINARY),*map(str,args)],check=True,env=env,stdout=f,stderr=subprocess.STDOUT)
    for e in entries:
        name=e['id'];target=out/f'correctness_{name}';log=out/f'correctness_{name}.log'
        call(['prove',out/'cases'/f'{name}_check.json',target],log)
        call(['verify',target/'public.json',target],log)
        assert read(target/'independent_verification.json')['passed']
        print(f'Correctness {name}: independent proof, boundaries and routing checks passed.',flush=True)
    results=[]
    for task in order:
        name=task['id'];e=next(e for e in entries if e['id']==name)
        case=out/'cases'/f'{name}.json';assert sha(case)==e['case_sha256'] and sha(BINARY)==plan['binary_sha256']
        target=out/f"round_{task['round']}_{name}";log=out/f"round_{task['round']}_{name}.log"
        before=system_snapshot()
        call(['bench',case,target,out/'params'],log)
        call(['verify_timing',target],log)
        r=read(target/'timing.json');assert r['inputs']==10000 and r['k']==14 and r['independent_coefficient_tables']==2
        assert r['gelu_table_rows']==e['gelu_rows'] and r['exp_table_rows']==e['exp_rows']
        assert read(target/'independent_verification.json')['passed']
        for t in r['trials']:
            trace=read(target/f"trial_{t['trial']}_rss.json")
            assert trace[0][0]==0 and trace[-1][0]==t['seconds']
            assert all(a[0]<=b[0] for a,b in zip(trace,trace[1:]))
            assert max(v for _,v in trace)==t['peak_rss_bytes']
            assert max(b[0]-a[0] for a,b in zip(trace,trace[1:]))==t['max_sampling_gap_seconds']
            assert t['verified'] and t['wrong_output_rejected']
        r.update(task,directory=target.name,system_before=before,system_after=system_snapshot())
        results.append(r);save(out/'raw_timings.json',results)
        t=r['trials'][1]
        print(f"{len(results)}/32 round {task['round']} {name}: {t['seconds']:.4f}s, {t['peak_rss_bytes']/2**20:.2f} MiB",flush=True)
    assert all(sha(Path(p))==h for p,h in hashes.items()) and sha(BINARY)==plan['binary_sha256']
    assert sha(out/'params/k14.bin')==plan['parameter_sha256']
    summary=summarize(out,plan,results)
    save(out/'completion_validation.json',dict(passed=True,proofs=68,all_formal_and_warmup_proofs_independently_verified=True,
        old_sources_unchanged=True,all_memory_traces_recomputed=True,plan_sha256=sha(out/'plan.json')))
    save(out/'artifact_hashes.json',{str(p.relative_to(out)):sha(p) for p in out.rglob('*') if p.is_file() and p.name!='artifact_hashes.json'})
    print(json.dumps(summary['comparisons'],ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('output',type=Path);main(parser.parse_args().output)
