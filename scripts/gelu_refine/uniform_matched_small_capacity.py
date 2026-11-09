"""Matched-error uniform Hermite/Phi comparison with table-dominated domains.

prepare OUTPUT; check OUTPUT; run OUTPUT; report OUTPUT.
Eight position-balanced rounds; four inputs/proof; common base-4 range checks.
"""
import argparse
import csv
import itertools
import json
import math
import os
from pathlib import Path
import platform
import shutil
import statistics
import subprocess

from hermite_small_table_capacity import now, sha, read, save, command

ROOT=Path(__file__).resolve().parents[2]
PACKAGE=ROOT/'scripts/gelu_proof_bench'
RUST=PACKAGE/'src/bin/uniform_matched_small_bench.rs'
BINARY=PACKAGE/'target/release/uniform_matched_small_bench'
HELPER=ROOT/'scripts/gelu_refine/hermite_small_table_capacity.py'
S,C=1<<24,1<<40
VARIANTS={'H1':4,'H05':5,'PL48':6,'PL192':8}
SOURCES={
    'H1':ROOT/'output/gelu-phi18-hermite-proof-2026-11-02/H1.json',
    'H05':ROOT/'output/gelu-phi18-hermite-proof-2026-11-02/H05.json',
    'PL48':ROOT/'output/gelu-phi-linear-proof-pair-2026-11-02/PL48.json',
    'PL192':ROOT/'output/gelu-phi192-hermite-proof-2026-11-03/PL192.json',
}
ACCURACY={
    'loose':ROOT/'output/gelu-phi-linear-proof-pair-2026-11-02/accuracy_reference.json',
    'tight':ROOT/'output/gelu-phi192-hermite-proof-2026-11-03/accuracy_reference.json',
}


def frozen(out):
    assert sha(out/'plan.json')==(out/'plan.sha256').read_text().strip()
    for rel,digest in read(out/'input_freeze.json').items():assert sha(out/rel)==digest,rel


def prepare(out):
    assert not out.exists(),'Use a new directory.'
    out.mkdir(parents=True)
    for name in ['checks','logs','accuracy_source']:(out/name).mkdir()
    cases={}
    for name,p in SOURCES.items():
        shutil.copy2(p,out/f'{name}.json');cases[name]=read(p)
    assert all(a['inputs']==cases['H1']['inputs'] for a in cases.values())
    assert len(cases['H1']['inputs'])==16384
    accuracy={}
    for label,p in ACCURACY.items():
        ref=read(p);assert sha(ref['source'])==ref['source_sha256']
        shutil.copy2(p,out/'accuracy_source'/f'{label}.json')
        for row in ref['cases']:
            name={('hermite3',6):'H1',('hermite3',12):'H05',('phi_linear_times_x',48):'PL48',('phi_linear_times_x',192):'PL192'}[(row['method'],row['cells'])]
            assert row['scope']==[-4.,2.]
            accuracy[name]=row
    assert accuracy['PL48']['max_abs']<accuracy['H1']['max_abs'] and accuracy['PL48']['mean_abs']<accuracy['H1']['mean_abs']
    assert accuracy['PL192']['max_abs']<accuracy['H05']['max_abs'] and accuracy['PL192']['mean_abs']<accuracy['H05']['mean_abs']
    save(out/'accuracy_reference.json',accuracy)
    names=list(VARIANTS)
    orders=[[0,1,3,2],[1,2,0,3],[2,3,1,0],[3,0,2,1]]
    orders+= [list(reversed(r)) for r in orders.copy()]
    schedule=[dict(round=i,order=[names[j] for j in r]) for i,r in enumerate(orders,1)]
    for name in names:
        assert all(sum(r['order'][pos]==name for r in schedule)==2 for pos in range(4))
    for a,b in itertools.combinations(names,2):assert sum(r['order'].index(a)<r['order'].index(b) for r in schedule)==4
    plan=dict(created_at=now(),scope=[-4,2],batch_size=4,input_pool=16384,variants=VARIANTS,
        pairs=[['H1','PL48'],['H05','PL192']],rounds=schedule,
        accuracy_gate='Phi final x*Phi interpolation must meet both maximum and uniform-mean absolute GELU-error limits of its paired Hermite reference. Not equal errors or globally minimal cells.',
        ranges='Each original byte is four base-4 digits in 0..3. Local coordinate keeps exactly 24-shift bits; high digit directly looked up in 0..1 or 0..3. Output keeps signed 48-bit bound, remainder 72 bits for Hermite/48 for Phi.',
        batch_selection='batch_id=(i*256+(round-1)*7)%4096, i=0..15, same for all variants.',
        common_scales=dict(input=S,coefficient_and_output=C),rounding='unchanged coefficients; exact integer numerator; one final floor',
        time='create_proof through transcript.finalize; excludes keygen, witness creation, verification, writes',
        memory='Whole process RSS sampled during proving, target 1ms plus endpoints; includes input pool, keys, params and bookkeeping.',
        measured_proofs_per_session=16,warmups_per_session=1,threads=4,
        formal_proofs=512,total_proofs=544,
        statistics='Median of eight session mean proof times; maximum and median of eight session RSS peaks; all paired ratios retained.',
        scope_of_measurement='128 measured proofs/512 input evaluations per variant. All 16,384 inputs receive independent integer/high-precision output checks. No full 4,096-proof sweep or extrapolated total.',
        isolation='One measurement process at a time; fresh process per variant/session; machine not exclusive.',
        same_backend='PSE Halo2 v0.3.0, BN254 KZG SHPLONK, common executable and downsized common parameters.',
        previous_results='All four variants remeasured; no old timings mixed into this comparison.',
        no_new_model_or_curve_configuration=True)
    save(out/'plan.json',plan);(out/'plan.sha256').write_text(sha(out/'plan.json')+'\n')
    save(out/'input_freeze.json',{p.name:sha(p) for p in [*(out/f'{n}.json' for n in names),out/'accuracy_reference.json']})
    protected=[p for p in (PACKAGE/'src').rglob('*.rs') if p!=RUST]
    protected += [PACKAGE/'Cargo.toml',PACKAGE/'Cargo.lock',HELPER,ROOT/'scripts/gelu_refine/small_table_capacity.py']
    protected += list(SOURCES.values())+list(ACCURACY.values())
    save(out/'protected_files.json',{str(p):sha(p) for p in protected})
    print('Frozen four-method, eight-round experiment:',out,flush=True)


def check(out):
    import mpmath as mp
    frozen(out);mp.mp.dps=90
    phi=lambda x:mp.erfc(-x/mp.sqrt(2))/2
    gelu=lambda x:x*phi(x)
    derivative=lambda x:phi(x)+x*mp.exp(-x*x/2)/mp.sqrt(2*mp.pi)
    xs=read(out/'H1.json')['inputs']
    truth=[gelu(mp.mpf(x)/S) for x in xs]
    results={}
    assert {sum(d*4**i for i,d in enumerate(ds)) for ds in itertools.product(range(4),repeat=4)}==set(range(256))
    for name in VARIANTS:
        a=read(out/f'{name}.json');w=a['width_units'];h=mp.mpf(w)/S;factored=name.startswith('PL')
        assert a['inputs']==xs and a['input_scale']==S and a['coefficient_scale']==C
        for j,co in enumerate(a['coefficients']):
            left=mp.mpf(-4)+j*h
            if factored:expected=[phi(left),(phi(left+h)-phi(left))/h]
            else:
                f0,f1=gelu(left),gelu(left+h);d0,d1=derivative(left),derivative(left+h)
                expected=[f0,d0,3*(f1-f0)/h**2-(2*d0+d1)/h,2*(f0-f1)/h**3+(d0+d1)/h**2]
            assert co==[int(mp.nint(C*v)) for v in expected]
        for inputs,outputs in [(a['inputs'],a['expected_outputs']),(a['boundary_inputs'],a['boundary_outputs'])]:
            assert len(inputs)==len(outputs)
            for x,y in zip(inputs,outputs):
                j=min((x+4*S)//w,len(a['coefficients'])-1);t=x+4*S-j*w;co=a['coefficients'][j]
                numerator=x*(co[0]*S+co[1]*t) if factored else sum(v*t**i*S**(3-i) for i,v in enumerate(co))
                assert numerator//S**(2 if factored else 3)==y
        errors=[abs(mp.mpf(y)/C-ref) for y,ref in zip(a['expected_outputs'],truth)]
        results[name]=dict(coefficient_rows=len(a['coefficients']),coefficient_check_dps=90,
            outputs_checked=16384,boundary_outputs_checked=len(a['boundary_inputs']),byte_equivalence=True,
            sample_max_abs=float(max(errors)),sample_mean_abs=float(mp.fsum(errors)/len(errors)),
            source_case_sha256=sha(out/f'{name}.json'))
        command([BINARY,'check',out/f'{name}.json',out/f'checks/{name}.json'],out/f'logs/check_{name}.log')
        assert read(out/f'checks/{name}.json')['passed']
        print('PASS:',name,'coefficients, all outputs, boundaries and circuit checks.',flush=True)
    for h,p in [('H1','PL48'),('H05','PL192')]:
        assert results[p]['sample_max_abs']<results[h]['sample_max_abs']
        assert results[p]['sample_mean_abs']<results[h]['sample_mean_abs']
    save(out/'checks/independent_python.json',dict(passed=True,cases=results,paired_fixed_sample_error_gates_passed=True))
    if not (out/'params').exists():
        command([BINARY,'params',ROOT/'output/gelu-hermite-remez-proof-benchmark-2026-11-02/params/k15.bin',out/'params'],out/'logs/params.log')
    save(out/'checks/complete.json',dict(passed=True,source_sha256=sha(RUST),binary_sha256=sha(BINARY),
        params={str(p.relative_to(out)):sha(p) for p in (out/'params').glob('*.bin')}))


def run(out):
    frozen(out);ch=read(out/'checks/complete.json')
    assert ch['passed'] and ch['source_sha256']==sha(RUST) and ch['binary_sha256']==sha(BINARY)
    assert not (out/'execution_freeze.json').exists() and not (out/'runs').exists()
    for p,digest in read(out/'protected_files.json').items():assert sha(p)==digest,p
    (out/'source').mkdir()
    for p in [RUST,Path(__file__),HELPER,PACKAGE/'Cargo.toml',PACKAGE/'Cargo.lock']:shutil.copy2(p,out/'source'/p.name)
    freeze=dict(created_at=now(),binary_sha256=sha(BINARY),source_sha256=sha(RUST),driver_sha256=sha(__file__),helper_sha256=sha(HELPER),
        plan_sha256=sha(out/'plan.json'),params=ch['params'],platform=platform.platform(),threads=4,
        cpu=subprocess.check_output(['sysctl','-n','machdep.cpu.brand_string'],text=True).strip())
    save(out/'execution_freeze.json',freeze);(out/'runs').mkdir();progress=[]
    for rd in read(out/'plan.json')['rounds']:
        directory=out/'runs'/f'round_{rd["round"]:02}';directory.mkdir()
        for name in rd['order']:
            assert sha(BINARY)==freeze['binary_sha256']
            for rel,digest in freeze['params'].items():assert sha(out/rel)==digest
            k=VARIANTS[name];obs=dict(started_at=now(),load_before=list(os.getloadavg()))
            print(f'START round {rd["round"]} {name}',flush=True)
            command([BINARY,'measure',out/f'{name}.json',directory/name,out/f'params/k{k}.bin',k,'paired',rd['round']],
                    out/'logs'/f'round_{rd["round"]:02}_{name}.log')
            obs.update(ended_at=now(),load_after=list(os.getloadavg()));save(directory/name/'host_observations.json',obs)
            r=read(directory/name/'results.json')
            assert r['all_verified'] and r['batch_size']==4 and r['measured_proofs']==16
            print(f'DONE {name}: {r["mean_proof_seconds"]*1000:.3f} ms, {r["peak_proving_resident_bytes"]/2**20:.3f} MiB',flush=True)
            progress.append(dict(round=rd['round'],variant=name,result=str((directory/name/'results.json').relative_to(out))))
            save(out/'progress.json',dict(completed=len(progress),expected=32,runs=progress))
    save(out/'run_complete.json',dict(all_completed=True,runs=progress,completed_at=now()))


def sci(v):
    exponent=math.floor(math.log10(abs(v))) if v else 0
    return f'{v/10**exponent:.6f} × 10^{exponent}'


def report(out):
    frozen(out);complete=read(out/'run_complete.json');freeze=read(out/'execution_freeze.json')
    assert complete['all_completed'] and len(complete['runs'])==32
    assert sha(RUST)==freeze['source_sha256'] and sha(BINARY)==freeze['binary_sha256'] and sha(__file__)==freeze['driver_sha256']
    assert sha(HELPER)==freeze['helper_sha256']
    for p,digest in read(out/'protected_files.json').items():assert sha(p)==digest,p
    accuracy=read(out/'accuracy_reference.json');checked=read(out/'checks/independent_python.json')['cases']
    data={};flat=[];count=0;maxgap=0
    for entry in complete['runs']:
        p=out/entry['result'];r=read(p);formal=[]
        assert r['batch_size']==4 and r['range_table_rows']==4 and r['k']==VARIANTS[entry['variant']]
        for tr in r['trials']:
            assert tr==read(p.parent/f'trial_{tr["trial"]:04}.json') and tr['verified']
            trace=read(p.parent/f'trial_{tr["trial"]:04}_memory.json')
            assert trace[0]['seconds']==0 and trace[-1]['seconds']==tr['proving_seconds']
            assert max(t['resident_bytes'] for t in trace)==tr['peak_proving_resident_bytes'] and len(trace)==tr['memory_samples']
            gaps=[y['seconds']-x['seconds'] for x,y in zip(trace,trace[1:])];assert min(gaps)>=0
            gap=max(gaps);assert math.isclose(gap,tr['max_sampling_gap_seconds'],abs_tol=1e-12)
            assert (p.parent/f'trial_{tr["trial"]:04}.proof').stat().st_size==tr['proof_bytes']
            count+=1
            if not tr['warmup']:
                formal.append(tr);flat.append(dict(round=entry['round'],variant=entry['variant'],**tr));maxgap=max(maxgap,gap)
        assert len(formal)==16
        assert [t['batch_id'] for t in formal]==[(i*256+(entry['round']-1)*7)%4096 for i in range(16)]
        assert math.isclose(sum(t['proving_seconds'] for t in formal)/16,r['mean_proof_seconds'],abs_tol=1e-12)
        assert max(t['peak_proving_resident_bytes'] for t in formal)==r['peak_proving_resident_bytes']
        data[(entry['round'],entry['variant'])]=r
    assert count==544 and len(flat)==512
    summary={}
    for name in VARIANTS:
        rs=[data[(i,name)] for i in range(1,9)];r=rs[0]
        keys=['k','domain_rows','advice_columns','fixed_columns','lookup_arguments','constraint_degree','extended_domain_rows','table_rows','range_table_rows']
        assert all(all(v[k]==r[k] for k in keys) for v in rs)
        summary[name]=dict(**{k:r[k] for k in keys},cells=accuracy[name]['cells'],interval=accuracy[name]['width'],
            median_mean_proof_seconds=statistics.median(v['mean_proof_seconds'] for v in rs),
            max_rss_mib=max(v['peak_proving_resident_bytes'] for v in rs)/2**20,
            median_peak_rss_mib=statistics.median(v['peak_proving_resident_bytes'] for v in rs)/2**20,
            ideal_max_abs=accuracy[name]['max_abs'],ideal_mean_abs=accuracy[name]['mean_abs'],
            sample_max_abs=checked[name]['sample_max_abs'],sample_mean_abs=checked[name]['sample_mean_abs'],
            raw_coefficient_bytes=accuracy[name]['raw_coefficients_64bit_bytes'])
        ch=read(out/f'checks/{name}.json');reserved=ch['blinding_factors']+1
        assert r['table_rows']>max(4,4) and r['table_rows']<=r['domain_rows']-reserved
        assert r['table_rows']>r['domain_rows']//2-reserved
    comparisons={};paired=[]
    for h,p in [('H1','PL48'),('H05','PL192')]:
        a,b=summary[p],summary[h]
        assert a['ideal_max_abs']<=b['ideal_max_abs'] and a['ideal_mean_abs']<=b['ideal_mean_abs']
        assert a['sample_max_abs']<=b['sample_max_abs'] and a['sample_mean_abs']<=b['sample_mean_abs']
        ratios=[]
        for i in range(1,9):
            pr,hr=data[(i,p)],data[(i,h)]
            ratio=pr['mean_proof_seconds']/hr['mean_proof_seconds'];ratios.append(ratio)
            paired.append(dict(round=i,phi=p,hermite=h,time_ratio_phi_over_hermite=ratio,
                phi_seconds=pr['mean_proof_seconds'],hermite_seconds=hr['mean_proof_seconds'],
                phi_rss_bytes=pr['peak_proving_resident_bytes'],hermite_rss_bytes=hr['peak_proving_resident_bytes']))
        comparisons[f'{p}_vs_{h}']=dict(
            accuracy_gate_passed=True,time_change_percent=100*(a['median_mean_proof_seconds']/b['median_mean_proof_seconds']-1),
            max_rss_change_percent=100*(a['max_rss_mib']/b['max_rss_mib']-1),
            median_pair_time_ratio=statistics.median(ratios),
            faster_rounds=sum(data[(i,p)]['mean_proof_seconds']<data[(i,h)]['mean_proof_seconds'] for i in range(1,9)),
            lower_rss_rounds=sum(data[(i,p)]['peak_proving_resident_bytes']<data[(i,h)]['peak_proving_resident_bytes'] for i in range(1,9)))
    save(out/'comparison_summary.json',dict(variants=summary,comparisons=comparisons,verified_proofs=count,measured_proofs=len(flat),
        max_sampling_gap_seconds=maxgap,old_sources_unchanged=True,all_accuracy_gates_passed=True,full_sweep_measured=False))
    for name,rows in [('raw_measurements.csv',flat),('paired_rounds.csv',paired)]:
        with (out/name).open('w') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    lines=['# 均勻Hermite與均勻Φ×x：同誤差門檻、小表格主導', '',
        '四組同輪重新實測；[-4,2]、每份4筆、4 threads、0～3 range table、相同S=2^24與C=2^40、完整選格與商餘數檢查。使用各自最小容量。', '',
        '| 方法 | 格數 | interval | 電路列數 | 每份4筆時間（ms） | 最高抽樣RSS（MiB） | 原始係數bytes |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for name,r in summary.items():
        lines.append(f'| {name} | {r["cells"]} | {r["interval"]} | {r["domain_rows"]} | {1000*r["median_mean_proof_seconds"]:.4f} | {r["max_rss_mib"]:.4f} | {r["raw_coefficient_bytes"]} |')
    lines+=['','時間為每輪16份平均後，取八輪中位；RSS為八輪證明期間整個程序最高抽樣值，不是純電路陣列、表格儲存或新增用量。每個版本每個位置出現兩次，所有兩兩先後順序各四次。', '',
        '| Φ方案相對Hermite | 時間變化 | 最高RSS變化 | Φ較快輪數 | Φ的RSS較低輪數 |',
        '|---|---:|---:|---:|---:|']
    for name,r in comparisons.items():
        lines.append(f'| {name} | {r["time_change_percent"]:+.3f}% | {r["max_rss_change_percent"]:+.3f}% | {r["faster_rounds"]}/8 | {r["lower_rss_rounds"]}/8 |')
    lines+=['','## GELU誤差：Φ已乘回x', '',
        '| 方法 | 理想曲線最大絕對誤差 | 理想曲線均勻平均絕對誤差 | 16,384量化輸入最大誤差 | 16,384量化輸入平均誤差 |',
        '|---|---:|---:|---:|---:|']
    for name,r in summary.items():
        lines.append(f'| {name} | {sci(r["ideal_max_abs"])} | {sci(r["ideal_mean_abs"])} | {sci(r["sample_max_abs"])} | {sci(r["sample_mean_abs"])} |')
    lines+=['','曲線平均為[-4,2]的絕對誤差積分除以6。理想曲線數值引用已核對指紋的既有數值分析，非嚴格區間證書；本次90位重新核對所有係數與全部量化樣本的最終GELU誤差。Φ在兩組配對的兩項理想曲線門檻及兩項樣本誤差皆較小；這是符合相同上限，不是誤差完全相等，也未搜尋全域最少格數。', '',
        '## 實際電路與驗證', '',
        '| 方法 | 運算欄位 | 固定欄位 | lookup檢查 | 係數表含停用列 | 範圍表列數 |',
        '|---|---:|---:|---:|---:|---:|']
    for name,r in summary.items():
        lines.append(f'| {name} | {r["advice_columns"]} | {r["fixed_columns"]} | {r["lookup_arguments"]} | {r["table_rows"]} | 4 |')
    lines+=['',
        '- 使用同一份執行檔與共同參數縮小後的k4/k5/k6/k8檔，保留舊程式與數據。四組最高約束次數皆5。',
        '- 同一套base-4整數範圍證明；Phi分別只需21／19-bit局部座標和48-bit餘數，Hermite需要24／23-bit局部座標和72-bit餘數。沒有為湊相同欄位而加入無用計算。',
        '- Python/Rust逐筆核對全部16,384輸出；四組19／37／145／577個邊界，選格、端點、偽造係數、非整數／超範圍digit、商餘數與公開值的錯誤拒絕檢查通過；整數式無模數繞回。',
        f'- 共{count}份proof全驗證通過，含32暖機、512正式；每組128正式份、512筆輸入。未實跑每組4,096份完整資料證明，不回報推估總時間。',
        f'- RSS目標1ms抽樣，最大實際間隔{maxgap*1000:.3f}ms；可能漏掉短暫尖峰，整個程序也包含配置器保留空間與量測資料。本機非獨占。',
        '- 此結論限這兩組誤差門檻、每份4筆、表格主導的Halo2電路；不能外推到大批次、所有ZKP後端或等格數比較。',
        '- 沒有新增模型PPL/top-1實驗，也沒有改動近似曲線或正式模型雙總覽。', '']
    (out/'RESULTS.md').write_text('\n'.join(lines))
    save(out/'validation.json',dict(passed=True,verified_proofs=count,measured_proofs=len(flat),old_sources_unchanged=True,
        all_trace_peaks_recomputed=True,all_accuracy_gates_passed=True,all_minimum_domains_table_dominated=True,completed_at=now()))
    save(out/'artifact_hashes.json',{str(p.relative_to(out)):sha(p) for p in sorted(out.rglob('*')) if p.is_file() and p.name!='artifact_hashes.json'})
    print(json.dumps(dict(variants=summary,comparisons=comparisons),ensure_ascii=False,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('command',choices=['prepare','check','run','report']);p.add_argument('output',type=Path)
    args=p.parse_args();{'prepare':prepare,'check':check,'run':run,'report':report}[args.command](args.output.resolve())
