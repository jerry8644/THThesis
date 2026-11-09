"""Hermite table-dominated capacity: h=1/k4, h=1/k5 control, h=0.5/k5.

prepare OUTPUT; check OUTPUT; run OUTPUT; report OUTPUT.
Four inputs/proof; six balanced rounds, 16 measured proofs/session.
"""
import argparse
import csv
from datetime import datetime
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import platform
import shutil
import statistics
import subprocess
from zoneinfo import ZoneInfo

ROOT=Path(__file__).resolve().parents[2]
PACKAGE=ROOT/'scripts/gelu_proof_bench'
RUST=PACKAGE/'src/bin/hermite_small_table_bench.rs'
BINARY=PACKAGE/'target/release/hermite_small_table_bench'
BASE=ROOT/'output/gelu-phi18-hermite-proof-2026-11-02'
VARIANTS={'H1_k4':('H1',4),'H1_k5':('H1',5),'H05_k5':('H05',5)}
S,C=1<<24,1<<40


def now(): return datetime.now(ZoneInfo('Asia/Taipei')).isoformat()
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p): return json.loads(Path(p).read_text())
def save(p,v): Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n')


def command(args,log):
    with Path(log).open('w') as stream:
        result=subprocess.run(list(map(str,args)),stdout=stream,stderr=subprocess.STDOUT,
                              env={**os.environ,'RAYON_NUM_THREADS':'4'})
    assert result.returncode==0, f'Command failed: {log}'


def frozen_inputs(out):
    assert sha(out/'plan.json')==(out/'plan.sha256').read_text().strip()
    for rel,digest in read(out/'input_freeze.json').items(): assert sha(out/rel)==digest


def prepare(out):
    assert not out.exists(),'Use a new directory.'
    out.mkdir(parents=True)
    for name in ['checks','logs']: (out/name).mkdir()
    for name in ['H1','H05']: shutil.copy2(BASE/f'{name}.json',out/f'{name}.json')
    a,b=[read(out/f'{name}.json') for name in ['H1','H05']]
    assert a['inputs']==b['inputs'] and len(a['inputs'])==16384
    rounds=[dict(round=i,order=list(order)) for i,order in enumerate(itertools.permutations(VARIANTS),1)]
    plan=dict(created_at=now(),scope=[-4,2],variants=VARIANTS,batch_size=4,input_pool=16384,
        purpose='Make the actual 6/12 interpolation cells dominate the minimum domain.',
        batch_change_reason='A 16-input batch or a 16-row range table would force both variants to k5.',
        range_digit_table=[0,3],range_semantics='Each old byte equals d0+4*d1+16*d2+64*d3, all digits in 0..3.',
        local_bits={'H1':24,'H05':23},shifted_output_bits=48,remainder_bits=72,
        identical_layout='80 advice, 9 post-selector fixed, 73 lookup, degree 5 for both widths. The top local digit table has 0..3 for H1 and 0..1 for H05.',
        rounding='Same original coefficients, S=2^24, C=2^40, one final floor after exact cubic numerator.',
        expected_minimum_k={'H1':4,'H05':5},control='Same H1 circuit at k4 and k5.',rounds=rounds,
        measured_proofs_per_session=16,warmups_per_session=1,threads=4,
        batch_selection='batch_id=(i*256+(round-1)*7)%4096, i=0..15. Same IDs for all variants.',
        formal_proofs=288,total_proofs=306,
        proving_time='create_proof through transcript.finalize; excludes setup/keygen/witness construction/verification/writing.',
        memory='Entire process RSS during proving, target 1ms samples and endpoints; includes input pool, keys, params and measurement bookkeeping.',
        statistics='Per-round mean of 16 measured proof times, then median across six rounds; max and median of session peak RSS also retained.',
        scope_of_measurement='96 measured proofs per variant, 384 input evaluations per variant. All 16,384 archived outputs are checked separately in exact integer arithmetic. No full 4,096-proof sweep or extrapolated total is reported.',
        comparison_limit='Previous Phi experiment used 16 inputs/proof and 0..15 range digits; absolute per-proof values are not directly comparable.',
        no_new_model_or_approximation=True,no_previous_artifacts_changed=True)
    save(out/'plan.json',plan);(out/'plan.sha256').write_text(sha(out/'plan.json')+'\n')
    save(out/'input_freeze.json',{f'{name}.json':sha(out/f'{name}.json') for name in ['H1','H05']})
    protected=[p for p in (PACKAGE/'src').rglob('*.rs') if p!=RUST]
    protected += [PACKAGE/'Cargo.toml',PACKAGE/'Cargo.lock',ROOT/'scripts/gelu_refine/small_table_capacity.py']
    protected += [BASE/'H1.json',BASE/'H05.json',ROOT/'output/gelu-small-table-capacity-2026-11-03/artifact_hashes.json']
    save(out/'protected_files.json',{str(p):sha(p) for p in protected})
    print('Frozen plan:',out,flush=True)


def check(out):
    import mpmath as mp
    frozen_inputs(out);mp.mp.dps=90
    phi=lambda x:mp.erfc(-x/mp.sqrt(2))/2
    gelu=lambda x:x*phi(x)
    derivative=lambda x:phi(x)+x*mp.exp(-x*x/2)/mp.sqrt(2*mp.pi)
    checked={}
    for name in ['H1','H05']:
        a=read(out/f'{name}.json');w=a['width_units'];h=mp.mpf(w)/S
        for j,co in enumerate(a['coefficients']):
            left=mp.mpf(-4)+j*h
            f0,f1=gelu(left),gelu(left+h);d0,d1=derivative(left),derivative(left+h)
            expected=[f0,d0,3*(f1-f0)/h**2-(2*d0+d1)/h,2*(f0-f1)/h**3+(d0+d1)/h**2]
            assert co==[int(mp.nint(C*v)) for v in expected]
        for xs,ys in [(a['inputs'],a['expected_outputs']),(a['boundary_inputs'],a['boundary_outputs'])]:
            assert len(xs)==len(ys)
            for x,y in zip(xs,ys):
                j=min((x+4*S)//w,len(a['coefficients'])-1);t=x+4*S-j*w
                n=sum(v*t**i*S**(3-i) for i,v in enumerate(a['coefficients'][j]))
                assert n//S**3==y
        values={sum(d*4**i for i,d in enumerate(ds)) for ds in itertools.product(range(4),repeat=4)}
        assert values==set(range(256))
        command([BINARY,'check',out/f'{name}.json',out/f'checks/{name}.json'],out/f'logs/check_{name}.log')
        r=read(out/f'checks/{name}.json');assert r['passed']
        checked[name]=dict(coefficient_check_dps=90,coefficient_rows=len(a['coefficients']),
                          outputs_checked=len(a['inputs']),boundary_outputs_checked=len(a['boundary_inputs']),byte_equivalence=True)
    save(out/'checks/independent_python.json',dict(passed=True,cases=checked))
    if not (out/'params').exists():
        command([BINARY,'params',ROOT/'output/gelu-small-table-capacity-2026-11-03/params/k5.bin',out/'params'],out/'logs/params.log')
    save(out/'checks/complete.json',dict(passed=True,source_sha256=sha(RUST),binary_sha256=sha(BINARY),
        params={str(p.relative_to(out)):sha(p) for p in (out/'params').glob('*.bin')}))
    print('PASS: both widths, all archived outputs, boundaries, range attacks, minimum capacities.',flush=True)


def run(out):
    frozen_inputs(out);checks=read(out/'checks/complete.json')
    assert checks['passed'] and checks['source_sha256']==sha(RUST) and checks['binary_sha256']==sha(BINARY)
    assert not (out/'execution_freeze.json').exists() and not (out/'runs').exists()
    for p,digest in read(out/'protected_files.json').items(): assert sha(p)==digest
    (out/'source').mkdir()
    for p in [RUST,Path(__file__),PACKAGE/'Cargo.toml',PACKAGE/'Cargo.lock']: shutil.copy2(p,out/'source'/p.name)
    freeze=dict(created_at=now(),binary_sha256=sha(BINARY),source_sha256=sha(RUST),driver_sha256=sha(__file__),
        plan_sha256=sha(out/'plan.json'),params=checks['params'],platform=platform.platform(),threads=4,
        cpu=subprocess.check_output(['sysctl','-n','machdep.cpu.brand_string'],text=True).strip())
    save(out/'execution_freeze.json',freeze);(out/'runs').mkdir();progress=[]
    for rd in read(out/'plan.json')['rounds']:
        directory=out/'runs'/f'round_{rd["round"]:02}';directory.mkdir()
        for name in rd['order']:
            assert sha(BINARY)==freeze['binary_sha256']
            for rel,digest in freeze['params'].items(): assert sha(out/rel)==digest
            case,k=VARIANTS[name];obs=dict(started_at=now(),load_before=list(os.getloadavg()))
            print(f'START round {rd["round"]} {name}',flush=True)
            command([BINARY,'measure',out/f'{case}.json',directory/name,out/f'params/k{k}.bin',k,'paired',rd['round']],
                    out/'logs'/f'round_{rd["round"]:02}_{name}.log')
            obs.update(ended_at=now(),load_after=list(os.getloadavg()));save(directory/name/'host_observations.json',obs)
            result=read(directory/name/'results.json')
            assert result['all_verified'] and result['batch_size']==4 and result['measured_proofs']==16
            print(f'DONE {name}: {result["mean_proof_seconds"]*1000:.3f} ms, {result["peak_proving_resident_bytes"]/2**20:.3f} MiB',flush=True)
            progress.append(dict(round=rd['round'],variant=name,result=str((directory/name/'results.json').relative_to(out))))
            save(out/'progress.json',dict(completed=len(progress),expected=18,runs=progress))
    save(out/'run_complete.json',dict(all_completed=True,runs=progress,completed_at=now()))


def report(out):
    frozen_inputs(out);complete=read(out/'run_complete.json');freeze=read(out/'execution_freeze.json')
    assert complete['all_completed'] and len(complete['runs'])==18
    assert sha(RUST)==freeze['source_sha256'] and sha(BINARY)==freeze['binary_sha256'] and sha(__file__)==freeze['driver_sha256']
    for p,digest in read(out/'protected_files.json').items(): assert sha(p)==digest,p
    data={};flat=[];count=0;maxgap=0
    for entry in complete['runs']:
        p=out/entry['result'];r=read(p);formal=[]
        assert r['batch_size']==4 and r['range_table_rows']==4
        for tr in r['trials']:
            assert tr==read(p.parent/f'trial_{tr["trial"]:04}.json') and tr['verified']
            trace=read(p.parent/f'trial_{tr["trial"]:04}_memory.json')
            assert trace[0]['seconds']==0 and trace[-1]['seconds']==tr['proving_seconds']
            assert max(v['resident_bytes'] for v in trace)==tr['peak_proving_resident_bytes']
            assert len(trace)==tr['memory_samples']
            gap=max(y['seconds']-x['seconds'] for x,y in zip(trace,trace[1:]))
            assert math.isclose(gap,tr['max_sampling_gap_seconds'],abs_tol=1e-12)
            assert (p.parent/f'trial_{tr["trial"]:04}.proof').stat().st_size==tr['proof_bytes']
            count+=1
            if not tr['warmup']:
                formal.append(tr);flat.append(dict(round=entry['round'],variant=entry['variant'],**tr));maxgap=max(maxgap,gap)
        assert len(formal)==16
        assert [t['batch_id'] for t in formal]==[(i*256+(entry['round']-1)*7)%4096 for i in range(16)]
        assert math.isclose(sum(t['proving_seconds'] for t in formal)/16,r['mean_proof_seconds'],abs_tol=1e-12)
        data[(entry['round'],entry['variant'])]=r
    assert count==306 and len(flat)==288
    summary={}
    for name in VARIANTS:
        rs=[data[(i,name)] for i in range(1,7)];r=rs[0]
        keys=['k','domain_rows','advice_columns','fixed_columns','lookup_arguments','constraint_degree','extended_domain_rows','table_rows','range_table_rows']
        assert all(all(v[k]==r[k] for k in keys) for v in rs)
        summary[name]=dict(**{k:r[k] for k in keys},
            median_mean_proof_seconds=statistics.median(v['mean_proof_seconds'] for v in rs),
            max_rss_mib=max(v['peak_proving_resident_bytes'] for v in rs)/2**20,
            median_peak_rss_mib=statistics.median(v['peak_proving_resident_bytes'] for v in rs)/2**20)
    comparisons={}
    for first,second in [('H1_k4','H05_k5'),('H1_k4','H1_k5'),('H05_k5','H1_k5')]:
        a,b=summary[first],summary[second]
        comparisons[f'{first}_vs_{second}']=dict(
            time_change_percent=100*(a['median_mean_proof_seconds']/b['median_mean_proof_seconds']-1),
            max_rss_change_percent=100*(a['max_rss_mib']/b['max_rss_mib']-1),
            faster_rounds=sum(data[(i,first)]['mean_proof_seconds']<data[(i,second)]['mean_proof_seconds'] for i in range(1,7)),
            lower_rss_rounds=sum(data[(i,first)]['peak_proving_resident_bytes']<data[(i,second)]['peak_proving_resident_bytes'] for i in range(1,7)))
    save(out/'comparison_summary.json',dict(variants=summary,comparisons=comparisons,verified_proofs=count,
        measured_proofs=len(flat),max_sampling_gap_seconds=maxgap,old_sources_unchanged=True,full_sweep_measured=False))
    with (out/'raw_measurements.csv').open('w') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(flat[0]));writer.writeheader();writer.writerows(flat)
    lines=['# Hermite interval 1／0.5：小表格主導電路容量', '',
        '範圍[-4,2]；interval 1=6格、interval 0.5=12格。每份4筆，原byte範圍0～255改用四個0～3 digit驗證，所有原係數、量化尺度及最終整數輸出不變。', '',
        '原先每份16筆或16列範圍表會讓兩組都至少32列。這次共同改為每份4筆、4列範圍表，Hermite係數表（含停用列）分別7／13列，真正決定最低容量16／32列。每組另保留對齊欄位的最高局部digit表：H1為0～3、H05為0～1。', '',
        '| 版本 | interval | 插值格 | 電路列數 | 每份4筆時間（ms） | 最高抽樣RSS（MiB） |',
        '|---|---:|---:|---:|---:|---:|']
    for name,r in summary.items():
        lines.append(f'| {name} | {1 if name.startswith("H1_") else 0.5} | {6 if name.startswith("H1_") else 12} | {r["domain_rows"]} | {1000*r["median_mean_proof_seconds"]:.4f} | {r["max_rss_mib"]:.4f} |')
    lines+=['', '時間：各輪16份證明平均後，再取六輪中位數。記憶體：六輪證明期間整個程序最高抽樣RSS，含金鑰、參數、封存輸入與量測資料，不是表格大小或純新增用量。', '',
        '| 比較（前者相對後者） | 時間變化 | 最高RSS變化 | 較快輪數 | RSS較低輪數 |',
        '|---|---:|---:|---:|---:|']
    for name,r in comparisons.items():
        lines.append(f'| {name} | {r["time_change_percent"]:+.3f}% | {r["max_rss_change_percent"]:+.3f}% | {r["faster_rounds"]}/6 | {r["lower_rss_rounds"]}/6 |')
    lines+=['', '三組皆80運算欄位、9固定欄位、73 lookup、最高約束次數5。H1_k4與H1_k5是同一個電路的容量控制；H05_k5與H1_k5是在相同容量、欄位數下比較不同係數表及格寬。', '',
        '## 精準度與驗證', '',
        '- 90位獨立Hermite公式核對6／12格係數；Python與Rust對全部16,384筆及19／37個邊界輸出逐筆核對。',
        '- 所有byte的四個base-4 digit組合恰好覆蓋0～255；局部座標24／23 bits、帶偏移輸出48 bits與餘數72 bits均保留。',
        '- 正確邊界、改錯係數／選格／輸出、非整數與超範圍digit、偽造商餘數、錯誤公開值與損壞proof均檢查；有限體模數大於整數式上界。',
        f'- 主量測共{count}份proof全驗證通過，含18暖機與288正式。三種順序的全部六種排列各跑一次；每組每輪獨立程序、4 threads。',
        '- 本輪每組實際量96份證明，涵蓋384筆輸入；全部16,384筆完成的是整數輸出檢查，不是4,096份完整證明量測。未回報推估的整批總時間。',
        f'- RSS目標每1ms抽樣，最大實際間隔{maxgap*1000:.3f}ms，可能漏掉短暫尖峰。本機非獨占。',
        '- 前輪Phi為每份16筆、0～15 range table，本輪每份4筆、0～3 range table，不能直接以兩輪每份秒數宣稱Hermite或Phi較快。',
        '- 本輪沒有改近似曲線、沒有新增模型PPL；舊資料、程式與模型雙總覽不變。', '']
    (out/'RESULTS.md').write_text('\n'.join(lines))
    save(out/'validation.json',dict(passed=True,verified_proofs=count,measured_proofs=len(flat),
        all_memory_traces_recomputed=True,old_sources_unchanged=True,full_16384_outputs_checked=True,
        table_dominates_both_minimum_domains=True,completed_at=now()))
    save(out/'artifact_hashes.json',{str(p.relative_to(out)):sha(p) for p in sorted(out.rglob('*')) if p.is_file() and p.name!='artifact_hashes.json'})
    print(json.dumps(dict(variants=summary,comparisons=comparisons),ensure_ascii=False,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['prepare','check','run','report']);parser.add_argument('output',type=Path)
    args=parser.parse_args();{'prepare':prepare,'check':check,'run':run,'report':report}[args.command](args.output.resolve())
