"""Equal cell counts, identical uniform grids, four inputs per proof.

New experiment only; prepare/check/run/report never overwrite old experiments.
"""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import shutil
import statistics
import subprocess
from datetime import datetime
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = ROOT / 'scripts/gelu_proof_bench'
RUST = PACKAGE / 'src/bin/equal_cells_small_bench.rs'
BINARY = PACKAGE / 'target/release/equal_cells_small_bench'
SOURCE = ROOT / 'output/gelu-hermite-width-proof-2026-11-03/H05.json'
S, C = 1 << 24, 1 << 40
CASES = {'H05': (12, False, 5), 'PL12': (12, True, 5),
         'H025': (24, False, 5), 'PL24': (24, True, 5),
         'H0125': (48, False, 6), 'PL48': (48, True, 6)}
PAIRS = [('H05', 'PL12'), ('H025', 'PL24'), ('H0125', 'PL48')]


def now():
    return datetime.now(ZoneInfo('Asia/Taipei')).isoformat()


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def read(p):
    return json.loads(Path(p).read_text())


def save(p, value):
    Path(p).write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def command(args, log):
    with Path(log).open('w') as f:
        r = subprocess.run(list(map(str, args)), stdout=f, stderr=subprocess.STDOUT,
                           env={**os.environ, 'RAYON_NUM_THREADS': '4'})
    assert r.returncode == 0, f'Command failed; see {log}'


def frozen(out):
    assert sha(out/'plan.json') == (out/'plan.sha256').read_text().strip()
    for rel, digest in read(out/'input_freeze.json').items():
        assert sha(out/rel) == digest, rel


def evaluate(case, x):
    count = case['cells']
    j = min(((x+4*S)*count)//(6*S), count-1)
    t = (x+4*S)*count-j*6*S
    co = case['coefficients'][j]
    n = x*(co[0]*S+co[1]*t) if case['phi_factored'] else sum(v*t**i*S**(3-i) for i,v in enumerate(co))
    return n//S**case['degree'], j, t


def prepare(out):
    import mpmath as mp
    out.mkdir(exist_ok=True)
    assert not (out/'plan.json').exists()
    for n in ['checks', 'logs', 'source']:
        (out/n).mkdir(exist_ok=True)
    xs = read(SOURCE)['inputs']
    assert len(xs) == 16384 and all(-4*S <= x <= 2*S for x in xs)
    # Williams balanced order: each method occupies each position once;
    # every pair appears in each relative order three times.
    names = list(CASES)
    order = [0, 1, 5, 2, 4, 3]
    schedule = [dict(round=r+1, order=[names[(i+r)%6] for i in order]) for r in range(6)]
    for a in names:
        assert all(sum(rd['order'][pos] == a for rd in schedule) == 1 for pos in range(6))
        for b in names:
            if a != b:
                assert sum(rd['order'].index(a) < rd['order'].index(b) for rd in schedule) == 3
    plan = dict(created_at=now(), scope=[-4,2], batch_size=4, input_pool=16384,
        cases={n:dict(cells=m, phi_factored=f, expected_min_k=k) for n,(m,f,k) in CASES.items()},
        pairs=PAIRS, rounds=schedule, source_input_file=str(SOURCE), source_sha256=sha(SOURCE),
        accuracy_definition='integral[-4,2](abs(approximate GELU - x*Phi(x)))/6',
        accuracy_gate='Each pair uses identical uniform nodes and same number of cells (12/24/48); measure errors without an equal-error requirement.',
        exact_uniform_nodes='left_j=-4+6*j/M, never rounded to the input lattice',
        coordinate='T=M*(X+4*S)-6*S*j; t=T/S=M*(x-left_j); 0<=t<=6',
        coefficient_basis='polynomial in normalized t; Phi table [Phi(left),(Phi(right)-Phi(left))/6]',
        scales=dict(input=S, coefficient_and_output=C),
        arithmetic='nearest-even coefficients; exact integer numerator; one final floor; S^3 Hermite or S^2 Phi denominator',
        range_design='Common exact-uniform rational-grid design; base-4 digit tables; bounds on local coordinate, complementary gap, integer input, output, remainder. No dyadic-only specialization.',
        batch_selection='(i*256+(round-1)*7)%4096 for i=0..15; identical four-input batches across all six methods',
        threads=4, sessions=36, warmups_per_session=1, measured_proofs_per_session=16,
        measured_proofs=576, total_proofs=612,
        time='create_proof through transcript.finalize, excluding keygen/witness construction/verification/writes',
        memory='Highest sampled whole-process RSS during proving, 1ms target; includes keys, selected params, full input pool, retained allocations. Not pure table memory.',
        statistics='Median of six session mean proving times; max and median of six session peak RSS; paired directions retained.',
        isolation='Fresh process per method/session, sequential measurement; nonexclusive machine.',
        scope_note='This is a common generic exact-uniform implementation, not a fastest-possible specialized implementation. Only curve errors, no model PPL.',
        parameter_source=str(ROOT/'output/gelu-hermite-remez-proof-benchmark-2026-11-02/params/k15.bin'),
        old_data_preserved=True)
    save(out/'plan.json', plan)
    (out/'plan.sha256').write_text(sha(out/'plan.json')+'\n')
    save(out/'protected_files.json', {str(p):sha(p) for p in [SOURCE, PACKAGE/'Cargo.toml', PACKAGE/'Cargo.lock',
        *[p for p in (PACKAGE/'src').rglob('*.rs') if p != RUST]]})
    shutil.copy2(__file__, out/'source'/Path(__file__).name)
    mp.mp.dps = 100
    phi = lambda x: mp.erfc(-x/mp.sqrt(2))/2
    gelu = lambda x: x*phi(x)
    deriv = lambda x: phi(x)+x*mp.exp(-x*x/2)/mp.sqrt(2*mp.pi)
    truth = [gelu(mp.mpf(x)/S) for x in xs]
    checks = {}
    for name, (m, factored, _) in CASES.items():
        h = mp.mpf(6)/m
        coefficients = []
        ideal = []
        for j in range(m):
            l = mp.mpf(-4)+j*h
            if factored:
                co = [phi(l), (phi(l+h)-phi(l))/6]
            else:
                f0,f1 = gelu(l),gelu(l+h)
                d0,d1 = deriv(l),deriv(l+h)
                co = [f0, d0/m, (3*(f1-f0)/h**2-(2*d0+d1)/h)/m**2,
                      (2*(f0-f1)/h**3+(d0+d1)/h**2)/m**3]
            coefficients.append([int(mp.nint(C*v)) for v in co])
            ideal.append(co)
        assert all(-(1<<63) <= v < 1<<63 for co in coefficients for v in co)
        boundary = sorted({x for j in range(m+1) for z in [(-4*S*m+6*S*j)//m, -((-(-4*S*m+6*S*j))//m)] for x in [z-1,z,z+1] if -4*S<=x<=2*S})
        a = dict(id=name, cells=m, degree=2 if factored else 3, phi_factored=factored,
                 formula_kind='phi_linear_times_x' if factored else 'hermite3',
                 input_scale=S, coefficient_scale=C, width_units=6*S, normalized_width_units=6*S, normalized_coordinate=True,
                 coefficients=coefficients, inputs=xs, boundary_inputs=boundary)
        a['expected_outputs']=[evaluate(a,x)[0] for x in xs]
        a['boundary_outputs']=[evaluate(a,x)[0] for x in boundary]
        fixed_err=[]; round_err=[]
        for pos,x in enumerate(xs+boundary):
            y,j,t = evaluate(a,x)
            assert 0 <= j < m and 0 <= t <= 6*S and (t<6*S or (j==m-1 and x==2*S))
            tm = mp.mpf(t)/S
            l = mp.mpf(-4)+mp.mpf(6)*j/m
            u = tm/6
            if factored:
                direct = mp.mpf(x)/S*((1-u)*phi(l)+u*phi(l+h))
                basis = mp.mpf(x)/S*mp.fsum(v*tm**i for i,v in enumerate(ideal[j]))
            else:
                direct = (2*u**3-3*u**2+1)*gelu(l)+(u**3-2*u**2+u)*h*deriv(l)+(-2*u**3+3*u**2)*gelu(l+h)+(u**3-u**2)*h*deriv(l+h)
                basis = mp.fsum(v*tm**i for i,v in enumerate(ideal[j]))
            assert abs(direct-basis) < mp.mpf('1e-85')
            round_err.append(abs(mp.mpf(y)/C-direct))
            if pos < len(xs):
                fixed_err.append(mp.mpf(y)/C-truth[pos])
        bound = mp.mpf(4*7 if factored else 259)/(2*C)+mp.mpf(1)/C
        assert max(round_err) <= bound
        save(out/f'{name}.json', a)
        checks[name]=dict(passed=True, all_inputs_checked=len(xs), boundary_numeric_checks=len(boundary),
            coefficient_precision_digits=100, independent_endpoint_formula_checked=True,
            fixed_vs_ideal_max=float(max(round_err)), fixed_vs_ideal_bound=float(bound),
            sample_mean_abs=float(mp.fsum(map(abs,fixed_err))/len(xs)), sample_max_abs=float(max(map(abs,fixed_err))),
            case_sha256=sha(out/f'{name}.json'))
        print(name, 'prepared:',m,'cells;',len(boundary),'boundary points',flush=True)
    pair_checks={}
    for h,p in PAIRS:
        hc,pc=read(out/f'{h}.json'),read(out/f'{p}.json')
        assert hc['cells']==pc['cells'] and hc['inputs']==pc['inputs']
        assert hc['boundary_inputs']==pc['boundary_inputs']
        pair_checks[f'{p}_vs_{h}']=dict(same_cells=True,same_exact_uniform_nodes=True,
            same_inputs=True,same_boundary_inputs=True,cells=hc['cells'])
    save(out/'preparation_validation.json',dict(all_passed=True,cases=checks,pairs=pair_checks))
    save(out/'input_freeze.json',{p.name:sha(p) for p in [*(out/f'{n}.json' for n in CASES),out/'preparation_validation.json']})


def check(out):
    frozen(out)
    for name in CASES:
        path=out/'checks'/f'{name}.json'
        assert not path.exists()
        command([BINARY,'check',out/f'{name}.json',path],out/'logs'/f'check_{name}.log')
        a=read(path)
        assert a['passed'] and a['minimum_k']==CASES[name][2] and a['lower_k_rejected']
        print(name,'circuit checks passed; k=',a['minimum_k'],flush=True)
    assert not (out/'params').exists()
    command([BINARY,'params',read(out/'plan.json')['parameter_source'],out/'params'],out/'logs/params.log')
    save(out/'checks/complete.json',dict(passed=True,source_sha256=sha(RUST),binary_sha256=sha(BINARY),
        params={str(p.relative_to(out)):sha(p) for p in (out/'params').glob('*.bin')}))


def run(out):
    frozen(out)
    ch=read(out/'checks/complete.json');review=read(out/'review.json')
    assert ch['passed'] and review['ready_for_measurement'] and not review['blocking_issues_remaining']
    assert ch['source_sha256']==review['rust_source_sha256']==sha(RUST)
    assert ch['binary_sha256']==review['binary_sha256']==sha(BINARY)
    assert read(out/'accuracy.json')['passed']
    assert not (out/'execution_freeze.json').exists() and not (out/'runs').exists()
    for p,digest in read(out/'protected_files.json').items():assert sha(p)==digest,p
    for p in [RUST,Path(__file__),PACKAGE/'Cargo.toml',PACKAGE/'Cargo.lock']:
        shutil.copy2(p,out/'source'/p.name)
    freeze=dict(created_at=now(),binary_sha256=sha(BINARY),source_sha256=sha(RUST),driver_sha256=sha(__file__),
        plan_sha256=sha(out/'plan.json'),review_sha256=sha(out/'review.json'),accuracy_sha256=sha(out/'accuracy.json'),
        params=ch['params'],platform=platform.platform(),threads=4,
        cpu=subprocess.check_output(['sysctl','-n','machdep.cpu.brand_string'],text=True).strip(),
        source_snapshot={p.name:sha(p) for p in (out/'source').iterdir() if p.is_file()})
    save(out/'execution_freeze.json',freeze);(out/'runs').mkdir();records=[]
    for rd in read(out/'plan.json')['rounds']:
        directory=out/'runs'/f'round_{rd["round"]:02}';directory.mkdir()
        for name in rd['order']:
            frozen(out)
            assert sha(BINARY)==freeze['binary_sha256']
            for rel,digest in freeze['params'].items():assert sha(out/rel)==digest
            k=CASES[name][2]
            obs=dict(started_at=now(),load_before=list(os.getloadavg()))
            print(f'START round {rd["round"]} {name}',flush=True)
            command([BINARY,'measure',out/f'{name}.json',directory/name,out/f'params/k{k}.bin',k,'paired',rd['round']],
                    out/'logs'/f'round_{rd["round"]:02}_{name}.log')
            r=read(directory/name/'results.json')
            assert r['all_verified'] and r['measured_proofs']==16 and r['batch_size']==4 and r['k']==k
            print(f'DONE {name}: {r["mean_proof_seconds"]*1000:.2f} ms; {r["peak_proving_resident_bytes"]/2**20:.2f} MiB',flush=True)
            obs.update(ended_at=now(),load_after=list(os.getloadavg()));save(directory/name/'host_observations.json',obs)
            records.append(dict(round=rd['round'],variant=name,result=str((directory/name/'results.json').relative_to(out))))
            save(out/'run_progress.json',dict(completed=len(records),expected=36,runs=records))
    for p,digest in read(out/'protected_files.json').items():assert sha(p)==digest,p
    save(out/'run_complete.json',dict(passed=True,sessions=36,total_proofs=612,measured_proofs=576,runs=records))


def report(out):
    frozen(out);complete=read(out/'run_complete.json');assert complete['passed']
    accuracy=read(out/'accuracy.json');prep=read(out/'preparation_validation.json')['cases']
    data={};flat=[];proofs=0;maxgap=0
    for entry in complete['runs']:
        p=out/entry['result'];r=read(p)
        name=entry['variant'];rd=entry['round'];formal=[]
        assert r['batch_size']==4 and r['k']==CASES[name][2] and r['all_verified']
        for tr in r['trials']:
            assert tr==read(p.parent/f'trial_{tr["trial"]:04}.json') and tr['verified']
            trace=read(p.parent/f'trial_{tr["trial"]:04}_memory.json')
            assert trace[0]['seconds']==0 and trace[-1]['seconds']==tr['proving_seconds']
            assert max(t['resident_bytes'] for t in trace)==tr['peak_proving_resident_bytes']
            gaps=[b['seconds']-a['seconds'] for a,b in zip(trace,trace[1:])]
            assert min(gaps)>=0 and math.isclose(max(gaps),tr['max_sampling_gap_seconds'],abs_tol=1e-12)
            assert len(trace)==tr['memory_samples'] and (p.parent/f'trial_{tr["trial"]:04}.proof').stat().st_size==tr['proof_bytes']
            proofs+=1
            if not tr['warmup']:
                formal.append(tr);flat.append(dict(round=rd,variant=name,**tr));maxgap=max(maxgap,max(gaps))
        assert len(formal)==16 and [t['batch_id'] for t in formal]==[(i*256+(rd-1)*7)%4096 for i in range(16)]
        assert math.isclose(statistics.mean(t['proving_seconds'] for t in formal),r['mean_proof_seconds'],abs_tol=1e-12)
        assert max(t['peak_proving_resident_bytes'] for t in formal)==r['peak_proving_resident_bytes']
        data[rd,name]=r
    assert proofs==612 and len(flat)==576
    summaries={}
    for name,(cells,factored,k) in CASES.items():
        rs=[data[i,name] for i in range(1,7)];r=rs[0]
        keys=['k','domain_rows','advice_columns','fixed_columns','lookup_arguments','constraint_degree','extended_domain_rows','table_rows','range_table_rows']
        assert all(all(v[key]==r[key] for key in keys) for v in rs)
        ch=read(out/'checks'/f'{name}.json');reserved=ch['blinding_factors']+1
        assert r['table_rows']<=r['domain_rows']-reserved and r['table_rows']>r['domain_rows']//2-reserved
        summaries[name]=dict(cells=cells,interval=6/cells,**{key:r[key] for key in keys},
            median_session_mean_seconds=statistics.median(v['mean_proof_seconds'] for v in rs),
            max_rss_mib=max(v['peak_proving_resident_bytes'] for v in rs)/2**20,
            median_rss_mib=statistics.median(v['peak_proving_resident_bytes'] for v in rs)/2**20,
            sample_mean_abs=prep[name]['sample_mean_abs'],sample_max_abs=prep[name]['sample_max_abs'],
            ideal_mean_abs=float(accuracy['cases'][name]['ideal']['mean_abs']),
            fixed_coefficient_mean_abs=float(accuracy['cases'][name]['fixed_coefficients']['mean_abs']),
            ideal_max_abs=float(accuracy['cases'][name]['ideal']['max_abs']),
            raw_coefficient_bytes=cells*(2 if factored else 4)*8)
    comparisons={};paired=[]
    for h,p in PAIRS:
        a,b=summaries[p],summaries[h];ratios=[]
        for i in range(1,7):
            ph,he=data[i,p],data[i,h];ratio=ph['mean_proof_seconds']/he['mean_proof_seconds'];ratios.append(ratio)
            paired.append(dict(round=i,phi=p,hermite=h,time_ratio=ratio,phi_seconds=ph['mean_proof_seconds'],hermite_seconds=he['mean_proof_seconds'],
                phi_rss=ph['peak_proving_resident_bytes'],hermite_rss=he['peak_proving_resident_bytes']))
        comparisons[f'{p}_vs_{h}']=dict(time_change_percent=100*(a['median_session_mean_seconds']/b['median_session_mean_seconds']-1),
            max_rss_change_percent=100*(a['max_rss_mib']/b['max_rss_mib']-1),median_paired_time_ratio=statistics.median(ratios),
            ideal_mean_error_ratio=a['ideal_mean_abs']/b['ideal_mean_abs'],
            fixed_coefficient_mean_error_ratio=a['fixed_coefficient_mean_abs']/b['fixed_coefficient_mean_abs'],
            same_cells=a['cells']==b['cells'],same_domain_rows=a['domain_rows']==b['domain_rows'],
            faster_rounds=sum(data[i,p]['mean_proof_seconds']<data[i,h]['mean_proof_seconds'] for i in range(1,7)),
            lower_rss_rounds=sum(data[i,p]['peak_proving_resident_bytes']<data[i,h]['peak_proving_resident_bytes'] for i in range(1,7)))
    save(out/'comparison_summary.json',dict(variants=summaries,comparisons=comparisons,verified_proofs=proofs,measured_proofs=len(flat),max_sampling_gap_seconds=maxgap))
    for filename, rows in [('raw_measurements.csv',flat),('paired_rounds.csv',paired)]:
        with (out/filename).open('w') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    save(out/'measurement_validation.json',dict(passed=True,verified_proofs=proofs,measured_proofs=len(flat),all_raw_trace_peaks_recomputed=True,
        all_minimum_domains_table_dominated=True,all_pair_batches_identical=True,all_old_files_unchanged=all(sha(p)==d for p,d in read(out/'protected_files.json').items())))
    lines=['# 相同格數、相同均勻節點：Hermite vs 線性 Φ×x','',
        '範圍 [-4,2]；曲線平均絕對誤差為絕對誤差積分除以 6。每對使用完全相同的12／24／48格均勻節點，直接比較誤差與成本，不要求兩方法誤差相等。精確均勻格點不取整。','',
        '| 方法 | 格數 | 電路列數 | 每份4筆 proving time (ms) | 最高抽樣 RSS (MiB) | RSS中位 (MiB) |',
        '|---|---:|---:|---:|---:|---:|']
    for n,r in summaries.items():
        lines.append(f'| {n} | {r["cells"]} | {r["domain_rows"]} | {r["median_session_mean_seconds"]*1000:.4f} | {r["max_rss_mib"]:.4f} | {r["median_rss_mib"]:.4f} |')
    lines+=['','時間先取每輪16份的平均，再取六輪中位數；memory 為證明期間整個程序最高抽樣 RSS，含參數、keys、完整輸入池與配置器保留空間。','',
        '| Φ 相對 Hermite | proving time 變化 | 最高 RSS 變化 | Φ 較快輪數 | Φ 較省 RSS 輪數 |','|---|---:|---:|---:|---:|']
    for n,r in comparisons.items():
        lines.append(f'| {n} | {r["time_change_percent"]:+.2f}% | {r["max_rss_change_percent"]:+.2f}% | {r["faster_rounds"]}/6 | {r["lower_rss_rounds"]}/6 |')
    lines+=['','## 誤差配對','',
        '| 方法 | 理想曲線平均絕對誤差 | 係數取整後曲線平均絕對誤差 | 原16384筆平均絕對誤差 | 理想最大絕對誤差 |',
        '|---|---:|---:|---:|---:|']
    for n,r in summaries.items():
        lines.append(f'| {n} | {r["ideal_mean_abs"]:.12e} | {r["fixed_coefficient_mean_abs"]:.12e} | {r["sample_mean_abs"]:.12e} | {r["ideal_max_abs"]:.12e} |')
    lines+=['','係數取整後的連續曲線積分未施加最後 floor；其任一點輸出差最多 1/C=9.09495e-13。accuracy.json 保存理想與取整後的平均誤差；本次要求節點相同，不設定誤差相同門檻。這是數值積分核對，非嚴格區間算術證書。', '',
        '| 方法 | 運算欄位 | 固定欄位 | lookup 檢查 | 係數表列數 | 原始係數 bytes |',
        '|---|---:|---:|---:|---:|---:|']
    for n,r in summaries.items():
        lines.append(f'| {n} | {r["advice_columns"]} | {r["fixed_columns"]} | {r["lookup_arguments"]} | {r["table_rows"]} | {r["raw_coefficient_bytes"]} |')
    lines+=['','## 實作與驗證','',
        '- 六組共同使用精確均勻有理格點的通用電路：T=M*(X+4S)-6S*j，0<=T<=6S，係數以 t=T/S 為基底；同一套整數選格、局部座標與差額、輸入、輸出、餘數檢查。這不是針對 2 次方格寬最佳化的最快版本。',
        '- 小範圍 lookup table 只有4列；每份同樣4筆輸入；各自最小 k 的成功、較小 k 的容量不足均另外檢查。',
        '- 相同 S=2^24、C=2^40、單次最終 floor；全部16,384筆與所有相鄰格點的整數輸出均以高精度獨立公式核對。電路邊界抽查與錯誤拒絕的實際數量見 checks/*.json。',
        '- 共36個新程序，六輪順序平衡；每個程序1份暖機、16份正式，共612份 proof 驗證通過，576份正式。每方法96份正式、384次輸入運算，並非完整16,384筆的分批證明。',
        '- preflight 與參數縮小另用程序；正式程序只載入對應 k 的參數，避免大電路檢查殘留記憶體。',
        f'- RSS目標1ms抽樣，實際最大間隔 {maxgap*1000:.3f}ms；非獨占電腦，可能漏掉短暫尖峰。',
        '- 同格數比較不代表同精度比較；曲線平均誤差、實際輸入分布平均誤差與最大誤差分開呈現。PPL 與 top-1 本次未測。',
        '- 結果只適用這種四筆、表格主導、共同通用電路；不可套用到每份16,384筆或其他證明系統。原始實驗、來源與正式模型雙圖均保留。','']
    (out/'RESULTS.md').write_text('\n'.join(lines))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    fig,axes=plt.subplots(1,3,figsize=(13,4.3),layout='constrained')
    xpos=np.arange(3);labels=['H12 vs Phi12','H24 vs Phi24','H48 vs Phi48']
    for ax,key,title,factor in zip(axes,['fixed_coefficient_mean_abs','median_session_mean_seconds','max_rss_mib'],
        ['GELU curve mean absolute error','Proving time / 4 inputs (ms)','Highest sampled process RSS (MiB)'],[1,1000,1]):
        for off,idx,color,label in [(-.19,0,'#3167a5','Cubic Hermite'),(.19,1,'#e88b32','Linear Phi × x')]:
            vals=[summaries[pair[idx]][key]*factor for pair in PAIRS]
            ax.bar(xpos+off,vals,width=.36,color=color,label=label)
        ax.set_xticks(xpos,labels,rotation=15);ax.set_title(title,fontsize=10)
        ax.spines[['top','right']].set_visible(False)
        if key=='fixed_coefficient_mean_abs':ax.set_yscale('log')
    axes[0].legend(fontsize=8)
    fig.suptitle('Same cell counts and nodes, minimum table-driven domains',fontsize=12)
    fig.savefig(out/'comparison.png',dpi=160)
    plt.close(fig)
    print(json.dumps(dict(variants=summaries,comparisons=comparisons),ensure_ascii=False,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('command',choices=['prepare','check','run','report']);p.add_argument('output',type=Path)
    a=p.parse_args();globals()[a.command](a.output.resolve())
