"""Compare direct linear and Hermite interpolation of 0.01*GELU.

Standalone local experiment; never changes other experiments or model overviews.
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
from fractions import Fraction
from zoneinfo import ZoneInfo

import mpmath as mp
import numpy as np
from scipy.special import ndtr
import equal_mae_accuracy as math_core

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = ROOT/'scripts/gelu_proof_bench'
RUST = PACKAGE/'src/bin/scaled_direct_linear_bench.rs'
BINARY = PACKAGE/'target/release/scaled_direct_linear_bench'
INPUT = ROOT/'output/gelu-hermite-width-proof-2026-11-03/H05.json'
PARAMS = ROOT/'output/gelu-hermite-remez-proof-benchmark-2026-11-02/params/k15.bin'
CASES = {'H05': (12, 3), 'L1': (6, 1), 'H025': (24, 3), 'L05': (12, 1)}
PAIRS = [('H05', 'L1'), ('H025', 'L05')]
S, C = 1 << 24, 1 << 40


def read(p): return json.loads(Path(p).read_text())
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p, v): Path(p).write_text(json.dumps(v, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
def now(): return datetime.now(ZoneInfo('Asia/Taipei')).isoformat()


def command(args, log):
    with Path(log).open('x') as f:
        r = subprocess.run(list(map(str, args)), stdout=f, stderr=subprocess.STDOUT,
                           env={**os.environ, 'RAYON_NUM_THREADS': '4', 'PYTHONDONTWRITEBYTECODE': '1'})
    assert r.returncode == 0, f'Command failed; see {log}'


def frozen(out):
    assert sha(out/'plan.json') == (out/'plan.sha256').read_text().strip()
    for rel, digest in read(out/'input_freeze.json').items(): assert sha(out/rel) == digest, rel
    for name, digest in read(out/'protected_files.json').items(): assert sha(name) == digest, name


def evaluate(case, x):
    m, d = case['cells'], case['degree']
    j = min((x+4*S)*m//(6*S), m-1)
    t = (x+4*S)*m-j*6*S
    num = sum(v*t**i*S**(d-i) for i, v in enumerate(case['coefficients'][j]))
    return num//S**d, j, t


def coefficients(m, d):
    rows, endpoints = [], []
    for j in range(m):
        a = mp.mpf(-4)+mp.mpf(6)*j/m
        b = mp.mpf(-4)+mp.mpf(6)*(j+1)/m
        h = b-a
        p, q = math_core.gelu(a)/100, math_core.gelu(b)/100
        v, z = h*math_core.derivative(a, 1)/100, h*math_core.derivative(b, 1)/100
        co = [p, (q-p)/6] if d == 1 else [p, v/6, (-3*p+3*q-2*v-z)/36, (2*p-2*q+v+z)/216]
        rows.append(co); endpoints.append((p, q, v, z))
    return rows, endpoints


def accuracy(m, d, ideal, integers, quantized):
    total, maximum, max_at = mp.mpf(0), mp.mpf(0), None
    independent_total = 0.
    quadrature_x, quadrature_w = np.polynomial.legendre.leggauss(128)
    for j in range(m):
        a = mp.mpf(-4)+mp.mpf(6)*j/m
        b = mp.mpf(-4)+mp.mpf(6)*(j+1)/m
        co = [mp.mpf(v)/C for v in integers[j]] if quantized else ideal[j]
        pc = [v*m**i for i, v in enumerate(co)]
        def error_d(x, order):
            return math_core.derivative(x, order)/100-mp.fsum(pc[k]*mp.factorial(k)/mp.factorial(k-order)*(x-a)**(k-order) for k in range(order, len(pc)))
        if d == 1:
            critical = [-mp.sqrt(2), mp.sqrt(2)]
        else:
            critical = sorted(s*mp.sqrt((7+t*mp.sqrt(33))/2) for s in (-1, 1) for t in (-1, 1))
        roots = {}
        for order in range(d, -1, -1):
            critical = math_core.roots_monotonic(lambda x: error_d(x, order), [a]+[x for x in critical if a<x<b]+[b])
            roots[order] = critical
        points = sorted(set([a, b]+roots[0]))
        primitive = lambda x: math_core.primitive(x)/100-mp.fsum(v*(x-a)**(k+1)/(k+1) for k, v in enumerate(pc))
        total += mp.fsum(abs(primitive(r)-primitive(l)) for l, r in zip(points[:-1], points[1:]))
        for x in [a, b]+roots[1]:
            value = abs(error_d(x, 0))
            if value > maximum: maximum, max_at = value, x
        # Independent float64 direct endpoint basis, quadrature split at zeros.
        af, bf = float(a), float(b)
        for l, r in zip(points[:-1], points[1:]):
            lf, rf = float(l), float(r)
            x = lf+(rf-lf)*(quadrature_x+1)/2
            u = (x-af)/(bf-af)
            if quantized:
                pred = np.polynomial.polynomial.polyval(m*(x-af), np.array(integers[j], dtype=float)/C)
            elif d == 1:
                pred = ((1-u)*af*ndtr(af)+u*bf*ndtr(bf))/100
            else:
                p, q = af*ndtr(af)/100, bf*ndtr(bf)/100
                v = (bf-af)*(ndtr(af)+af*np.exp(-af*af/2)/np.sqrt(2*np.pi))/100
                z = (bf-af)*(ndtr(bf)+bf*np.exp(-bf*bf/2)/np.sqrt(2*np.pi))/100
                pred = (2*u**3-3*u**2+1)*p+(u**3-2*u**2+u)*v+(-2*u**3+3*u**2)*q+(u**3-u**2)*z
            independent_total += float(np.dot(quadrature_w, np.abs(x*ndtr(x)/100-pred))*(rf-lf)/2)
    assert abs(float(total/6)-independent_total/6) < 2e-14
    return dict(mean_abs=mp.nstr(total/6, 55), max_abs=mp.nstr(maximum, 55), max_at=mp.nstr(max_at, 40),
                independent_quadrature_mean_abs=independent_total/6, independent_check_passed=True)


def prepare(out):
    assert not out.exists(), 'Use a new output directory'
    out.mkdir(parents=True)
    for n in ['logs', 'checks', 'source']: (out/n).mkdir()
    protected = [INPUT, PACKAGE/'Cargo.toml', PACKAGE/'Cargo.lock', *[p for p in (PACKAGE/'src').rglob('*.rs') if p != RUST]]
    save(out/'protected_files.json', {str(p): sha(p) for p in protected})
    names = list(CASES)
    base = [0, 1, 3, 2]
    rounds = [dict(round=r+1, order=[names[(i+r)%4] for i in base]) for r in range(8)]
    for a in names:
        assert all(sum(rd['order'][pos] == a for rd in rounds) == 2 for pos in range(4))
        for b in names:
            if a != b: assert sum(rd['order'].index(a)<rd['order'].index(b) for rd in rounds) == 4
    plan = dict(created_at=now(), domain=[-4, 2], target='0.01*x*Phi(x)', alpha='1/100',
        cases={n: dict(cells=m, interval=6/m, degree=d, method='direct_linear' if d == 1 else 'cubic_Hermite') for n, (m, d) in CASES.items()},
        pairs=PAIRS, rounds=rounds, batch_size=4, input_pool=16384, threads=4,
        sessions=32, warmups_per_session=1, measured_per_session=16, total_proofs=544, measured_proofs=512,
        input_source=str(INPUT), input_source_sha256=sha(INPUT), parameter_source=str(PARAMS),
        scales=dict(input=S, coefficient_and_output=C),
        arithmetic='0.01 folded into table coefficients before nearest-even quantization. Direct degree 1 or degree 3 polynomial; one final floor; no runtime division by one hundred.',
        coordinate='T=M*(X+4*S)-6*S*j; t=T/S=M*(x-left), in [0,6]; same generic range checks',
        batch_selection='(i*256+(round-1)*7)%4096, i=0..15; identical inputs across methods in each round',
        accuracy='Uniform integral of abs(approx-0.01*GELU)/6 and maximum on [-4,2]; no equal-error assumption',
        statistic='Median of eight session means, each 16 measured proofs; peak whole-process sampled RSS; all paired directions retained',
        timing='create_proof through transcript.finalize; excludes keygen, witness, verification, files',
        memory='1ms target samples during proof, includes params, keys, input pool, retained allocations; not guaranteed instantaneous maximum',
        limits='Local four-input generic Halo2 experiment on a nonexclusive computer; no PPL; no global optimality claim')
    save(out/'plan.json', plan); (out/'plan.sha256').write_text(sha(out/'plan.json')+'\n')
    xs = read(INPUT)['inputs']; assert len(xs) == 16384
    mp.mp.dps = 90
    truth = [math_core.gelu(mp.mpf(x)/S)/100 for x in xs]
    results = {}
    for name, (m, d) in CASES.items():
        ideal, endpoints = coefficients(m, d)
        ints = [[int(mp.nint(v*C)) for v in co] for co in ideal]
        # A second derivation in local x coordinates independently checks rounding.
        with mp.workdps(110):
            for j in range(m):
                a = mp.mpf(-4)+mp.mpf(6)*j/m; h = mp.mpf(6)/m
                p, q = math_core.gelu(a)/100, math_core.gelu(a+h)/100
                v, z = math_core.derivative(a, 1)/100, math_core.derivative(a+h, 1)/100
                local = [p, (q-p)/h] if d == 1 else [p, v, (3*(q-p)/h-2*v-z)/h, (2*(p-q)/h+v+z)/h**2]
                assert [int(mp.nint(C*v/m**i)) for i, v in enumerate(local)] == ints[j]
        boundary = sorted({-4*S+6*S*j//m+delta for j in range(m+1) for delta in (-1, 0, 1) if -4*S<=-4*S+6*S*j//m+delta<=2*S})
        case = dict(id=name, cells=m, degree=d, target_scale='1/100', input_scale=S, coefficient_scale=C,
            normalized_width_units=6*S, coefficients=ints, inputs=xs, boundary_inputs=boundary)
        case['expected_outputs'] = [evaluate(case, x)[0] for x in xs]
        case['boundary_outputs'] = [evaluate(case, x)[0] for x in boundary]
        quantization_bound = mp.mpf(sum(6**i for i in range(d+1)))/(2*C)+mp.mpf(1)/C
        fixed_errors, max_rounding = [], mp.mpf(0)
        for i, x in enumerate(xs+boundary):
            y, j, t = evaluate(case, x)
            assert 0<=t<=6*S and (t<6*S or x==2*S)
            # Independent rational polynomial and endpoint-Hermite evaluations.
            rational = sum(Fraction(v, C)*Fraction(t, S)**k for k, v in enumerate(ints[j]))
            assert math.floor(rational*C) == y
            u = mp.mpf(t)/(6*S); p, q, v, z = endpoints[j]
            direct = (1-u)*p+u*q if d == 1 else (2*u**3-3*u**2+1)*p+(u**3-2*u**2+u)*v+(-2*u**3+3*u**2)*q+(u**3-u**2)*z
            max_rounding = max(max_rounding, abs(mp.mpf(y)/C-direct))
            if i < len(xs): fixed_errors.append(abs(mp.mpf(y)/C-truth[i]))
        assert max_rounding <= quantization_bound
        save(out/f'{name}.json', case)
        result = dict(ideal=accuracy(m, d, ideal, ints, False), fixed_coefficients=accuracy(m, d, ideal, ints, True),
            sample_mean_abs=float(mp.fsum(fixed_errors)/len(xs)), sample_max_abs=float(max(fixed_errors)),
            max_fixed_vs_ideal=float(max_rounding), fixed_vs_ideal_bound=float(quantization_bound),
            coefficient_digits=90, independent_coefficient_digits=110, rational_inputs_checked=len(xs)+len(boundary),
            final_floor_error_bound=1/C, coefficient_integer_bytes=m*(d+1)*8)
        results[name] = result
        print(name, 'mean_abs=', result['ideal']['mean_abs'], 'max_abs=', result['ideal']['max_abs'], flush=True)
    save(out/'accuracy.json', dict(passed=True, cases=results, method='90-digit recursive derivative-root isolation and analytic integral, independent split quadrature and 110-digit coefficients', limitation='Numerically verified; not interval-arithmetic certification'))
    for p in [RUST, Path(__file__), Path(math_core.__file__), PACKAGE/'Cargo.toml', PACKAGE/'Cargo.lock']:
        shutil.copy2(p, out/'source'/p.name)
    save(out/'input_freeze.json', {str(p.relative_to(out)):sha(p) for p in [*(out/f'{n}.json' for n in CASES), out/'accuracy.json', *(out/'source').iterdir()]})


def check(out):
    frozen(out)
    for name in CASES:
        command([BINARY, 'check', out/f'{name}.json', out/'checks'/f'{name}.json'], out/'logs'/f'check_{name}.log')
        r = read(out/'checks'/f'{name}.json')
        assert r['passed'] and r['negative_checks_passed'] and r['lower_k_rejected']
        print(name, 'checked; k=', r['minimum_k'], flush=True)
    command([BINARY, 'params', PARAMS, out/'params'], out/'logs/params.log')
    save(out/'checks/complete.json', dict(passed=True, rust_sha256=sha(RUST), binary_sha256=sha(BINARY),
        params={str(p.relative_to(out)):sha(p) for p in (out/'params').iterdir()}))


def run(out):
    frozen(out)
    checks = read(out/'checks/complete.json')
    assert checks['passed'] and sha(RUST)==checks['rust_sha256'] and sha(BINARY)==checks['binary_sha256']
    audit = read(out/'implementation_audit.json'); assert audit['passed']
    assert audit['rust_sha256']==sha(RUST) and audit['driver_sha256']==sha(__file__)
    assert not (out/'runs').exists()
    freeze = dict(created_at=now(), platform=platform.platform(), cpu=subprocess.check_output(['sysctl', '-n', 'machdep.cpu.brand_string'], text=True).strip(),
        source_sha256=sha(RUST), driver_sha256=sha(__file__), binary_sha256=sha(BINARY), checks_sha256=sha(out/'checks/complete.json'),
        implementation_audit_sha256=sha(out/'implementation_audit.json'), params=checks['params'])
    save(out/'execution_freeze.json', freeze); (out/'runs').mkdir(); records=[]
    for rd in read(out/'plan.json')['rounds']:
        directory = out/'runs'/f'round_{rd["round"]:02}'; directory.mkdir()
        for name in rd['order']:
            frozen(out); assert sha(BINARY)==freeze['binary_sha256']
            k = read(out/'checks'/f'{name}.json')['minimum_k']
            assert sha(out/f'params/k{k}.bin')==checks['params'][f'params/k{k}.bin']
            obs = dict(started_at=now(), load_before=list(os.getloadavg()))
            print('START', rd['round'], name, flush=True)
            command([BINARY, 'measure', out/f'{name}.json', directory/name, out/f'params/k{k}.bin', k, 'paired', rd['round']], out/'logs'/f'round_{rd["round"]:02}_{name}.log')
            r = read(directory/name/'results.json')
            assert r['all_verified'] and r['measured_proofs']==16 and r['batch_size']==4
            obs.update(ended_at=now(), load_after=list(os.getloadavg())); save(directory/name/'host_observations.json', obs)
            records.append(dict(round=rd['round'], variant=name, result=str((directory/name/'results.json').relative_to(out))))
            save(out/'run_progress.json', dict(completed=len(records), expected=32, runs=records))
            print('DONE', name, r['mean_proof_seconds']*1000, 'ms', r['peak_proving_resident_bytes']/2**20, 'MiB', flush=True)
    assert len(records)==32
    save(out/'run_complete.json', dict(passed=True, runs=records))


def report(out):
    frozen(out); complete=read(out/'run_complete.json'); assert complete['passed']
    accuracy_data=read(out/'accuracy.json')['cases']; data={}; flat=[]; hashes={}; proof_count=0; max_gap=0
    for entry in complete['runs']:
        path=out/entry['result']; result=read(path); rd=entry['round']; name=entry['variant']; formal=[]
        assert result['all_verified'] and result['warmup_tamper_checks_passed']
        for tr in result['trials']:
            assert tr==read(path.parent/f'trial_{tr["trial"]:04}.json') and tr['verified']
            trace=read(path.parent/f'trial_{tr["trial"]:04}_memory.json')
            assert trace[0]['seconds']==0 and trace[-1]['seconds']==tr['proving_seconds']
            assert len(trace)==tr['memory_samples'] and max(t['resident_bytes'] for t in trace)==tr['peak_proving_resident_bytes']
            gaps=[b['seconds']-a['seconds'] for a,b in zip(trace,trace[1:])]
            assert min(gaps)>=0 and math.isclose(max(gaps),tr['max_sampling_gap_seconds'],abs_tol=1e-12)
            proof=path.parent/f'trial_{tr["trial"]:04}.proof'; assert proof.stat().st_size==tr['proof_bytes']
            proof_count+=1
            if not tr['warmup']:
                formal.append(tr); flat.append(dict(round=rd,variant=name,**tr)); max_gap=max(max_gap,max(gaps))
        assert len(formal)==16 and [t['batch_id'] for t in formal]==[(i*256+(rd-1)*7)%4096 for i in range(16)]
        assert math.isclose(statistics.mean(t['proving_seconds'] for t in formal),result['mean_proof_seconds'],abs_tol=1e-12)
        assert max(t['peak_proving_resident_bytes'] for t in formal)==result['peak_proving_resident_bytes']
        data[rd,name]=result
        for p in path.parent.iterdir(): hashes[str(p.relative_to(out))]=sha(p)
    assert proof_count==544 and len(flat)==512
    summaries={}
    for name,(cells,d) in CASES.items():
        rs=[data[i,name] for i in range(1,9)]; r=rs[0]
        keys=['k','domain_rows','advice_columns','fixed_columns','lookup_arguments','constraint_degree','extended_domain_rows','table_rows']
        assert all(all(v[key]==r[key] for key in keys) for v in rs)
        summaries[name]=dict(cells=cells,interval=6/cells,degree=d,**{key:r[key] for key in keys},
            median_session_mean_ms=1000*statistics.median(v['mean_proof_seconds'] for v in rs),
            max_rss_mib=max(v['peak_proving_resident_bytes'] for v in rs)/2**20,
            median_rss_mib=statistics.median(v['peak_proving_resident_bytes'] for v in rs)/2**20,
            proof_bytes=sorted(set(tr['proof_bytes'] for v in rs for tr in v['trials'])),
            median_verification_ms=1000*statistics.median(tr['verify_seconds'] for v in rs for tr in v['trials'] if not tr['warmup']),
            **accuracy_data[name])
    comparisons={}; paired=[]
    for h,l in PAIRS:
        a,b=summaries[l],summaries[h]
        ratios=[data[i,l]['mean_proof_seconds']/data[i,h]['mean_proof_seconds'] for i in range(1,9)]
        comparisons[f'{l}_vs_{h}']=dict(time_change_percent=100*(a['median_session_mean_ms']/b['median_session_mean_ms']-1),
            max_rss_change_percent=100*(a['max_rss_mib']/b['max_rss_mib']-1),median_paired_time_ratio=statistics.median(ratios),
            mean_error_ratio=float(a['ideal']['mean_abs'])/float(b['ideal']['mean_abs']),
            max_error_ratio=float(a['ideal']['max_abs'])/float(b['ideal']['max_abs']),
            faster_rounds=sum(data[i,l]['mean_proof_seconds']<data[i,h]['mean_proof_seconds'] for i in range(1,9)),
            lower_rss_rounds=sum(data[i,l]['peak_proving_resident_bytes']<data[i,h]['peak_proving_resident_bytes'] for i in range(1,9)))
        for i in range(1,9): paired.append(dict(round=i,linear=l,hermite=h,time_ratio=ratios[i-1],linear_ms=data[i,l]['mean_proof_seconds']*1000,hermite_ms=data[i,h]['mean_proof_seconds']*1000))
    result=dict(variants=summaries,comparisons=comparisons,verified_proofs=proof_count,measured_proofs=len(flat),max_sampling_gap_seconds=max_gap)
    save(out/'comparison_summary.json',result);save(out/'raw_artifact_hashes.json',hashes)
    for filename,rows in [('raw_measurements.csv',flat),('paired_rounds.csv',paired)]:
        with (out/filename).open('w') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    lines=['# 0.01 × GELU：直接線性插值與 Hermite 比較','',
        '範圍 [-4,2]；所有方法近似同一個 0.01 × 精確 erf GELU。平均絕對誤差為整段絕對誤差積分除以6。指定格寬比較，沒有預設兩者精度相等。','',
        '| 方法 | interval | 格數 | 理想平均絕對誤差 | 理想最大絕對誤差 | 每份4筆 proof 時間 ms | 最高抽樣記憶體 MiB | proof bytes |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for n,r in summaries.items():
        lines.append(f'| {n} | {r["interval"]} | {r["cells"]} | {float(r["ideal"]["mean_abs"]):.12g} | {float(r["ideal"]["max_abs"]):.12g} | {r["median_session_mean_ms"]:.4f} | {r["max_rss_mib"]:.4f} | {r["proof_bytes"]} |')
    lines+=['','H=三次Hermite；L=直接線性插值，不是線性Phi再乘x。','',
        '| 線性相對Hermite | 平均誤差倍數 | 最大誤差倍數 | 時間變化 | 最高抽樣記憶體變化 | 較快輪數 | 記憶體較少輪數 |','|---|---:|---:|---:|---:|---:|---:|']
    for n,r in comparisons.items():lines.append(f'| {n} | {r["mean_error_ratio"]:.4f} | {r["max_error_ratio"]:.4f} | {r["time_change_percent"]:+.2f}% | {r["max_rss_change_percent"]:+.2f}% | {r["faster_rounds"]}/8 | {r["lower_rss_rounds"]}/8 |')
    lines+=['','## 計算與量測範圍','',
        '- 四方法固定八輪平衡順序，各方法每個位置兩次；各輪相同4筆輸入批次。每方法每輪新程序，1份暖機及16份正式；544份全部驗證，其中512份正式。未排除較慢結果。',
        '- 時間為每輪16份平均後，八輪取中位數；不含選參數、keygen、建立witness、verify與寫檔。各項原始時間保留。',
        '- 記憶體為proof期間整個程序最高抽樣RSS，包含參數、keys、完整輸入池與保留配置；不是純表格大小，也非保證的瞬時峰值。',
        f'- 抽樣目標1ms，實際最大間隔{max_gap*1000:.4f}ms。電腦非獨占。',
        '- 輸入精度2^24、係數與輸出精度2^40；0.01預先合併至係數再四捨六入五成雙取整，最後輸出只向下取整一次；沒有執行時再除以100。',
        '- 曲線誤差以90位數字、導數逐階分根及解析積分計算；110位另一公式核對係數，獨立分段數值積分核對平均值；不是嚴格區間算術證明。',
        '- accuracy.json分別保留理想曲線、係數取整曲線、實際16384筆樣本誤差。最後一次輸出取整的誤差界為2^-40；所有樣本及邊界以精確有理數重算並與Rust輸出核對。',
        '- 使用共同通用均勻選格與整數範圍檢查。各方法用自身所需最小電路容量，較小容量已確認不夠；未宣稱最快專用實作或其他批次大小也相同。',
        '- 同一係數縮放不改變兩方法的理想誤差倍數。較低proof成本不代表相同精度；本輪不跑模型PPL，也不更動正式模型雙圖。','']
    (out/'RESULTS.md').write_text('\n'.join(lines))
    save(out/'measurement_validation.json',dict(passed=True,verified_proofs=proof_count,measured_proofs=len(flat),raw_traces_and_statistics_recomputed=True,paired_inputs_identical=True,protected_files_unchanged=True))
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['prepare','check','run','report']);parser.add_argument('output',type=Path)
    args=parser.parse_args();globals()[args.command](args.output.resolve())
