"""Isolated small-table experiment: preserve byte ranges using two nibbles.

Commands: prepare OUTPUT; check OUTPUT; run OUTPUT; report OUTPUT.
Never changes earlier experiments, source files or model overview PDFs.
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

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = ROOT / 'scripts/gelu_proof_bench'
RUST = PACKAGE / 'src/bin/phi_small_table_bench.rs'
BINARY = PACKAGE / 'target/release/phi_small_table_bench'
S, C = 1 << 24, 1 << 40
VARIANTS = {'P18_k5': ('P18', 5), 'P18_k6': ('P18', 6), 'PL48_k6': ('PL48', 6)}
SOURCES = {
    'P18': ROOT / 'output/gelu-phi18-hermite-proof-2026-11-02/P18.json',
    'PL48': ROOT / 'output/gelu-phi-linear-proof-pair-2026-11-02/PL48.json',
}


def now():
    return datetime.now(ZoneInfo('Asia/Taipei')).isoformat()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def read(path):
    return json.loads(Path(path).read_text())


def run_command(args, log):
    env = {**os.environ, 'RAYON_NUM_THREADS': '4'}
    with Path(log).open('w') as stream:
        result = subprocess.run(list(map(str, args)), stdout=stream, stderr=subprocess.STDOUT, env=env)
    if result.returncode:
        raise RuntimeError(f'Command failed: see {log}')


def verify_inputs(out):
    for name, digest in read(out / 'input_freeze.json').items():
        assert sha(out / name) == digest, name
    assert sha(out / 'plan.json') == (out / 'plan.sha256').read_text().strip()


def prepare(out):
    assert not out.exists(), 'Use a new output directory.'
    out.mkdir(parents=True)
    (out / 'checks').mkdir()
    (out / 'logs').mkdir()
    cases = {}
    for name, source in SOURCES.items():
        shutil.copy2(source, out / f'{name}.json')
        cases[name] = read(source)
    assert cases['P18']['inputs'] == cases['PL48']['inputs']
    assert len(cases['P18']['inputs']) == 16384
    schedule = [dict(round=i, order=list(p)) for i, p in enumerate(itertools.permutations(VARIANTS), 1)]
    plan = dict(created_at=now(), purpose='Table-dominated small domains and same-circuit capacity control',
        variants=VARIANTS, batch_size=16, total_inputs=16384, scope=[-4, 2],
        original_byte_range=[0, 255], replacement='b = 16*h+l, h,l in 0..15; exact original integer ranges retained',
        ranges=dict(P18=dict(local_bits=24, gap_bits=24, scope_bits=32, shifted_output_bits=48, remainder_bits=48),
                    PL48=dict(local_bits=21, shifted_output_bits=48, remainder_bits=48, high_nibble=[0, 1])),
        quantization=dict(input_scale=S, coefficient_and_output_scale=C, coefficients='unchanged', rounding='one final floor'),
        rounds=schedule, paired_batches_per_process=16,
        paired_batch_selection='batch_id=(i*64+(round-1)*7)%1024 for i=0..15; same across variants',
        full_sweep_order=['PL48_k6', 'P18_k5', 'P18_k6'], full_sweep_batches_per_variant=1024,
        full_sweep_repeats=1, warmups_per_process=1, threads=4,
        measured_proofs_expected=3360, total_proofs_expected=3381,
        time='create_proof through transcript.finalize; excludes witness construction, keygen, verification, writes',
        memory='absolute process RSS during proving; 1 ms target sampling plus endpoints, not guaranteed instantaneous peak',
        statistics='paired: median of six session mean proof times; maximum sampled RSS over six sessions; preserve all 16 proofs/session. Full: actual sum of 1024 proof times, one pass only.',
        capacity_control='P18 k5 vs k6: identical coefficients, constraints, witness shape and public inputs; only domain capacity changes',
        confound='P18 vs PL48 changes interpolation selection logic as well as table size; not a table-size-only causal comparison',
        accuracy='Outputs must exactly match archived P18/PL48 integer outputs; no coefficient refit or new model PPL.',
        sampling_note='Paired and full passes use a fresh process per variant, reusable key within process; one warmup. Machine not exclusive.',
        no_old_results_overwritten=True)
    save(out / 'plan.json', plan)
    (out / 'plan.sha256').write_text(sha(out / 'plan.json') + '\n')
    save(out / 'input_freeze.json', {f'{n}.json': sha(out / f'{n}.json') for n in cases})
    save(out / 'original_sources.json', {str(p): sha(p) for p in SOURCES.values()})
    protected = list((PACKAGE / 'src').rglob('*.rs'))
    protected = [p for p in protected if p != RUST]
    protected += [PACKAGE / 'Cargo.toml', PACKAGE / 'Cargo.lock']
    save(out / 'protected_files.json', {str(p): sha(p) for p in protected})
    print(f'Frozen plan and original inputs: {out}', flush=True)


def independent_check(out):
    import mpmath as mp
    mp.mp.dps = 90
    phi = lambda x: (1 + mp.erf(x / mp.sqrt(2))) / 2
    checks = {}
    for name in SOURCES:
        case = read(out / f'{name}.json')
        assert (case['input_scale'], case['coefficient_scale']) == (S, C)
        nodes = case.get('nodes_units') if name == 'P18' else [-4*S+i*(S//8) for i in range(49)]
        for i, (b, slope) in enumerate(case['coefficients']):
            left, right = mp.mpf(nodes[i])/S, mp.mpf(nodes[i+1])/S
            assert b == int(mp.nint(C*phi(left)))
            assert slope == int(mp.nint(C*(phi(right)-phi(left))/(right-left)))
        counts = {}
        for xs, ys in [(case['inputs'], case['expected_outputs']), (case['boundary_inputs'], case['boundary_outputs'])]:
            for x, y in zip(xs, ys):
                if name == 'PL48':
                    j = min((x+4*S)//(S//8), 47)
                    t = x+4*S-j*(S//8)
                    b, slope = case['coefficients'][j]
                    numerator = x*(b*S+slope*t)
                else:
                    u = abs(x)
                    if u >= 7*S//2:
                        j, b, slope, t = 18, C, 0, u-7*S//2
                    else:
                        j = next(i for i in range(18) if nodes[i] <= u < nodes[i+1])
                        b, slope = case['coefficients'][j]
                        t = u-nodes[j]
                    numerator = u*(b*S+slope*t-int(x<0)*C*S)
                assert numerator//(S*S) == y
                counts[str(j)] = counts.get(str(j), 0)+1
        # Exhaustive equivalence between each original byte and its two digits.
        assert {16*h+l for h in range(16) for l in range(16)} == set(range(256))
        checks[name] = dict(coefficient_rows=len(case['coefficients']), coefficient_check_dps=90,
                            all_original_outputs_equal=True, original_byte_range_equivalent=True,
                            boundary_count=len(case['boundary_inputs']), cell_coverage=counts)
    save(out / 'checks/independent_python.json', dict(passed=True, cases=checks))


def check(out):
    verify_inputs(out)
    independent_check(out)
    for name in SOURCES:
        run_command([BINARY, 'check', out / f'{name}.json', out / f'checks/{name}.json'], out / f'logs/check_{name}.log')
        assert read(out / f'checks/{name}.json')['passed']
    if not (out / 'params').exists():
        run_command([BINARY, 'params', ROOT / 'output/gelu-hermite-remez-proof-benchmark-2026-11-02/params/k15.bin', out / 'params'],
                    out / 'logs/params.log')
    save(out / 'checks/complete.json', dict(passed=True, timestamp=now(), source_sha256=sha(RUST), binary_sha256=sha(BINARY),
                                          params={str(p.relative_to(out)): sha(p) for p in (out / 'params').glob('*.bin')}))
    print('Both circuits pass coefficient/output, boundary, minimum-domain and adversarial checks.', flush=True)


def measure(out):
    verify_inputs(out)
    check_info = read(out / 'checks/complete.json')
    assert check_info['passed'] and check_info['source_sha256'] == sha(RUST) and check_info['binary_sha256'] == sha(BINARY)
    assert not (out / 'execution_freeze.json').exists()
    assert not (out / 'runs').exists()
    for p, digest in read(out / 'protected_files.json').items():
        assert sha(p) == digest
    (out / 'source').mkdir()
    for p in [RUST, Path(__file__), PACKAGE / 'Cargo.toml', PACKAGE / 'Cargo.lock']:
        shutil.copy2(p, out / 'source' / p.name)
    freeze = dict(created_at=now(), binary_sha256=sha(BINARY), rust_source_sha256=sha(RUST),
        driver_sha256=sha(__file__), plan_sha256=sha(out / 'plan.json'),
        params=check_info['params'], platform=platform.platform(), threads=4,
        sources={p.name: sha(p) for p in (out / 'source').iterdir()},
        cpu=subprocess.check_output(['sysctl', '-n', 'machdep.cpu.brand_string'], text=True).strip())
    save(out / 'execution_freeze.json', freeze)
    (out / 'runs').mkdir()
    plan = read(out / 'plan.json')
    jobs = [(f'round_{r["round"]:02}', n, 'paired', r['round']) for r in plan['rounds'] for n in r['order']]
    jobs += [('full', n, 'full', 1) for n in plan['full_sweep_order']]
    progress = []
    for group, name, mode, round_id in jobs:
        assert sha(BINARY) == freeze['binary_sha256']
        for rel, digest in freeze['params'].items():
            assert sha(out / rel) == digest
        case, k = VARIANTS[name]
        dest = out / 'runs' / group / name
        dest.parent.mkdir(exist_ok=True)
        observations = dict(started_at=now(), load_before=list(os.getloadavg()))
        print(f'START {group} {name}', flush=True)
        run_command([BINARY, 'measure', out / f'{case}.json', dest, out / f'params/k{k}.bin', k, mode, round_id],
                    out / f'logs/{group}_{name}.log')
        observations.update(ended_at=now(), load_after=list(os.getloadavg()))
        save(dest / 'host_observations.json', observations)
        result = read(dest / 'results.json')
        assert result['all_verified'] and result['batch_size'] == 16
        print(f'DONE {name}: {result["measured_proofs"]} proofs, mean {result["mean_proof_seconds"]:.6f} s, '
              f'peak {result["peak_proving_resident_bytes"]/2**20:.3f} MiB', flush=True)
        progress.append(dict(group=group, variant=name, result=str((dest/'results.json').relative_to(out))))
        save(out / 'progress.json', dict(completed=len(progress), expected=len(jobs), runs=progress))
    save(out / 'run_complete.json', dict(completed_at=now(), all_completed=True, runs=progress))


def report(out):
    verify_inputs(out)
    complete = read(out / 'run_complete.json')
    assert complete['all_completed'] and len(complete['runs']) == 21
    freeze = read(out / 'execution_freeze.json')
    assert freeze['binary_sha256'] == sha(BINARY) and freeze['rust_source_sha256'] == sha(RUST)
    assert freeze['driver_sha256'] == sha(__file__)
    for p, digest in read(out / 'protected_files.json').items():
        assert sha(p) == digest, p
    for p, digest in read(out / 'original_sources.json').items():
        assert sha(p) == digest, p
    all_runs, flat, total_proofs, max_gap = {}, [], 0, 0
    for entry in complete['runs']:
        path = out / entry['result']
        result = read(path)
        measured = []
        for tr in result['trials']:
            assert tr == read(path.parent / f'trial_{tr["trial"]:04}.json')
            trace = read(path.parent / f'trial_{tr["trial"]:04}_memory.json')
            assert trace[0]['seconds'] == 0 and trace[-1]['seconds'] == tr['proving_seconds']
            assert all(x['seconds'] <= y['seconds'] for x, y in zip(trace, trace[1:]))
            assert max(t['resident_bytes'] for t in trace) == tr['peak_proving_resident_bytes']
            assert (path.parent / f'trial_{tr["trial"]:04}.proof').stat().st_size == tr['proof_bytes']
            assert tr['verified']
            total_proofs += 1
            if not tr['warmup']:
                measured.append(tr)
                max_gap = max(max_gap, tr['max_sampling_gap_seconds'])
                flat.append(dict(group=entry['group'], variant=entry['variant'], **tr))
        assert len(measured) == result['measured_proofs']
        assert math.isclose(sum(t['proving_seconds'] for t in measured), result['total_proving_seconds'], abs_tol=1e-12)
        assert max(t['peak_proving_resident_bytes'] for t in measured) == result['peak_proving_resident_bytes']
        if result['mode'] == 'full':
            assert [t['batch_id'] for t in measured] == list(range(1024))
            assert result['operations'] == 16384
        else:
            expected = [(i*64+(result['round']-1)*7)%1024 for i in range(16)]
            assert [t['batch_id'] for t in measured] == expected
        all_runs[(entry['group'], entry['variant'])] = result
    assert total_proofs == 3381 and len(flat) == 3360
    summary = {}
    for name in VARIANTS:
        paired = [all_runs[(f'round_{i:02}', name)] for i in range(1, 7)]
        full = all_runs[('full', name)]
        columns = ['k', 'domain_rows', 'advice_columns', 'fixed_columns', 'lookup_arguments',
                   'constraint_degree', 'extended_domain_rows', 'table_rows', 'range_table_rows']
        assert all(all(r[c] == full[c] for c in columns) for r in paired)
        summary[name] = dict(**{c: full[c] for c in columns},
            paired_median_mean_proof_seconds=statistics.median(r['mean_proof_seconds'] for r in paired),
            paired_max_rss_mib=max(r['peak_proving_resident_bytes'] for r in paired)/2**20,
            paired_median_peak_rss_mib=statistics.median(r['peak_proving_resident_bytes'] for r in paired)/2**20,
            full_total_proving_seconds=full['total_proving_seconds'], full_peak_rss_mib=full['peak_proving_resident_bytes']/2**20,
            full_mean_per_input_seconds=full['total_proving_seconds']/16384)
    comparisons = {}
    for small, reference in [('P18_k5', 'PL48_k6'), ('P18_k5', 'P18_k6')]:
        a, b = summary[small], summary[reference]
        comparisons[f'{small}_vs_{reference}'] = dict(
            paired_time_change_percent=(a['paired_median_mean_proof_seconds']/b['paired_median_mean_proof_seconds']-1)*100,
            paired_max_rss_change_percent=(a['paired_max_rss_mib']/b['paired_max_rss_mib']-1)*100,
            full_total_time_change_percent=(a['full_total_proving_seconds']/b['full_total_proving_seconds']-1)*100,
            faster_rounds=sum(all_runs[(f'round_{i:02}',small)]['mean_proof_seconds'] < all_runs[(f'round_{i:02}',reference)]['mean_proof_seconds'] for i in range(1,7)),
            lower_rss_rounds=sum(all_runs[(f'round_{i:02}',small)]['peak_proving_resident_bytes'] < all_runs[(f'round_{i:02}',reference)]['peak_proving_resident_bytes'] for i in range(1,7)))
    # The capacity control has identical constraints and table contents.
    assert all(summary['P18_k5'][c] == summary['P18_k6'][c] for c in
               ['advice_columns','fixed_columns','lookup_arguments','constraint_degree','table_rows','range_table_rows'])
    save(out/'comparison_summary.json', dict(variants=summary, comparisons=comparisons, verified_proofs=total_proofs,
        measured_proofs=len(flat), max_sampling_gap_seconds=max_gap, all_old_sources_unchanged=True))
    with (out/'raw_measurements.csv').open('w') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(flat[0]));writer.writeheader();writer.writerows(flat)
    lines=['# 小表格主導電路容量：18／48 格', '',
        '每份16筆、同一16,384筆封存輸入、4 threads；保留原本0～255數值範圍，每byte改以兩個0～15 lookup驗證。原係數、定點精度與所有輸出完全不變。', '',
        '| 版本 | 插值格 | 配置列數 | 運算欄位 | lookup檢查 | 每份16筆時間中位（ms） | 六輪最高抽樣RSS（MiB） |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for name,r in summary.items():
        lines.append(f'| {name} | {18 if name.startswith("P18") else 48} | {r["domain_rows"]} | {r["advice_columns"]} | {r["lookup_arguments"]} | {1000*r["paired_median_mean_proof_seconds"]:.4f} | {r["paired_max_rss_mib"]:.4f} |')
    lines += ['', '時間主指標：每輪16份證明的平均時間，再取六輪中位數。六輪涵蓋三版本全部排列，各版本每輪獨立程序、一次暖機。RSS為同證明時段整個程序的最高抽樣值，不是查表資料大小或純新增記憶體。', '',
        '| 比較（前者相對後者） | 配對時間變化 | 最高RSS變化 | 較快輪數 | RSS較低輪數 |',
        '|---|---:|---:|---:|---:|']
    for name,r in comparisons.items():
        lines.append(f'| {name} | {r["paired_time_change_percent"]:+.3f}% | {r["paired_max_rss_change_percent"]:+.3f}% | {r["faster_rounds"]}/6 | {r["lower_rss_rounds"]}/6 |')
    lines += ['', 'P18_k5對P18_k6：同一個18格電路只改容量，是容量的控制比較。P18_k5對PL48_k6：同時改了正負折疊、不等距選格和尾端處理，是整體方案比較，不能把差異全部歸因於表格大小。', '',
        '## 完整16,384筆：每版本實際產生1,024份證明', '',
        '| 版本 | 1,024份proving time加總（秒） | 每筆平均（ms） | 最高抽樣RSS（MiB） |',
        '|---|---:|---:|---:|']
    for name,r in summary.items():
        lines.append(f'| {name} | {r["full_total_proving_seconds"]:.6f} | {1000*r["full_mean_per_input_seconds"]:.6f} | {r["full_peak_rss_mib"]:.4f} |')
    lines += ['', '完整資料每版本只跑一趟；加總為實測，不是拿單份乘1,024的估計。每份皆驗證通過，金鑰在同一程序內重用。總時間只加總create_proof到transcript.finalize，不含準備、keygen、驗證、寫檔；完整流程耗時會更長。', '',
        f'共{total_proofs:,}份proof（含暖機）全部驗證，正式{len(flat):,}份。記憶體目標每1ms抽樣，實際最大間隔{max_gap*1000:.3f}ms，可能漏掉短暫尖峰。本機非獨占，所有輪次與觀測均保留。', '',
        '## 正確性與解讀限制', '',
        '- 90位獨立公式核對原係數；Python與Rust逐筆核對16,384輸出及全部邊界。',
        '- 原始byte範圍與兩個nibble範圍逐值等價；PL48最高局部nibble仍直接限制0～1，沒有放寬原21-bit上限。',
        '- 邊界、偽造係數、錯格、輸出、非整數digit、超範圍digit、商餘數、公開值與損壞proof均檢查；整數式上界小於有限體模數。',
        '- P18最低k5、PL48最低k6；下一級較小容量確實不能容納電路。P18表20列（18插值＋尾端＋停用），PL48表49列（48插值＋停用）；範圍表16列。',
        '- 未改近似曲線，因此精準度沿用原P18/PL48；兩者精準度不同，不是等精準度比較。',
        '- 小電路會重複付出多份proof固定成本；不能只看單份記憶體就宣稱整批更快。',
        '- 本次無新模型PPL或全模型證明。既有實驗與正式模型雙總覽未修改。', '']
    (out/'RESULTS.md').write_text('\n'.join(lines))
    save(out/'validation.json',dict(passed=True,verified_proofs=total_proofs,measured_proofs=len(flat),
         all_trace_peaks_recomputed=True,all_full_batch_ids_verified=True,original_files_unchanged=True,
         source_and_binary_match_frozen=True,capacity_control_same_constraints=True,completed_at=now()))
    save(out/'artifact_hashes.json',{str(p.relative_to(out)):sha(p) for p in sorted(out.rglob('*')) if p.is_file() and p.name!='artifact_hashes.json'})
    print(json.dumps(dict(summary=summary,comparisons=comparisons),ensure_ascii=False,indent=2))


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['prepare','check','run','report'])
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    {'prepare':prepare,'check':check,'run':measure,'report':report}[args.command](args.output.resolve())
