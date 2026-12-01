"""Quick paired 10,000-input comparison; preserves previous table coefficients.

Two fresh processes per case, AB then BA, each with one warmup and one formal
proof. This is a preliminary local benchmark, not a statistical speed claim.
"""
import argparse
import hashlib
import json
import os
import platform
import shutil
import statistics
import subprocess
from fractions import Fraction
from pathlib import Path

import numpy as np
from numerics import save
from prove import statement

ROOT = Path(__file__).resolve().parents[2]
OLD = ROOT / 'output/thesis-empirical-inputs-2026-11-12'
SAMPLE = ROOT / 'output/thesis-two-scenarios-2026-11-12/ranges/proof_sample.npz'
SOURCE = ROOT / 'scripts/gelu_proof_bench/src/bin/large_input_table_bench.rs'
ORIGINAL_SOURCE = SOURCE.with_name('joint_capped_table_bench.rs')
BINARY = ROOT / 'scripts/gelu_proof_bench/target/release/large_input_table_bench'


def read(p):
    return json.loads(p.read_text())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def independent_y(cell, x):
    if x == cell['left']:
        return cell['left_value']
    if x == cell['left'] + cell['width']:
        return cell['right_value']
    t = Fraction(x - cell['left'], cell['width'])
    y = sum(Fraction(c, 128) * t**i for i, c in enumerate(cell['coefficients']))
    return y.numerator // y.denominator


def main(out):
    out = out.resolve()
    out.mkdir(exist_ok=False)
    (out / 'cases').mkdir()
    archive = out / 'source'
    archive.mkdir()
    sources = [SOURCE, ORIGINAL_SOURCE, Path(__file__), SAMPLE,
               ROOT / 'scripts/thesis_comparison/prove.py',
               ROOT / 'scripts/thesis_comparison/numerics.py',
               ROOT / 'scripts/gelu_proof_bench/Cargo.toml',
               ROOT / 'scripts/gelu_proof_bench/Cargo.lock']
    source_hashes = {str(p): sha(p) for p in sources}
    for p in sources:
        if p != SAMPLE:
            shutil.copyfile(p, archive / p.name)
    # The actual circuit equations, assignments, sizing and verifier are identical.
    section = lambda p: p.read_text().split('impl<const B:usize> Circuit<Fr>')[1].split('fn correctness_main')[0]
    assert section(SOURCE) == section(ORIGINAL_SOURCE)
    raw = np.load(SAMPLE)
    pool = np.concatenate([raw[f'gelu_{i}'].reshape(-1).astype(np.float64) for i in range(12)])
    indices = np.linspace(0, len(pool)-1, 10000, dtype=np.int64)
    assert len(set(indices.tolist())) == 10000
    xs = np.rint(pool[indices] * 2048).astype(np.int64).tolist()
    assert len(xs) == 10000 and min(xs) >= -64*2048 and max(xs) <= 64*2048
    save(out/'inputs.json', dict(x=xs, selected_indices=indices.tolist(),
         pool_count=len(pool), source_sha256=sha(SAMPLE),
         rule='10000 evenly spaced distinct positions from all 12 layers of archived first 64-token exact-erf GPT-2 paragraph; values may naturally repeat',
         rounding='nearest ties to even at input scale 2048',
         head_count=sum(x < -4*2048 for x in xs),
         hot_count=sum(-4*2048 <= x <= 4*2048 for x in xs),
         tail_count=sum(x > 4*2048 for x in xs)))
    entries = []
    for h in [0.5, 0.25]:
        for method in ['H_uniform', 'HR_tails']:
            name = f'{method}_h{h:g}'
            source = OLD/'cases'/f'gelu_{name}.json'
            source_hashes[str(source)] = sha(source)
            data = read(source)
            cells = [{k: c[k] for k in ['kind', 'left', 'width', 'coefficients', 'left_value', 'right_value']} for c in data['cells']]
            assert len(cells) == ({0.5: 256, 0.25: 512}[h] if method == 'H_uniform' else {0.5: 18, 0.25: 34}[h])
            assert cells[0]['left'] == -64*2048 and cells[-1]['left']+cells[-1]['width'] == 64*2048
            assert all(c['kind'] == 1 for c in cells)
            assert all(a['left']+a['width'] == b['left'] and a['right_value'] == b['left_value'] for a,b in zip(cells,cells[1:]))
            inputs = [statement(cells, 1, x) for x in xs]
            lo, hi = -64*2048, 64*2048
            edges = sorted({x for c in cells for edge in [c['left'],c['left']+c['width']] for x in [edge-1,edge,edge+1] if lo <= x <= hi})
            boundary = [statement(cells, 1, x) for x in edges]
            outputs_path = OLD/'cases'/f'gelu_{name}_outputs.npy'
            source_hashes[str(outputs_path)] = sha(outputs_path)
            archived_outputs = np.load(outputs_path)
            for item in inputs + boundary:
                c = next(c for c in cells if c['left'] <= item['x'] <= c['left']+c['width'])
                assert independent_y(c,item['x']) == item['y'] == int(archived_outputs[item['x']-lo])
            case = dict(id=name, cells=cells, inputs=inputs, boundary_inputs=[])
            p = out/'cases'/f'{name}.json'
            save(p,case)
            # All boundaries plus tiny representative data for fast negative checks.
            check = dict(case, inputs=inputs[:16], boundary_inputs=boundary)
            cp = out/'cases'/f'{name}_check.json'
            save(cp, check)
            entries.append(dict(id=name,interval=h,method=method,table_rows=len(cells),
                 inputs=10000,case_sha256=sha(p),check_sha256=sha(cp),
                 source=str(source),source_sha256=sha(source),boundary_count=len(boundary)))
    order = []
    for h in [0.5, 0.25]:
        a,b = [f'{m}_h{h:g}' for m in ['H_uniform','HR_tails']]
        order.extend([(1,a),(1,b),(2,b),(2,a)])
    plan = dict(scope='GELU only, 10000 inputs per proof, full [-64,64], hot [-4,4]',
         methods='YC-style uniform Hermite vs existing TH merged-tail Hermite+Remez, common normalized four-coefficient encoding; not original YC endpoint/slope binary',
         circuit='Unchanged joint circuit; only GELU tables/inputs loaded; exp-support columns remain in both methods',
         range_table_rows=16,digit_bits=4,threads=4,rounds=2,order=order,
         warmup_per_process=1,formal_per_process=1,new_process_each=True,
         k=14,domain_rows=16384,sizing='next_power_of_two(max(inputs,coefficient rows,range rows)+64)',
         scales=dict(input=2048,coefficient=262144,output=2048),
         timing='create_proof through transcript.finalize; excludes preparation/setup/keygen/verification/writes',
         memory='Highest sampled whole-process RSS during formal proof; includes resident params, keys, inputs, allocator retention; target 1ms; not guaranteed instantaneous maximum',
         quick_screen='Only two formal timings per method. Do not infer stable superiority from small differences.',
         inputs_sha256=sha(out/'inputs.json'),binary_sha256=sha(BINARY),
         source_hashes=source_hashes,entries=entries,environment=dict(platform=platform.platform(),machine=platform.machine()))
    save(out/'plan.json',plan)
    (out/'plan.sha256').write_text(sha(out/'plan.json')+'\n')
    save(out/'preparation_validation.json',dict(passed=True,unchanged_circuit=True,
         full_40000_outputs_independent_fraction_and_archived_outputs_match=True,
         all_boundary_neighbours_match=True,same_10000_inputs_all_cases=True,
         shared_range_table_fits_all_tables=True))
    env = dict(os.environ,RAYON_NUM_THREADS='4',RANGE_DIGIT_BITS='4')
    def call(args,log):
        with log.open('a') as f:
            subprocess.run([str(BINARY),*map(str,args)],env=env,check=True,stdout=f,stderr=subprocess.STDOUT)
    for e in entries:
        name=e['id'];target=out/f'correctness_{name}'
        call(['prove',out/'cases'/f'{name}_check.json',target],out/f'correctness_{name}.log')
        call(['verify',target/'public.json',target],out/f'correctness_{name}.log')
        assert read(target/'independent_verification.json')['passed']
        print(f'Correctness {name}: boundaries, 16 tampering checks and independent proof passed',flush=True)
    results=[]
    for turn,name in order:
        e=next(e for e in entries if e['id']==name)
        case=out/'cases'/f'{name}.json';assert sha(case)==e['case_sha256']
        assert sha(BINARY)==plan['binary_sha256']
        target=out/f'round_{turn}_{name}'
        call(['bench',case,target,out/'params'],out/f'round_{turn}_{name}.log')
        call(['verify_timing',target],out/f'round_{turn}_{name}.log')
        timing=read(target/'timing.json')
        assert timing['inputs']==10000 and timing['k']==14 and timing['range_lookup_rows']==16
        assert read(target/'independent_verification.json')['passed']
        timing.update(round=turn,interval=e['interval'],method=e['method'],directory=target.name)
        for trial in timing['trials']:
            trace=read(target/f"trial_{trial['trial']}_rss.json")
            assert trial['peak_rss_bytes']==max(r[1] for r in trace)
            assert trace[0][0]==0 and trace[-1][0]==trial['seconds']
            assert all(a[0]<=b[0] for a,b in zip(trace,trace[1:]))
            assert trial['max_sampling_gap_seconds']==max(b[0]-a[0] for a,b in zip(trace,trace[1:]))
            assert trial['verified'] and trial['wrong_output_rejected']
        results.append(timing);save(out/'raw_timings.json',results)
        trial=timing['trials'][1]
        print(f"Round {turn} {name}: {trial['seconds']:.4f}s, {trial['peak_rss_bytes']/2**20:.2f} MiB",flush=True)
    summary=[]
    for e in entries:
        rs=[r for r in results if r['id']==e['id']]
        ts=[r['trials'][1] for r in rs]
        assert len(ts)==2
        summary.append(dict(e,k=14,domain_rows=16384,range_rows=16,
            advice_columns=rs[0]['advice_columns'],fixed_columns=rs[0]['fixed_columns'],
            instance_columns=rs[0]['instance_columns'],lookups=rs[0]['lookup_arguments'],degree=rs[0]['constraint_degree'],
            formal_seconds=[t['seconds'] for t in ts],median_seconds=statistics.median(t['seconds'] for t in ts),
            formal_peak_rss_mib=[t['peak_rss_bytes']/2**20 for t in ts],
            max_peak_rss_mib=max(t['peak_rss_bytes']/2**20 for t in ts),
            max_sampling_gap_ms=1000*max(t['max_sampling_gap_seconds'] for t in ts)))
    for s in summary:
        b=next(x for x in summary if x['interval']==s['interval'] and x['method']=='H_uniform')
        s['time_change_percent']=100*(s['median_seconds']/b['median_seconds']-1)
        s['memory_change_percent']=100*(s['max_peak_rss_mib']/b['max_peak_rss_mib']-1)
    assert all(sha(Path(p))==h for p,h in source_hashes.items())
    assert sha(BINARY)==plan['binary_sha256']
    save(out/'summary.json',dict(passed=True,measurements=summary,formal_proofs=8,warmup_proofs=8,correctness_proofs=4,
         source_files_unchanged=True,plan_sha256=sha(out/'plan.json')))
    lines=['# 10,000 筆 GELU：頭尾合併與 YC-style 對照','',
        '每份證明都是同一批10,000個GELU輸入，完整範圍[-64,64]；TH熱區[-4,4]，左右尾各一格。',
        'TH採既有Hermite＋Remez合併後三次式；YC是共同四係數控制版，不是原YC endpoint/slope程式的逐位重跑。',
        '兩邊使用相同電路、精度、16列範圍表及4 threads。保留原聯合電路的exp支援欄位，但本輪沒有exp輸入或exp係數表。','',
        '| interval | 方法 | 係數表列數 | 電路列數 | proving time 秒 | memory size MiB | 時間變化 | 記憶體變化 |',
        '|---|---|---:|---:|---:|---:|---:|---:|']
    for s in summary:
        label='YC-style 均勻 Hermite' if s['method']=='H_uniform' else 'TH 頭尾＋熱區 H＋R'
        lines.append(f"| {s['interval']} | {label} | {s['table_rows']} | 16384 (k=14) | {s['median_seconds']:.4f} | {s['max_peak_rss_mib']:.2f} | {s['time_change_percent']:+.2f}% | {s['memory_change_percent']:+.2f}% |")
    lines.extend(['','時間為兩次正式值的中位數；每次均在新程序先暖機一次，先YC後TH，再TH後YC。這是快速初評，小差異不代表穩定優勢。',
        '記憶體為正式產生證明時段整個程序的最高抽樣RSS，包含已載入參數、金鑰、輸入與保留空間，不是純表格大小，也不保證抓到瞬時峰值。',
        '時間只計create_proof至finalize，不含setup、keygen、準備輸入、驗證或寫檔。',
        f"四組均為{summary[0]['advice_columns']}個advice欄、{summary[0]['fixed_columns']}個fixed欄、{summary[0]['instance_columns']}個instance欄；逐份原始資料保留於timing.json。",
        '4份正確性證明、8份暖機與8份正式證明全部由另一程序驗證；每設定全部邊界相鄰刻度及16種竄改拒絕通過，40,000個整數輸出與Fraction獨立公式、既有全刻度輸出一致。',
        '只比較局部GELU函數證明，不包含GPT-2完整推論，也不是相同誤差門檻的比較。未重跑模型品質。',''])
    (out/'RESULTS.md').write_text('\n'.join(lines))
    save(out/'artifact_hashes.json',{str(p.relative_to(out)):sha(p) for p in out.rglob('*') if p.is_file() and p.name!='artifact_hashes.json'})
    print('\n'.join(lines),flush=True)


if __name__ == '__main__':
    p=argparse.ArgumentParser();p.add_argument('output',type=Path)
    main(p.parse_args().output)
