"""Adaptive packing experiments: every invocation freezes a new additive stage.

Examples (only run after other formal benchmarks finish):
  ... screen --lanes 1 3 6 --bits 4 --intervals 0.25 --reason 'Initial screen'
  ... confirmation --lanes 1 6 --bits 4 8 --intervals 0.25 0.5 --reason 'Screen-supported candidates'
No previous plan, source, screen result or report is rewritten.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import time

import benchmark_small_table_many_inputs as base

OUT = base.OUT
PACK = OUT/'packing'
SOURCE = Path(__file__).resolve()
RUST = base.SRC/'packed_bounded_table_bench.rs'
CHECK_CASE = OUT/'cases'/'HR_tails_h0.25_check.json'
BINARY = base.BIN/'packed_bounded_table_bench'
METHODS = ['H_uniform', 'HR_tails']


def read(p):
    return json.loads(p.read_text())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def save(p, obj, exclusive=False):
    with p.open('x' if exclusive else 'w') as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
        f.write('\n')


def ensure_idle():
    # No broad process discovery. The coordinating agent also serializes workers.
    for path in [OUT/'status.json', OUT/'memory_status.json', PACK/'status.json']:
        if path.exists():
            state = read(path)
            assert state.get('state') != 'running', f'Another measurement is marked running: {path}: {state}'


def check_trace(path, peak, gap):
    rows = read(path)
    assert len(rows)>=2 and rows[0][0]==0
    assert all(a[0]<=b[0] for a,b in zip(rows,rows[1:]))
    assert peak==max(r[1] for r in rows)
    assert gap==max(b[0]-a[0] for a,b in zip(rows,rows[1:]))


def check_frozen(plan):
    for path,digest in plan['hashes'].items():
        assert sha(Path(path))==digest, f'Frozen file changed: {path}'


def make_order(args):
    settings=[(bits,lanes) for bits in args.bits for lanes in args.lanes]
    rows=[]
    rounds=1 if args.mode=='screen' else args.rounds
    for turn in range(rounds):
        ordered=settings[turn%len(settings):]+settings[:turn%len(settings)]
        intervals=args.intervals if turn%2==0 else list(reversed(args.intervals))
        for j,(bits,lanes) in enumerate(ordered):
            for i,h in enumerate(intervals):
                methods=METHODS if (turn+j+i)%2==0 else list(reversed(METHODS))
                for method in methods:
                    rows.append(dict(round=turn+1,bits=bits,lanes=lanes,interval=h,
                                     method=method,case=f'{method}_h{h}'))
    return rows


def prepare_plan(args, stage_index):
    order=make_order(args)
    prior=list(sorted((PACK/'stages').glob('*_result.json')))
    prior += [p for p in [OUT/'screen_raw.json',OUT/'selection_freeze.json',
                          OUT/'summary.json',OUT/'memory_summary.json'] if p.exists()]
    protected=[SOURCE,Path(base.__file__).resolve(),RUST,BINARY,CHECK_CASE,
               base.ROOT/'scripts/gelu_proof_bench/Cargo.toml',
               base.ROOT/'scripts/gelu_proof_bench/Cargo.lock']+prior
    cases={r['case'] for r in order}; specs=[]
    for case in sorted(cases):
        path=OUT/'cases'/f'{case}.json';data=read(path)
        assert len(data['inputs'])==10000
        protected.append(path)
        for bits,lanes in [(b,l) for b in args.bits for l in args.lanes]:
            rows=math.ceil(10000/lanes)
            domain=1<<(max(len(data['cells']),rows,1<<bits)+63).bit_length()
            # next_power_of_two(max(...) + 64): bit_length(v-1).
            k=domain.bit_length()-1
            param=OUT/'params'/f'k{k}.bin'
            assert param.exists(), f'Missing shared parameter: {param}; prepare separately before benchmarking'
            protected.append(param)
            specs.append(dict(case=case,bits=bits,lanes=lanes,coefficient_rows=len(data['cells']),
                              input_rows=rows,estimated_k=k,estimated_domain_rows=domain))
    inputs=[read(OUT/'cases'/f'{case}.json')['inputs'] for case in sorted(cases)]
    reference=[(x['kind'],x['x']) for x in inputs[0]]
    assert all([(x['kind'],x['x']) for x in xs]==reference for xs in inputs)
    plan=dict(stage_index=stage_index,mode=args.mode,created_unix=time.time(),reason=args.reason,
              adaptive=True,selection_scope='Only the lanes and radix values named in this invocation. Later choices need a new plan; no retrospective edits.',
              bits=args.bits,lanes=args.lanes,intervals=args.intervals,
              rounds=1 if args.mode=='screen' else args.rounds,order=order,total_real_inputs=10000,
              batch_size=10000,total_runs=len(order),settings=specs,
              prior_evidence_hashes={str(p):sha(p) for p in prior},
              preflight='Before timing, each (bits,lanes) requires packed prove+independent verify on HR_tails_h0.25_check.json, including active-lane and ragged-row binding tests. Existing same-source/binary/case evidence can be reused only after all fingerprints match. Previously completed bounded-core four-case boundary checks remain separate evidence. Preflight setup is unmeasured and may use separate correctness parameters.',
              rust_source_sha256=sha(RUST),binary_sha256=sha(BINARY),
              source_sha256=sha(SOURCE),hashes={str(p):sha(p) for p in dict.fromkeys(protected)},
              protocol='Same frozen 10000 inputs, coefficients and outputs per case; one batch/proof with arbitrary packing lanes, public values distributed across lanes, common tables. Every setting applied to both YC-style and TH. Fresh processes, four threads, one warmup. Original params shared and separately prepared. Independent verifier for every formal/warmup proof and wrong-output rejection.',
              primary='Total full-workload formal pipeline plus valid verification seconds; formal sampled RSS and whole-process lifetime RSS. Smaller row count alone is not success.',
              reported=['pure proof time','full formal pipeline time','valid verification','actual complete prover/verifier process times','params/keygen','formal and lifetime memory','proof bytes','same-lane TH versus YC-style','best measured setting for each method'],
              limitations='Initial screens are single observations, not confirmed speed claims. Confirmation uses named round count. Method-specific best is only over tested settings. Three rounds cannot perfectly balance each pair; all outcomes retained. Actual verifier process time includes negative checks. This is a local GELU proof, not a complete model or equal-error YC comparison.')
    path=PACK/'plans'/f'{stage_index:03d}_{args.mode}.json'
    save(path,plan,exclusive=True)
    path.with_suffix('.sha256').write_text(sha(path)+'\n')
    return plan,path


def command(args, log, bits, lanes):
    env=dict(os.environ,RAYON_NUM_THREADS='4',RANGE_DIGIT_BITS=str(bits),
             PACKING_LANES=str(lanes),ALLOW_LARGE_RANGE_TABLE='1' if bits==8 else '0')
    start=time.monotonic()
    with log.open('x') as f:
        subprocess.run([str(BINARY),*map(str,args)],env=env,check=True,stdout=f,stderr=subprocess.STDOUT)
    return time.monotonic()-start


def preflight(plan, bits, lanes):
    check_frozen(plan)
    target=PACK/'correctness'/f'B{bits}_L{lanes}'
    evidence=target/'preflight_evidence.json'
    expected=dict(bits=bits,lanes=lanes,source_sha256=plan['rust_source_sha256'],
                  binary_sha256=plan['binary_sha256'],case_sha256=sha(CHECK_CASE))
    if target.exists():
        assert evidence.exists(), f'Incomplete preflight retained at {target}; inspect before retrying'
        record=read(evidence)
        assert all(record[k]==v for k,v in expected.items()), f'Preflight fingerprint mismatch: {target}'
        assert all(sha(Path(p))==digest for p,digest in record['artifacts'].items())
        assert record['passed']
        return dict(directory=str(target.relative_to(OUT)),reused=True,evidence_sha256=sha(evidence))
    command(['prove',CHECK_CASE,target],Path(str(target)+'.log'),bits,lanes)
    command(['verify',target/'public.json',target],Path(str(target)+'.verify.log'),bits,lanes)
    check=read(target/'verification.json');independent=read(target/'independent_verification.json')
    assert check['passed'] and independent['passed'] and not independent['loaded_witness']
    assert check['packing_lanes']==lanes and check['physical_range_rows']==1<<bits
    assert check['ragged_lane_binding_passed'] and check['every_active_lane_wrong_public_proof_rejected']
    assert check['wrong_public_rejected'] and check['corrupt_proof_rejected'] and check['changed_table_key_rejected']
    artifacts={str(p):sha(p) for p in target.rglob('*') if p.is_file()}
    save(evidence,dict(**expected,passed=True,created_unix=time.time(),artifacts=artifacts),exclusive=True)
    print(f'Packing preflight passed: {bits}b L{lanes}',flush=True)
    return dict(directory=str(target.relative_to(OUT)),reused=False,evidence_sha256=sha(evidence))


def measure(plan,row):
    check_frozen(plan)
    suffix=f"_r{row['round']}" if plan['mode']=='confirmation' else ''
    label=f"{plan['stage_index']:03d}_{row['bits']}b_L{row['lanes']}_{row['case']}{suffix}"
    target=PACK/plan['mode']/label
    assert not target.exists()
    state=dict(state='running',stage='packing',mode=plan['mode'],stage_index=plan['stage_index'],
               **row,updated_unix=time.time())
    save(PACK/'status.json',state);save(OUT/'status.json',state)
    proc=command(['bench',OUT/'cases'/f"{row['case']}.json",target,OUT/'params',10000],
                 Path(str(target)+'.log'),row['bits'],row['lanes'])
    verify_proc=command(['verify_stream',target],Path(str(target)+'.verify.log'),row['bits'],row['lanes'])
    t=read(target/'timing.json');v=read(target/'independent_verification.json')
    expected=read(OUT/'cases'/f"{row['case']}.json")
    assert read(target/'public.json')==expected['inputs']
    assert t['inputs']==10000 and t['formal_proofs']==1 and t['padded_inputs']==0
    assert t['packing_lanes']==row['lanes'] and t['actual_input_rows']==math.ceil(10000/row['lanes'])
    assert t['range_lookup_rows']==1<<row['bits']
    assert t['coefficient_table_copies']==t['range_table_copies']==1
    assert sum(b['real_inputs'] for b in t['batches'])==10000
    assert v['passed'] and v['warmup_verified'] and not v['loaded_witness'] and v['formal_proofs_checked']==1
    assert all(c['verified'] and c['wrong_output_rejected'] and c['last_packed_input_output_rejected'] for c in v['checks'])
    assert t['total_proof_bytes']==v['total_proof_bytes']==sum(b['proof_bytes'] for b in t['batches'])
    check_trace(target/'formal_rss.json',t['peak_rss_bytes'],t['max_sampling_gap_seconds'])
    check_trace(target/'verification_rss.json',v['peak_rss_bytes'],v['max_sampling_gap_seconds'])
    result=dict(stage_index=plan['stage_index'],mode=plan['mode'],directory=str(target.relative_to(OUT)),
                rust_source_sha256=plan['rust_source_sha256'],binary_sha256=plan['binary_sha256'],
                **row,**t)
    result.update(valid_verify_seconds=v['valid_verify_seconds'],
                  prove_plus_valid_verify_seconds=t['formal_wall_seconds']+v['valid_verify_seconds'],
                  actual_prover_process_seconds=proc,actual_verifier_process_seconds=verify_proc,
                  verifier_peak_rss_bytes=v['peak_rss_bytes'],
                  verifier_lifetime_peak_rss_bytes=v['process_lifetime_peak_rss_bytes'],
                  original_timing=t,original_verification=v)
    save(target/'combined_measurement.json',result,exclusive=True)
    print(f"Packing stage {plan['stage_index']} {plan['mode']} r{row['round']} {row['bits']}b L{row['lanes']} {row['case']}: full={t['formal_wall_seconds']:.4f}s verify={v['valid_verify_seconds']:.4f}s formalRSS={t['peak_rss_bytes']/2**20:.2f}MiB lifetimeRSS={t['process_lifetime_peak_rss_bytes']/2**20:.2f}MiB",flush=True)
    return result


def aggregate(results):
    groups={}
    for row in results:
        groups.setdefault((row['mode'],row['bits'],row['lanes'],row['case']),[]).append(row)
    output=[]
    median=['formal_wall_seconds','total_prove_seconds','total_witness_and_proof_seconds',
            'valid_verify_seconds','prove_plus_valid_verify_seconds','keygen_seconds',
            'params_load_seconds','actual_prover_process_seconds','actual_verifier_process_seconds']
    maximum=['peak_rss_bytes','process_lifetime_peak_rss_bytes','verifier_peak_rss_bytes',
             'verifier_lifetime_peak_rss_bytes','max_sampling_gap_seconds']
    fixed=['mode','bits','lanes','case','method','interval','domain_rows','advice_columns',
           'lookup_arguments','fixed_columns','instance_columns','total_proof_bytes','actual_input_rows']
    for rows in groups.values():
        assert all(all(r[k]==rows[0][k] for r in rows) for k in fixed)
        item={k:rows[0][k] for k in fixed};item['repeats']=len(rows)
        item.update({k:statistics.median(r[k] for r in rows) for k in median})
        item.update({k:max(r[k] for r in rows) for k in maximum})
        output.append(item)
    return output


def make_summary(plan, results):
    current=aggregate(results);pairs=[]
    for bits in plan['bits']:
        for lanes in plan['lanes']:
            for h in plan['intervals']:
                a=next(r for r in current if r['bits']==bits and r['lanes']==lanes and r['case']==f'H_uniform_h{h}')
                b=next(r for r in current if r['bits']==bits and r['lanes']==lanes and r['case']==f'HR_tails_h{h}')
                keys=['formal_wall_seconds','prove_plus_valid_verify_seconds','peak_rss_bytes','process_lifetime_peak_rss_bytes']
                pairs.append(dict(bits=bits,lanes=lanes,interval=h,comparison='TH versus YC-style, same packing/radix',
                                  **{k+'_change_percent':100*(b[k]/a[k]-1) for k in keys}))
    # Keep single-screen and repeated-confirmation evidence distinct; never pool them.
    all_results=list(results)
    for p in sorted((PACK/'stages').glob('*_result.json')):
        prior=read(p)
        if prior['plan']['binary_sha256']==plan['binary_sha256'] and prior['plan']['rust_source_sha256']==plan['rust_source_sha256']:
            all_results+=prior['results']
    observed=aggregate(all_results);best=[]
    for mode,case in sorted({(r['mode'],r['case']) for r in observed}):
        choices=[r for r in observed if r['mode']==mode and r['case']==case]
        fastest=min(choices,key=lambda r:r['prove_plus_valid_verify_seconds'])
        smallest=min(choices,key=lambda r:r['process_lifetime_peak_rss_bytes'])
        best.append(dict(mode=mode,case=case,fastest_tested=fastest,lowest_lifetime_memory_tested=smallest,
                         scope='Only completed tested settings using the same frozen Rust source/binary; screen and confirmation ranked separately. Different setting repeat counts remain explicit.'))
    return dict(current=current,same_lane_comparison=pairs,best_observed_per_method=best)


def report(plan, summary, path):
    lines=['# 自適應 packing：完整10,000筆實測', '',
           f"階段 {plan['stage_index']}，{plan['mode']}；新增設定原因：{plan['reason']}",
           '每次追加先凍結計畫與已知結果指紋，不回寫早先選擇。所有設定對YC-style與TH使用相同10,000筆、既有係數及公開值；不以列數較少當作速度改善。', '',
           '| 方法 | 範圍表列數 | 每列筆數 | 電路列數 | 全部證明秒 | 有效驗證秒 | 合計秒 | 正式最高MiB | 整程序最高MiB | 證明KiB | 次數 |',
           '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for s in summary['current']:
        lines.append(f"| {s['case']} | {1<<s['bits']} | {s['lanes']} | {s['domain_rows']} | {s['formal_wall_seconds']:.4f} | {s['valid_verify_seconds']:.4f} | {s['prove_plus_valid_verify_seconds']:.4f} | {s['peak_rss_bytes']/2**20:.2f} | {s['process_lifetime_peak_rss_bytes']/2**20:.2f} | {s['total_proof_bytes']/1024:.2f} | {s['repeats']} |")
    lines+=['','時間為中位數；記憶體取最高值。正式時間包括全部內部值準備、證明與寫檔，不含載入參數、建立金鑰、暖機和驗證；這些另有完整程序實測時間。整程序記憶體包含建立金鑰與暖機。', '',
            '## 相同packing配置的TH／YC-style差異', '',
            '| interval | 範圍表列數 | 每列筆數 | 證明＋驗證變化 | 正式記憶體變化 | 整程序記憶體變化 |',
            '|---|---:|---:|---:|---:|---:|']
    for s in summary['same_lane_comparison']:
        lines.append(f"| {s['interval']} | {1<<s['bits']} | {s['lanes']} | {s['prove_plus_valid_verify_seconds_change_percent']:+.2f}% | {s['peak_rss_bytes_change_percent']:+.2f}% | {s['process_lifetime_peak_rss_bytes_change_percent']:+.2f}% |")
    lines+=['','變化是本階段各方法中位時間／最大記憶體的比值；負值代表TH較低，正值代表TH較高，不預設TH勝出。', '',
            '## 每個方法目前已測最佳', '',
            '| 證據 | 方法 | 最快範圍表／每列筆數 | 最快合計秒 | 最省記憶體範圍表／每列筆數 | 最低整程序MiB |',
            '|---|---|---|---:|---|---:|']
    for b in summary['best_observed_per_method']:
        fast=b['fastest_tested'];small=b['lowest_lifetime_memory_tested']
        lines.append(f"| {b['mode']} | {b['case']} | {1<<fast['bits']}／{fast['lanes']} | {fast['prove_plus_valid_verify_seconds']:.4f} | {1<<small['bits']}／{small['lanes']} | {small['process_lifetime_peak_rss_bytes']/2**20:.2f} |")
    lines+=['','僅限同一程式指紋下已完成的設定。初篩與多輪確認分開排名，不把一次初篩視為穩定優勢，不宣稱全域最佳。較小表格能否帶來實際優勢，須同時看同配置比較與各方法自己最佳配置。',
            '完整金鑰建立時間、完整程序時間、欄數、每份證明大小、驗證資料與記憶體軌跡保留於本階段JSON及各量測目錄。完整驗證程序另包含暖機與故意改錯資料的檢查，其程序時間不等於正常使用只驗合法證明的時間。',
            '這是既有局部GELU資料與共同四係數YC-style控制版，不是原YC程式逐位重跑、同誤差配對或完整模型證明。本機非獨占；最高抽樣記憶體不保證瞬時峰值。','']
    path.write_text('\n'.join(lines))


def main(args):
    ensure_idle()
    PACK.mkdir(exist_ok=True)
    for name in ['plans','stages','screen','confirmation','correctness']:
        (PACK/name).mkdir(exist_ok=True)
    lock=PACK/'measurement.lock'
    with lock.open('x') as f:
        json.dump(dict(pid=os.getpid(),created_unix=time.time(),source=str(SOURCE)),f)
    started=False
    try:
        ensure_idle()
        indexes=[int(p.stem.split('_')[0]) for p in (PACK/'plans').glob('*.json')]
        index=max(indexes,default=0)+1
        plan,plan_path=prepare_plan(args,index)
        print(f'Frozen stage plan: {plan_path}',flush=True)
        results=[];raw_path=PACK/'stages'/f'{index:03d}_{args.mode}_raw.json'
        started=True
        state=dict(state='running',stage='packing_preflight',stage_index=index,mode=args.mode,updated_unix=time.time())
        save(PACK/'status.json',state);save(OUT/'status.json',state)
        preflights=[]
        for bits in args.bits:
            for lanes in args.lanes:
                preflights.append(preflight(plan,bits,lanes))
        save(PACK/'stages'/f'{index:03d}_{args.mode}_preflights.json',preflights,exclusive=True)
        for row in plan['order']:
            started=True
            results.append(measure(plan,row))
            save(raw_path,results)
        check_frozen(plan)
        summary=make_summary(plan,results)
        result_path=PACK/'stages'/f'{index:03d}_{args.mode}_result.json'
        save(result_path,dict(passed=True,plan=plan,plan_sha256=sha(plan_path),raw_sha256=sha(raw_path),
                              results=results,summary=summary),exclusive=True)
        report(plan,summary,result_path.with_suffix('.md'))
        state=dict(state='measurement_complete',stage='packing',stage_index=index,mode=args.mode,runs=len(results),updated_unix=time.time())
        save(PACK/'status.json',state);save(OUT/'status.json',state)
        print(f'Packing stage complete: {result_path}',flush=True)
    except BaseException as error:
        if started:
            state=dict(state='measurement_failed',stage='packing',error=str(error),updated_unix=time.time())
            save(PACK/'status.json',state);save(OUT/'status.json',state)
        raise
    finally:
        lock.unlink()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=['screen','confirmation'])
    parser.add_argument('--lanes',type=int,nargs='+',required=True)
    parser.add_argument('--bits',type=int,nargs='+',choices=[4,8],default=[4])
    parser.add_argument('--intervals',nargs='+',choices=['0.25','0.5'],default=['0.25'])
    parser.add_argument('--rounds',type=int,default=3,help='confirmation repeats; screen always one')
    parser.add_argument('--reason',required=True,help='why these lanes/radix values were chosen using known evidence')
    args=parser.parse_args()
    assert all(1<=x<=256 for x in args.lanes)
    assert len(set(args.lanes))==len(args.lanes) and len(set(args.bits))==len(args.bits)
    assert len(set(args.intervals))==len(args.intervals) and args.rounds>=1
    main(args)
