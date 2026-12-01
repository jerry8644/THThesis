"""Additive, frozen confirmation of a screened memory/time trade-off.

Prepare freezes the extra experiment only; run refuses to start until the
original driver has completed. The original driver, selection and report are
never edited. All benchmarks run serially in fresh processes via its measure().
"""
import argparse
import json
from pathlib import Path
import statistics
import time

import benchmark_small_table_many_inputs as base

OUT = base.OUT
NAMES = ['bounded256_all', 'bounded256_b960']
PLAN = OUT / 'memory_tradeoff_plan.json'
PLAN_SHA = OUT / 'memory_tradeoff_plan.sha256'
SOURCE = Path(__file__).resolve()
CASE_ORDER = [base.CASES, list(reversed(base.CASES)), base.CASES[2:] + base.CASES[:2]]


def schedule():
    rows = []
    for turn, cases in enumerate(CASE_ORDER):
        for case in cases:
            index = base.CASES.index(case)
            names = NAMES if (turn + index) % 2 == 0 else list(reversed(NAMES))
            for name in names:
                rows.append(dict(round=turn+1, case=case, config=name))
    assert len(rows) == 24
    assert len({(r['round'], r['case'], r['config']) for r in rows}) == 24
    return rows


def prepare():
    assert not PLAN.exists() and not PLAN_SHA.exists(), 'refusing to replace frozen additive plan'
    original = base.read(OUT/'execution_plan.json')
    base.assert_frozen(original)
    screen = base.read(OUT/'screen_raw.json')
    selection = base.read(OUT/'selection_freeze.json')
    assert selection['screen_raw_sha256'] == base.sha(OUT/'screen_raw.json')
    assert selection['selected'] == 'bounded256_all'
    assert all(any(r['config'] == n and r['case'] == c for r in screen)
               for n in NAMES for c in base.CASES[:2])
    protected = [SOURCE, Path(base.__file__).resolve(), OUT/'execution_plan.json',
                 OUT/'execution_plan.sha256', OUT/'selection_freeze.json',
                 OUT/'selection_freeze.sha256', OUT/'screen_raw.json',
                 OUT/'parameter_hashes.json', OUT/'protocol.json']
    protected += sorted((OUT/'params').glob('*.bin'))
    plan = dict(
        purpose='Additive confirmation of the lower-memory bounded256_b960 option versus bounded256_all. Selected after screen; does not rewrite the original predeclared selection or confirmation.',
        created_unix=time.time(), stage='memory_confirmation',
        configs={n:base.CONFIGS[n] for n in NAMES}, cases=base.CASES,
        total_real_inputs_per_run=10000, rounds=3, runs=24, order=schedule(),
        ordering='Within each case, AB/BA alternates across rounds; over all 12 pairs there are 6 AB and 6 BA. Both methods and intervals have varied case order. Three repetitions cannot give an exact 50/50 order for each single case.',
        precondition='Original status.state must be measurement_complete and summary.json must exist before starting. No parallel benchmarks.',
        reuse='Use original measure(), source binaries, frozen cases and common-derived parameters. One warmup batch, one complete 10000-real-input workload per fresh process. Each proof independently verified and wrong output rejected.',
        endpoints=dict(primary_time='formal_wall_seconds + valid_verify_seconds for all 10000 inputs',
                       formal_time='all batches including witnesses, proof construction, proof writes and gaps; excludes setup/warmup/verification',
                       memory='formal sampled maximum and OS process lifetime peak both retained; latter includes keygen/warmup',
                       additional=['proof count and total bytes', 'keygen and parameter load time', 'actual full prover/verifier process wall times', 'paired differences for all three rounds']),
        reporting='Report every run and each case separately; median time, maximum memory, all paired ratios. Do not claim a universal winner when memory improves but time worsens. Prior screen measurements are not pooled into confirmation.',
        limitations='Local GELU proof only, same archived 10000 inputs and coefficients. YC-style common coefficient encoding, not original YC code or equal-error comparison. Machine not exclusive. Three rounds only. Separate verifier process includes negative checks, so its total wall is not pure production verification.',
        original_hashes=original['hashes'], hashes={str(p):base.sha(p) for p in protected})
    base.save(PLAN, plan)
    PLAN_SHA.write_text(base.sha(PLAN)+'\n')
    print(f'Frozen additive plan: {PLAN}; no benchmark started', flush=True)


def load_and_verify_plan():
    assert PLAN.exists() and PLAN_SHA.exists()
    assert base.sha(PLAN) == PLAN_SHA.read_text().strip()
    plan = base.read(PLAN)
    base.assert_frozen(plan)
    for path,digest in plan['original_hashes'].items():
        assert base.sha(Path(path)) == digest, path
    original = base.read(OUT/'execution_plan.json')
    base.assert_frozen(original)
    assert plan['configs'] == {n:list(base.CONFIGS[n]) for n in NAMES}
    assert plan['order'] == schedule()
    return plan, original


def check_trace(path, peak, gap):
    trace = base.read(path)
    assert len(trace)>=2 and trace[0][0] == 0
    assert all(a[0]<=b[0] for a,b in zip(trace,trace[1:]))
    assert peak == max(r[1] for r in trace)
    assert gap == max(b[0]-a[0] for a,b in zip(trace,trace[1:]))


def validate_measurement(result):
    target = OUT/result['directory']
    check_trace(target/'formal_rss.json', result['peak_rss_bytes'], result['max_sampling_gap_seconds'])
    verifier = base.read(target/'independent_verification.json')
    check_trace(target/'verification_rss.json', verifier['peak_rss_bytes'], verifier['max_sampling_gap_seconds'])
    assert result['formal_proofs'] == (1 if result['config']=='bounded256_all' else 11)
    assert result['padded_inputs'] == (0 if result['config']=='bounded256_all' else 560)
    assert all(r['verified'] and r['wrong_output_rejected'] for r in verifier['checks'])
    assert sum(r['proof_bytes'] for r in result['batches']) == result['total_proof_bytes']
    assert sum(r['proof_seconds'] for r in result['batches']) == result['total_prove_seconds']


def summary_and_report(results, original_report_hashes):
    assert len(results)==24
    summary = []
    median_keys = ['formal_wall_seconds','total_prove_seconds','total_witness_and_proof_seconds',
                   'valid_verify_seconds','prove_plus_valid_verify_seconds','keygen_seconds',
                   'params_load_seconds','actual_prover_process_seconds','actual_verifier_process_seconds']
    max_keys = ['peak_rss_bytes','process_lifetime_peak_rss_bytes','verifier_peak_rss_bytes',
                'verifier_lifetime_peak_rss_bytes','max_sampling_gap_seconds']
    for case in base.CASES:
        for name in NAMES:
            rows = [r for r in results if r['case']==case and r['config']==name]
            assert len(rows)==3 and sorted(r['round'] for r in rows)==[1,2,3]
            fixed = ['batch_size','domain_rows','formal_proofs','padded_inputs','total_proof_bytes',
                     'advice_columns','lookup_arguments','range_lookup_rows']
            assert all(all(r[k]==rows[0][k] for k in fixed) for r in rows)
            item = dict(case=case,config=name,repeats=3,**{k:rows[0][k] for k in fixed})
            item.update({k:statistics.median(r[k] for r in rows) for k in median_keys})
            item.update({k:max(r[k] for r in rows) for k in max_keys})
            summary.append(item)
    paired=[]
    compare_keys=['formal_wall_seconds','prove_plus_valid_verify_seconds','peak_rss_bytes',
                  'process_lifetime_peak_rss_bytes','total_proof_bytes','keygen_seconds',
                  'actual_prover_process_seconds','actual_verifier_process_seconds']
    for case in base.CASES:
        pairs=[]
        for turn in [1,2,3]:
            a=next(r for r in results if r['case']==case and r['config']==NAMES[0] and r['round']==turn)
            b=next(r for r in results if r['case']==case and r['config']==NAMES[1] and r['round']==turn)
            pairs.append(dict(round=turn,**{k+'_change_percent':100*(b[k]/a[k]-1) for k in compare_keys}))
        item=dict(case=case,comparator='bounded256_b960 versus bounded256_all',pairs=pairs,
                  **{k+'_median_paired_change_percent':statistics.median(r[k+'_change_percent'] for r in pairs) for k in compare_keys},
                  **{k+'_lower_rounds':sum(r[k+'_change_percent']<0 for r in pairs) for k in compare_keys})
        paired.append(item)
    all_formal_proofs=sum(r['formal_proofs'] for r in results)
    complete=dict(passed=True,plan_sha256=base.sha(PLAN),raw_sha256=base.sha(OUT/'memory_confirmation_raw.json'),
                  runs=24,formal_proofs=all_formal_proofs,warmup_proofs=24,summary=summary,paired=paired,
                  original_reports_unchanged=original_report_hashes)
    base.save(OUT/'memory_summary.json',complete)
    lines=['# 追加確認：少量時間換較低記憶體是否值得', '',
           '這是初步篩選後新增的確認實驗；原始選擇規則、三方案確認與報告完整保留。',
           '每個設定仍完整處理同一批10,000筆，既有係數、輸出及256列範圍表不變。比較單份10,000筆與每批960筆，共11份、最後補560筆且公開綁定。',
           '四種方法/間距各三輪配對，合計24個全新證明程序，串行執行；每程序暖機一批。全部正式及暖機證明由獨立程序驗證。', '',
           '## 全部10,000筆的成本', '',
           '| 方法 | 每批 | 全部證明秒 | 有效驗證秒 | 合計秒 | 正式最高MiB | 整程序最高MiB | 證明總KiB |',
           '|---|---:|---:|---:|---:|---:|---:|---:|']
    for s in summary:
        lines.append(f"| {s['case']} | {s['batch_size']} | {s['formal_wall_seconds']:.4f} | {s['valid_verify_seconds']:.4f} | {s['prove_plus_valid_verify_seconds']:.4f} | {s['peak_rss_bytes']/2**20:.2f} | {s['process_lifetime_peak_rss_bytes']/2**20:.2f} | {s['total_proof_bytes']/1024:.2f} |")
    lines += ['', '時間取三輪中位數；每個時間欄獨立取中位數，合計欄是逐次先相加後取中位數。記憶體取三輪最大值。正式時間包括全部內部值準備、證明產生、寫檔和批間操作，不包括共用金鑰建立、暖機或驗證。', '',
              '## 同輪配對差異：960筆相對10,000筆', '',
              '| 方法 | 證明＋驗證變化 | 正式記憶體變化 | 整程序記憶體變化 | 合計更快輪數 | 整程序記憶體較低輪數 |',
              '|---|---:|---:|---:|---:|---:|']
    for p in paired:
        lines.append(f"| {p['case']} | {p['prove_plus_valid_verify_seconds_median_paired_change_percent']:+.2f}% | {p['peak_rss_bytes_median_paired_change_percent']:+.2f}% | {p['process_lifetime_peak_rss_bytes_median_paired_change_percent']:+.2f}% | {p['prove_plus_valid_verify_seconds_lower_rounds']}/3 | {p['process_lifetime_peak_rss_bytes_lower_rounds']}/3 |")
    lines += ['', '變化為每輪配對比例的中位數，所有輪次明細保留在memory_summary.json；不是將兩個獨立中位數相除。記憶體下降但時間增加時，應呈現取捨，不稱同時更快更省。', '',
              '## 一次性建立與整個程序', '',
              '| 方法 | 每批 | 載入參數秒 | 建立金鑰秒 | 完整證明程序秒 | 完整驗證程序秒 | 驗證程序最高MiB |',
              '|---|---:|---:|---:|---:|---:|---:|']
    for s in summary:
        lines.append(f"| {s['case']} | {s['batch_size']} | {s['params_load_seconds']:.4f} | {s['keygen_seconds']:.4f} | {s['actual_prover_process_seconds']:.4f} | {s['actual_verifier_process_seconds']:.4f} | {s['verifier_lifetime_peak_rss_bytes']/2**20:.2f} |")
    lines += ['', '完整證明程序是外部實測，包含載入、建立金鑰、暖機、正式證明與輸出等全部工作。完整驗證程序另包含暖機驗證與故意改錯輸出的拒絕檢查，不等同實際使用只驗合法證明的時間。',
              '正式記憶體是全時段1ms目標抽樣的程序最高值，並非保證瞬時峰值；整程序最高值來自作業系統，包含建立金鑰及暖機。',
              '這是局部GELU證明；YC-style是共同四係數控制版，未宣稱原YC程式逐位重跑或同誤差配對。本機非獨占、每組僅三輪，不代表全域最佳或完整模型速度。',
              '全部原始資料、追加跑前計畫、初步篩選指紋、失敗/較慢結果及原報告均保留。', '']
    (OUT/'MEMORY_TRADEOFF.md').write_text('\n'.join(lines))
    return complete


def run():
    plan, original = load_and_verify_plan()
    assert (OUT/'summary.json').exists(), 'original summary missing; do not run alongside original benchmark'
    assert base.read(OUT/'status.json')['state']=='measurement_complete', 'original benchmark not complete'
    assert base.read(OUT/'summary.json')['passed']
    for filename in ['memory_confirmation_raw.json','memory_summary.json','MEMORY_TRADEOFF.md']:
        assert not (OUT/filename).exists(), f'refusing to overwrite {filename}'
    original_reports={str(OUT/f):base.sha(OUT/f) for f in ['summary.json','RESULTS.md','confirmation_raw.json']}
    (OUT/'memory_confirmation').mkdir(exist_ok=False)
    base.save(OUT/'memory_start_evidence.json',dict(original_status=base.read(OUT/'status.json'),
                original_reports=original_reports,plan_sha256=base.sha(PLAN),started_unix=time.time()))
    results=[]
    for row in plan['order']:
        load_and_verify_plan()
        result=base.measure('memory_confirmation',row['config'],row['case'],original,row['round'])
        validate_measurement(result)
        results.append(result)
        base.save(OUT/'memory_confirmation_raw.json',results)
    load_and_verify_plan()
    assert all(base.sha(Path(p))==digest for p,digest in original_reports.items())
    summary_and_report(results,original_reports)
    base.save(OUT/'memory_status.json',dict(state='measurement_complete',runs=24,updated_unix=time.time()))
    # measure() writes the shared status; mark all requested measurements finished.
    base.save(OUT/'status.json',dict(state='measurement_complete',stage='memory_confirmation_complete',
                                   original_runs=base.read(OUT/'summary.json')['runs'],additional_runs=24))
    print(f'Memory trade-off confirmation finished: {OUT/"MEMORY_TRADEOFF.md"}',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--prepare',action='store_true',help='freeze additive plan only; do not benchmark')
    args=parser.parse_args()
    prepare() if args.prepare else run()
