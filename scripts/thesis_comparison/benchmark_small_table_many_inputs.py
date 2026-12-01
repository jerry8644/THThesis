"""Full-workload screening and balanced confirmation; no old files overwritten."""
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import time

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'output/halo2-small-table-many-inputs-2026-11-18'
BIN = ROOT / 'scripts/gelu_proof_bench/target/release'
SRC = ROOT / 'scripts/gelu_proof_bench/src/bin'
CASES = [f'{method}_h{h}' for h in ['0.25', '0.5'] for method in ['H_uniform', 'HR_tails']]
CONFIGS = {
    'original16_all': ('stream_batch_table_bench', 4, 10000),
    'original16_b64': ('stream_batch_table_bench', 4, 64),
    'original16_b960': ('stream_batch_table_bench', 4, 960),
    'bounded16_all': ('stream_bounded_table_bench', 4, 10000),
    'bounded16_b64': ('stream_bounded_table_bench', 4, 64),
    'bounded16_b192': ('stream_bounded_table_bench', 4, 192),
    'bounded16_b960': ('stream_bounded_table_bench', 4, 960),
    'bounded256_all': ('stream_bounded_table_bench', 8, 10000),
    'bounded256_b960': ('stream_bounded_table_bench', 8, 960),
}


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + '\n')


def environment(bits):
    return dict(os.environ, RAYON_NUM_THREADS='4', RANGE_DIGIT_BITS=str(bits),
                ALLOW_LARGE_RANGE_TABLE='1' if bits == 8 else '0')


def call(binary, args, log, bits):
    begin = time.monotonic()
    with log.open('w') as stream:
        subprocess.run([str(BIN / binary), *map(str, args)], env=environment(bits),
                       stdout=stream, stderr=subprocess.STDOUT, check=True)
    return time.monotonic() - begin


def assert_frozen(plan):
    for path, digest in plan['hashes'].items():
        assert sha(Path(path)) == digest, path


def measure(stage, name, case, plan, round_number=0):
    binary, bits, batch = CONFIGS[name]
    prefix = f'r{round_number}_' if round_number else ''
    target = OUT / stage / f'{prefix}{name}_{case}'
    assert not target.exists(), target
    assert_frozen(plan)
    save(OUT / 'status.json', dict(stage=stage, config=name, case=case, round=round_number,
                                  state='running', updated_unix=time.time()))
    proc_wall = call(binary, ['bench', OUT/'cases'/f'{case}.json', target, OUT/'params', batch],
                     Path(str(target)+'.log'), bits)
    verifier_wall = call(binary, ['verify_stream', target], Path(str(target)+'.verify.log'), bits)
    t = read(target/'timing.json')
    v = read(target/'independent_verification.json')
    original = read(OUT/'cases'/f'{case}.json')
    assert read(target/'public.json') == original['inputs']
    assert t['inputs'] == 10000 and v['passed'] and not v['loaded_witness']
    assert sum(b['real_inputs'] for b in t['batches']) == 10000
    assert t['formal_proofs'] == math.ceil(10000/batch) == v['formal_proofs_checked']
    assert t['range_lookup_rows'] == 2**bits
    assert t['total_proof_bytes'] == v['total_proof_bytes']
    result = dict(stage=stage, config=name, case=case, round=round_number,
                  directory=str(target.relative_to(OUT)), **t)
    result.update(valid_verify_seconds=v['valid_verify_seconds'],
                  prove_plus_valid_verify_seconds=t['formal_wall_seconds']+v['valid_verify_seconds'],
                  verifier_peak_rss_bytes=v['peak_rss_bytes'],
                  verifier_lifetime_peak_rss_bytes=v['process_lifetime_peak_rss_bytes'],
                  actual_prover_process_seconds=proc_wall,
                  actual_verifier_process_seconds=verifier_wall)
    save(target/'combined_measurement.json', result)
    print(f"{stage} r{round_number} {name} {case}: all10000={t['formal_wall_seconds']:.3f}s, "
          f"formalRSS={t['peak_rss_bytes']/2**20:.1f}MiB, lifetimeRSS={t['process_lifetime_peak_rss_bytes']/2**20:.1f}MiB, "
          f"verify={v['valid_verify_seconds']:.3f}s, proofs={t['formal_proofs']}", flush=True)
    return result


def summarize(results):
    groups = {}
    for r in results:
        groups.setdefault((r['config'], r['case']), []).append(r)
    summary = []
    for (config, case), rows in groups.items():
        item = dict(config=config, case=case, repeats=len(rows),
                    domain_rows=rows[0]['domain_rows'], advice_columns=rows[0]['advice_columns'],
                    lookups=rows[0]['lookup_arguments'], range_rows=rows[0]['range_lookup_rows'],
                    batch_size=rows[0]['batch_size'], proofs=rows[0]['formal_proofs'],
                    total_proof_bytes=rows[0]['total_proof_bytes'])
        for key in ['formal_wall_seconds', 'total_prove_seconds', 'valid_verify_seconds',
                    'prove_plus_valid_verify_seconds', 'keygen_seconds', 'params_load_seconds',
                    'actual_prover_process_seconds', 'actual_verifier_process_seconds']:
            item[key] = statistics.median(r[key] for r in rows)
        for key in ['peak_rss_bytes', 'process_lifetime_peak_rss_bytes',
                    'verifier_peak_rss_bytes', 'verifier_lifetime_peak_rss_bytes',
                    'max_sampling_gap_seconds']:
            item[key] = max(r[key] for r in rows)
        summary.append(item)
    for s in summary:
        base = next(r for r in summary if r['case'] == s['case'] and r['config'] == 'original16_all')
        for key in ['formal_wall_seconds', 'prove_plus_valid_verify_seconds', 'peak_rss_bytes',
                    'process_lifetime_peak_rss_bytes']:
            s[key+'_change_percent'] = 100*(s[key]/base[key]-1)
    return summary


def report(screen, confirmed, selection):
    summary = summarize(confirmed)
    save(OUT/'summary.json', dict(passed=True, confirmation=summary, selection=selection,
                                 screen=summarize(screen), runs=len(screen)+len(confirmed)))
    lines = ['# 小表格、大量 input：完整 10,000 筆實測', '',
        '固定相同10,000個GELU輸入、既有係數與全部輸出；兩方法都接受相同電路調整。',
        'YC-style 是共同四係數控制版，不是原YC編碼逐位重跑，也不是等誤差配對。',
        '原16列範圍表保留，256列組經使用者明確允許另作對照。每組4個執行緒，逐個程序串行量測。', '',
        '正式時間涵蓋全部批次的公開值/內部計算值準備、產生證明、寫入證明檔與批間操作；不含共用金鑰建立、暖機和驗證。驗證另列，完整程序實測時間另存JSON。',
        '記憶體同列正式全時段最高抽樣值及作業系統記錄的整程序最高值（後者含金鑰建立與暖機）。抽樣目標1ms，並非保證抓到瞬時峰值。', '',
        '## 三輪確認結果', '',
        '| 方法 | 設計 | 每批input | 每份列數 | 全部證明秒 | 時間變化 | 正式最高MiB | 整程序最高MiB | 有效驗證秒 | 證明總KiB |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for s in summary:
        lines.append(f"| {s['case']} | {s['config']} | {s['batch_size']} | {s['domain_rows']} | {s['formal_wall_seconds']:.4f} | {s['formal_wall_seconds_change_percent']:+.2f}% | {s['peak_rss_bytes']/2**20:.2f} | {s['process_lifetime_peak_rss_bytes']/2**20:.2f} | {s['valid_verify_seconds']:.4f} | {s['total_proof_bytes']/1024:.2f} |")
    lines += ['', '時間取三輪中位數；記憶體取三輪最大值，不排除較慢結果。每輪更換順序，全部證明由獨立程序驗證，逐份錯誤輸出必須被拒絕。', '',
              '## 初步篩選：全部失敗或較慢設定也保留', '',
              '下表每格只一次完整10,000筆，供挑選確認設定，不作穩定排名證據。', '',
              '| 方法 | 設計 | 全部證明秒 | 正式最高MiB | 整程序最高MiB | 有效驗證秒 | 份數 |',
              '|---|---|---:|---:|---:|---:|---:|']
    for r in screen:
        lines.append(f"| {r['case']} | {r['config']} | {r['formal_wall_seconds']:.4f} | {r['peak_rss_bytes']/2**20:.2f} | {r['process_lifetime_peak_rss_bytes']/2**20:.2f} | {r['valid_verify_seconds']:.4f} | {r['formal_proofs']} |")
    lines += ['', '數值與限制：輸入來自既有一段64 tokens模型資料的12層固定選點，不代表全模型全部輸入。全部固定點完整範圍另作整數界驗證。只量局部GELU證明，未證明完整GPT-2或實測PPL。',
              '本機非獨占。不同範圍表與分批對兩方法公平使用，但未窮盡所有電路設計，不宣稱全域最優。', '',
              '官方依據見 OFFICIAL_RESEARCH.md，程式/數值與量測獨立審查見 COST_AUDIT.md 及 audit 檔案。', '']
    (OUT/'RESULTS.md').write_text('\n'.join(lines))


def main():
    assert not (OUT/'execution_plan.json').exists()
    for d in ['source', 'screen', 'confirmation', 'correctness']:
        (OUT/d).mkdir(exist_ok=False)
    protected = [Path(__file__), SRC/'stream_batch_table_bench.rs', SRC/'stream_bounded_table_bench.rs',
                 BIN/'stream_batch_table_bench', BIN/'stream_bounded_table_bench',
                 ROOT/'scripts/gelu_proof_bench/Cargo.lock', ROOT/'scripts/gelu_proof_bench/Cargo.toml']
    protected += sorted((OUT/'cases').glob('*.json'))
    for p in protected:
        if p.suffix in ['.py', '.rs', '.lock', '.toml']:
            shutil.copyfile(p, OUT/'source'/p.name)
    plan = dict(configs=CONFIGS, total_inputs=10000, confirmation_rounds=3,
        source_protocol_sha256=sha(OUT/'protocol.json'),
        amendment='User explicitly authorized additional256-row range table; original16 retained.',
        screen_order=list(CONFIGS), screen_cases=CASES[:2],
        selection='Always confirm original16_all and bounded16_all; select other config with lowest geometric mean of proof-pipeline+valid-verification ratios across both h0.25 methods, requiring formal and lifetime memory reductions versus original for both. If selected duplicates mandatory config, select next eligible distinct config. All screen runs retained.',
        confirmation_cases=CASES, hashes={str(p):sha(p) for p in protected})
    save(OUT/'execution_plan.json', plan)
    (OUT/'execution_plan.sha256').write_text(sha(OUT/'execution_plan.json')+'\n')
    # Parameters prepared in a distinct process; all sizes descend from the same original k14.
    call('stream_batch_table_bench', ['prepare', ROOT/'output/gelu-large-inputs-head-tail-2026-11-18/params/k14.bin', OUT/'params', 7,8,9,10,11,14], OUT/'prepare_params.log', 4)
    # New circuit: full boundaries/neighbours and real malicious witnesses at both radix choices.
    for bits in [4,8]:
        for case in CASES:
            target=OUT/'correctness'/f'bounded{2**bits}_{case}'
            call('stream_bounded_table_bench', ['prove',OUT/'cases'/f'{case}_check.json',target],Path(str(target)+'.log'),bits)
            call('stream_bounded_table_bench', ['verify',target/'public.json',target],Path(str(target)+'.verify.log'),bits)
            assert read(target/'independent_verification.json')['passed']
            print(f'Correctness passed: bounded{2**bits} {case}',flush=True)
    screen=[]
    for index,name in enumerate(CONFIGS):
        for case in (CASES[:2] if index%2==0 else CASES[1::-1]):
            screen.append(measure('screen',name,case,plan))
            save(OUT/'screen_raw.json',screen)
    eligible=[]
    for name in CONFIGS:
        if name in ['original16_all','bounded16_all']: continue
        ratios=[];ok=True
        for case in CASES[:2]:
            a=next(r for r in screen if r['config']==name and r['case']==case)
            b=next(r for r in screen if r['config']=='original16_all' and r['case']==case)
            ok &= a['peak_rss_bytes']<b['peak_rss_bytes'] and a['process_lifetime_peak_rss_bytes']<b['process_lifetime_peak_rss_bytes']
            ratios.append(a['prove_plus_valid_verify_seconds']/b['prove_plus_valid_verify_seconds'])
        if ok:eligible.append((math.prod(ratios)**.5,name))
    assert eligible
    eligible.sort();chosen=eligible[0][1]
    selection=dict(selected=chosen,eligible_ranked=eligible,screen_raw_sha256=sha(OUT/'screen_raw.json'),
                   confirmation=['original16_all','bounded16_all',chosen])
    save(OUT/'selection_freeze.json',selection)
    (OUT/'selection_freeze.sha256').write_text(sha(OUT/'selection_freeze.json')+'\n')
    confirmed=[];names=selection['confirmation']
    for turn in range(3):
        order=names[turn:]+names[:turn]
        for case in (CASES if turn%2==0 else list(reversed(CASES))):
            for name in order:
                confirmed.append(measure('confirmation',name,case,plan,turn+1))
                save(OUT/'confirmation_raw.json',confirmed)
    assert_frozen(plan)
    report(screen,confirmed,selection)
    save(OUT/'status.json',dict(state='measurement_complete',runs=len(screen)+len(confirmed)))


if __name__=='__main__':
    main()
