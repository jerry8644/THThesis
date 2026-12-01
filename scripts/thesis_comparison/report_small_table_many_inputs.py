"""Reconcile completed whole-workload confirmations without rewriting old reports.

Refuses to publish before original, packing, and memory confirmations complete.
Run only after the coordinating agent has finished all formal measurements.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = ROOT / 'output/halo2-small-table-many-inputs-2026-11-18'
CASES = ['H_uniform_h0.25', 'HR_tails_h0.25', 'H_uniform_h0.5', 'HR_tails_h0.5']
TIME_KEYS = ['formal_wall_seconds', 'total_prove_seconds', 'valid_verify_seconds',
             'prove_plus_valid_verify_seconds', 'params_load_seconds', 'keygen_seconds',
             'actual_prover_process_seconds', 'actual_verifier_process_seconds']
MAX_KEYS = ['peak_rss_bytes', 'process_lifetime_peak_rss_bytes',
            'verifier_peak_rss_bytes', 'verifier_lifetime_peak_rss_bytes',
            'max_sampling_gap_seconds']
LABELS = {
    'original16_all': '原電路・16列表・單份',
    'bounded16_all': '縮緊檢查・16列表・單份',
    'bounded256_all': '縮緊檢查・256列表・單份',
    'packed16_L3': '縮緊檢查・16列表・每列3筆',
    'packed256_L3': '縮緊檢查・256列表・每列3筆',
    'bounded256_b960': '縮緊檢查・256列表・每批960筆',
}


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def change(value, baseline):
    return 100 * (value / baseline - 1)


def mib(value):
    return value / 2**20


def method(case):
    return 'TH' if case.startswith('HR_tails') else 'YC-style'


def interval(case):
    return case.rsplit('_h', 1)[1]


def config(row):
    return row.get('config') or f"packed{2**row['bits']}_L{row['lanes']}"


def same_number(a, b):
    return math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-12)


def validate_run(out, row, files):
    target = out / row['directory']
    tpath, vpath = target/'timing.json', target/'independent_verification.json'
    timing, verification = read(tpath), read(vpath)
    files.update([tpath, vpath, target/'public.json'])
    assert timing['inputs'] == 10000
    assert verification['passed'] and not verification['loaded_witness']
    assert verification['warmup_verified']
    assert verification['formal_proofs_checked'] == timing['formal_proofs']
    assert sum(b['real_inputs'] for b in timing['batches']) == 10000
    assert sum(b['proof_bytes'] for b in timing['batches']) == timing['total_proof_bytes']
    assert verification['total_proof_bytes'] == timing['total_proof_bytes']
    assert all(c['verified'] and c['wrong_output_rejected'] for c in verification['checks'])
    if row.get('packing_lanes', 1) > 1:
        assert all(c['last_packed_input_output_rejected'] for c in verification['checks'])
    assert read(target/'public.json') == read(out/'cases'/f"{row['case']}.json")['inputs']
    for key in ['formal_wall_seconds', 'total_prove_seconds', 'params_load_seconds',
                'keygen_seconds', 'peak_rss_bytes', 'process_lifetime_peak_rss_bytes',
                'total_proof_bytes', 'formal_proofs']:
        assert same_number(row[key], timing[key]), (target, key)
    assert same_number(row['valid_verify_seconds'], verification['valid_verify_seconds'])
    assert same_number(row['prove_plus_valid_verify_seconds'],
                       timing['formal_wall_seconds']+verification['valid_verify_seconds'])


def summarize(rows, source, repeats):
    groups = {}
    for row in rows:
        groups.setdefault((config(row), row['case']), []).append(row)
    result = []
    for (name, case), group in groups.items():
        assert len(group) == repeats
        assert sorted(r['round'] for r in group) == list(range(1, repeats+1))
        fixed = ['domain_rows', 'advice_columns', 'lookup_arguments', 'range_lookup_rows',
                 'batch_size', 'formal_proofs', 'total_proof_bytes', 'function_rows']
        assert all(all(r[key] == group[0][key] for key in fixed) for r in group)
        item = dict(source=source, config=name, case=case, method=method(case),
                    interval=interval(case), repeats=repeats,
                    lanes=group[0].get('packing_lanes', 1),
                    **{key:group[0][key] for key in fixed})
        item.update({key:statistics.median(r[key] for r in group) for key in TIME_KEYS})
        item.update({key:max(r[key] for r in group) for key in MAX_KEYS})
        item['rounds'] = [{key:r[key] for key in ['round', 'directory']+TIME_KEYS+MAX_KEYS}
                          for r in sorted(group, key=lambda r:r['round'])]
        item['all_valid_proofs_verified'] = True
        result.append(item)
    return result


def check_summary(computed, declared, source):
    for item in computed:
        if source == 'packing':
            match = [x for x in declared if x['case']==item['case'] and
                     x['lanes']==item['lanes'] and 2**x['bits']==item['range_lookup_rows']]
        else:
            match = [x for x in declared if x['case']==item['case'] and x['config']==item['config']]
        assert len(match) == 1
        other = match[0]
        assert other['repeats'] == item['repeats']
        for key in TIME_KEYS+MAX_KEYS:
            assert same_number(item[key], other[key]), (source, item['config'], item['case'], key)


def matched_changes(rows, left, right):
    results = []
    keys = ['prove_plus_valid_verify_seconds', 'formal_wall_seconds',
            'peak_rss_bytes', 'process_lifetime_peak_rss_bytes', 'total_proof_bytes']
    for case in CASES:
        pairs = []
        for turn in [1, 2, 3]:
            a = next(r for r in rows if config(r)==left and r['case']==case and r['round']==turn)
            b = next(r for r in rows if config(r)==right and r['case']==case and r['round']==turn)
            pairs.append(dict(round=turn, **{key:change(b[key], a[key]) for key in keys}))
        results.append(dict(case=case, left=left, right=right, pairs=pairs,
                            median_paired_change_percent={key:statistics.median(p[key] for p in pairs) for key in keys},
                            lower_rounds={key:sum(p[key]<0 for p in pairs) for key in keys}))
    return results


def main(out):
    out = out.resolve()
    final_md, final_json = out/'FINAL_RESULTS.md', out/'final_summary.json'
    assert not final_md.exists() and not final_json.exists(), 'refusing to replace an existing final report'
    paths = {
        'original_summary':out/'summary.json', 'original_raw':out/'confirmation_raw.json',
        'packing_summary':out/'packing/stages/006_confirmation_result.json',
        'packing_raw':out/'packing/stages/006_confirmation_raw.json',
        'memory_summary':out/'memory_summary.json', 'memory_raw':out/'memory_confirmation_raw.json',
    }
    missing = [str(p) for p in paths.values() if not p.exists()]
    assert not missing, f'All three confirmation stages must finish before publishing: {missing}'
    for p in [out/'status.json', out/'packing/status.json', out/'memory_status.json']:
        assert p.exists() and read(p)['state'] != 'running', f'Measurements not finished: {p}'
    original, packing, memory = [read(paths[f'{name}_summary']) for name in ['original','packing','memory']]
    assert original['passed'] and packing['passed'] and memory['passed']
    assert original['runs'] == 54 and memory['runs'] == 24
    assert packing['plan']['mode'] == 'confirmation' and packing['plan']['rounds'] == 3
    assert packing['plan']['lanes'] == [3] and sorted(packing['plan']['bits']) == [4,8]
    assert packing['plan']['total_runs'] == 24
    assert packing['raw_sha256'] == sha(paths['packing_raw'])
    assert memory['raw_sha256'] == sha(paths['memory_raw'])
    raw = {name:read(paths[f'{name}_raw']) for name in ['original','packing','memory']}
    assert [len(raw[n]) for n in ['original','packing','memory']] == [36,24,24]
    assert raw['packing'] == packing['results']
    files = set(paths.values()) | {Path(__file__).resolve()}
    for phase in raw.values():
        for row in phase:
            validate_run(out, row, files)
    summaries = {name:summarize(raw[name], name, 3) for name in raw}
    check_summary(summaries['original'], original['confirmation'], 'original')
    check_summary(summaries['packing'], packing['summary']['current'], 'packing')
    check_summary(summaries['memory'], memory['summary'], 'memory')
    assert all({r['case'] for r in rows} == set(CASES) for rows in summaries.values())
    # Keep the later memory comparison's all-input control separate, never pool it.
    main_rows = summaries['original']+summaries['packing']+[
        r for r in summaries['memory'] if r['config']=='bounded256_b960']
    order = list(LABELS)
    main_rows.sort(key=lambda r:(CASES.index(r['case']), order.index(r['config'])))
    baseline = {case:next(r for r in main_rows if r['case']==case and r['config']=='original16_all') for case in CASES}
    for row in main_rows:
        row['versus_same_case_original_percent'] = {
            key:change(row[key], baseline[row['case']][key]) for key in
            ['formal_wall_seconds','prove_plus_valid_verify_seconds','peak_rss_bytes','process_lifetime_peak_rss_bytes']}
    recommendations=[]
    for case in CASES:
        candidates=[r for r in main_rows if r['case']==case]
        fastest=min(candidates,key=lambda r:r['prove_plus_valid_verify_seconds'])
        lower_memory=min(candidates,key=lambda r:r['process_lifetime_peak_rss_bytes'])
        limited=min((r for r in candidates if r['range_lookup_rows']==16),key=lambda r:r['prove_plus_valid_verify_seconds'])
        recommendations.append(dict(case=case, fastest_confirmed=fastest['config'],
            lowest_memory_confirmed=lower_memory['config'], fastest_confirmed_with_16_row_range_table=limited['config'],
            time_and_memory_improved_vs_original={r['config']:
                r['prove_plus_valid_verify_seconds']<baseline[case]['prove_plus_valid_verify_seconds'] and
                r['peak_rss_bytes']<baseline[case]['peak_rss_bytes'] and
                r['process_lifetime_peak_rss_bytes']<baseline[case]['process_lifetime_peak_rss_bytes'] for r in candidates}))
    screen=[]
    original_screen=read(out/'screen_raw.json')
    assert len(original_screen)==18
    files.add(out/'screen_raw.json')
    for row in original_screen:validate_run(out,row,files)
    for index in range(1,6):
        result_path=out/f'packing/stages/{index:03d}_screen_result.json'
        raw_path=out/f'packing/stages/{index:03d}_screen_raw.json'
        stage=read(result_path)
        assert stage['passed'] and stage['raw_sha256']==sha(raw_path)
        assert stage['results']==read(raw_path)
        assert len(stage['results'])==stage['plan']['total_runs']
        for row in stage['results']:validate_run(out,row,files)
        screen.extend(stage['results']);files.update([result_path,raw_path])
    screen_rows=summarize(screen,'packing_screen',1)
    # Each setting occurs only once in these five adaptive stages. Never treat it as confirmation.
    screen_rows.sort(key=lambda r:(r['range_lookup_rows'],r['lanes'],CASES.index(r['case'])))
    same_lane=[]
    for size,lanes,h in sorted({(r['range_lookup_rows'],r['lanes'],r['interval']) for r in screen_rows}):
        pair=[r for r in screen_rows if (r['range_lookup_rows'],r['lanes'],r['interval'])==(size,lanes,h)]
        yc=next(r for r in pair if r['method']=='YC-style')
        th=next(r for r in pair if r['method']=='TH')
        references={r['method']:next(q for q in main_rows if q['case']==r['case'] and q['config']==f'packed{size}_L3') for r in pair}
        same_lane.append(dict(range_rows=size,lanes=lanes,interval=h,
            yc_seconds=yc['prove_plus_valid_verify_seconds'],th_seconds=th['prove_plus_valid_verify_seconds'],
            yc_domain_rows=yc['domain_rows'],th_domain_rows=th['domain_rows'],
            th_vs_yc_time_change_percent=change(th['prove_plus_valid_verify_seconds'],yc['prove_plus_valid_verify_seconds']),
            yc_vs_own_l3_change_percent=change(yc['prove_plus_valid_verify_seconds'],references['YC-style']['prove_plus_valid_verify_seconds']),
            th_vs_own_l3_change_percent=change(th['prove_plus_valid_verify_seconds'],references['TH']['prove_plus_valid_verify_seconds'])))
    memory_pairs=matched_changes(raw['memory'],'bounded256_all','bounded256_b960')
    confirmed_th_yc=[]
    for name in LABELS:
        for h in ['0.25','0.5']:
            yc=next(r for r in main_rows if r['config']==name and r['case']==f'H_uniform_h{h}')
            th=next(r for r in main_rows if r['config']==name and r['case']==f'HR_tails_h{h}')
            confirmed_th_yc.append(dict(config=name,interval=h,
                th_vs_yc_time_change_percent=change(th['prove_plus_valid_verify_seconds'],yc['prove_plus_valid_verify_seconds']),
                th_vs_yc_lifetime_memory_change_percent=change(th['process_lifetime_peak_rss_bytes'],yc['process_lifetime_peak_rss_bytes'])))
    for pattern in ['*plan*.json','*freeze*.json','*.sha256','*hashes*.json','protocol.json',
                    'packing/plans/*.json','packing/plans/*.sha256','packing/stages/*preflights.json',
                    '*amendment*.json','*resume*.json','OFFICIAL_RESEARCH.md','COST_AUDIT.md']:
        files.update(out.glob(pattern))
    # Verify original source/binary/inputs frozen by the measurement plans.
    execution=read(out/'execution_plan.json')
    for frozen in [execution,packing['plan'],read(out/'memory_tradeoff_plan.json')]:
        for path,digest in frozen['hashes'].items():
            p=Path(path);assert sha(p)==digest,(p,'frozen source changed');files.add(p)
    files.update(out.glob('cases/*.json'))
    source_hashes={str(p):sha(p) for p in sorted(files)}
    combined_raw=[r for rows in raw.values() for r in rows]
    evidence=dict(
        confirmed_runs=len(combined_raw), original_screen_runs=len(original_screen), packing_screen_runs=len(screen),
        total_measured_workloads=len(combined_raw)+len(original_screen)+len(screen),
        confirmed_formal_proofs=sum(r['formal_proofs'] for r in combined_raw),
        all_measured_formal_proofs=sum(r['formal_proofs'] for r in combined_raw+original_screen+screen),
        all_measured_warmup_proofs=len(combined_raw)+len(original_screen)+len(screen),
        maximum_formal_sampling_gap_seconds=max(r['max_sampling_gap_seconds'] for r in combined_raw+original_screen+screen),
        scope='Each measured workload contains the same 10000 real inputs; constrained padding is additional. Correctness/preflight proofs are separate and not counted here.')
    final=dict(passed=True, scope='Whole 10000-input local GELU proof; not a full model or equal-error comparison',
        recommendations=recommendations, main_confirmed=main_rows,
        separate_confirmation_summaries=summaries, memory_paired_comparison=memory_pairs,
        confirmed_th_vs_yc=confirmed_th_yc, packing_screen=screen_rows,
        packing_same_lane_and_own_l3_comparison=same_lane, evidence=evidence,
        source_hashes=source_hashes,
        caveats=['Three confirmation rounds, nonexclusive machine; phases measured at different times.',
            'No global optimality claim; screens are exploratory and not pooled into confirmation.',
            'Packing improves both methods. Same-lane small-table advantage at high L does not imply best achievable TH advantage.',
            'No actual full-model proof, model accuracy reassessment, or equal-error YC pairing.',
            'Formal plus valid verification excludes setup/keygen/warmup; full process measurements include warmup/negative checks.'])
    lines=['# 小表格、大量 input：完整成本整合報告','',
        '全部配置都處理相同10,000筆 input，原係數、倍率、端點和輸出不變。先篩選，再分開完成三輪確認；不把初步篩選混入確認平均。', '',
        '**真正改善來自減少每筆整數檢查，再選適量 packing（並排配置,同一列處理多筆）；不是列數越小越好。小表在高並排數時確實能降低容量，但該配置也可能比兩種方法各自的較低並排數更慢。**', '',
        '## 已確認的選擇','',
        '| 個別方法 | 本輪確認中最快 | 確認中最低記憶體 | 限16列範圍表時最快 |',
        '|---|---|---|---|']
    for r in recommendations:
        lines.append(f"| {r['case']} | {LABELS[r['fastest_confirmed']]} | {LABELS[r['lowest_memory_confirmed']]} | {LABELS[r['fastest_confirmed_with_16_row_range_table']]} |")
    lines += ['', '「最快」以全部證明流程加有效驗證時間排序；「最低記憶體」以整個證明程序最高記憶體排序。這是已測且完成三輪確認的選擇，不是所有可能設計的全域最佳。', '',
        '## 全部10,000筆：各方法分開比較', '',
        '同一案例的時間與記憶體變化，以該案例原電路三輪確認值為基準。', '',
        '| 方法 | 設計 | 每批 | 每份列數 | 證明流程秒 | 有效驗證秒 | 合計秒 | 合計變化 | 正式最高MiB | 整程序最高MiB | 整程序變化 | 證明份數 | 全部KiB |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in main_rows:
        delta=r['versus_same_case_original_percent']
        lines.append(f"| {r['case']} | {LABELS[r['config']]} | {r['batch_size']} | {r['domain_rows']} | {r['formal_wall_seconds']:.4f} | {r['valid_verify_seconds']:.4f} | {r['prove_plus_valid_verify_seconds']:.4f} | {delta['prove_plus_valid_verify_seconds']:+.2f}% | {mib(r['peak_rss_bytes']):.2f} | {mib(r['process_lifetime_peak_rss_bytes']):.2f} | {delta['process_lifetime_peak_rss_bytes']:+.2f}% | {r['formal_proofs']} | {r['total_proof_bytes']/1024:.2f} |")
    lines += ['', '各時間欄獨立取三輪中位數；合計是每輪先相加再取中位數，未必等於前兩欄中位數相加。記憶體取三輪最大。',
        '證明流程涵蓋全部批次的內部值準備、產生證明、寫檔及批間操作。合計再加合法證明的實際驗證時間；不含金鑰建立、暖機、驗證檔案載入或故意改錯的測試。',
        '正式最高是整段流程的程序 RSS（程序記憶體,包含當時保留的參數與資料）抽樣最大；整程序最高由作業系統記錄，另含金鑰建立和暖機。前者不是保證瞬時峰值。', '',
        '## 較低記憶體是否值得：同輪追加重測', '',
        '以下單份10,000筆控制組與每批960筆是同一輪追加實測；不把控制組數字和先前單份測試混池。每批960筆共11份，末批多補560筆，補齊值均公開且有約束。', '',
        '| 方法 | 每批 | 證明＋驗證秒 | 正式最高MiB | 整程序最高MiB | 全部KiB |',
        '|---|---:|---:|---:|---:|---:|']
    for r in summaries['memory']:
        lines.append(f"| {r['case']} | {r['batch_size']} | {r['prove_plus_valid_verify_seconds']:.4f} | {mib(r['peak_rss_bytes']):.2f} | {mib(r['process_lifetime_peak_rss_bytes']):.2f} | {r['total_proof_bytes']/1024:.2f} |")
    lines += ['', '| 方法 | 960筆合計時間變化 | 整程序記憶體變化 | 合計較快輪數 | 記憶體較低輪數 |',
              '|---|---:|---:|---:|---:|']
    for r in memory_pairs:
        d=r['median_paired_change_percent'];n=r['lower_rounds']
        lines.append(f"| {r['case']} | {d['prove_plus_valid_verify_seconds']:+.2f}% | {d['process_lifetime_peak_rss_bytes']:+.2f}% | {n['prove_plus_valid_verify_seconds']}/3 | {n['process_lifetime_peak_rss_bytes']}/3 |")
    lines += ['', '此表變化是逐輪比例的中位數。若時間增加但記憶體降低，應稱為取捨；不稱同時更快更省。', '',
        '## 小表優勢有沒有真的出現', '',
        '下表為單次探索，專門檢查相同並排數時，TH的小係數表是否避免YC-style的大表容量下限。最後兩欄另和各自同範圍表的L3三輪確認比較，避免只挑一個讓YC-style吃虧的配置。', '',
        '| 範圍表列數 | 每列筆數L | interval | YC列數 | TH列數 | YC合計秒 | TH合計秒 | TH相對YC | YC相對自身L3 | TH相對自身L3 |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in same_lane:
        lines.append(f"| {r['range_rows']} | {r['lanes']} | {r['interval']} | {r['yc_domain_rows']} | {r['th_domain_rows']} | {r['yc_seconds']:.4f} | {r['th_seconds']:.4f} | {r['th_vs_yc_time_change_percent']:+.2f}% | {r['yc_vs_own_l3_change_percent']:+.2f}% | {r['th_vs_own_l3_change_percent']:+.2f}% |")
    lines += ['', '探索與確認在不同時段量測，這些百分比只作方向比較，不能當作同輪統計檢定。原始全部高並排／較慢結果都保留，未用篩選數字替代確認數字。', '',
        '| 確認設計 | interval | TH相對YC合計時間 | TH相對YC整程序記憶體 |',
        '|---|---:|---:|---:|']
    for r in confirmed_th_yc:
        lines.append(f"| {LABELS[r['config']]} | {r['interval']} | {r['th_vs_yc_time_change_percent']:+.2f}% | {r['th_vs_yc_lifetime_memory_change_percent']:+.2f}% |")
    lines += ['', '**兩種方法都獲得相同的電路最佳化。若L3下TH與YC-style接近或略慢，就不能把相對原電路的全部加速歸因於TH的小表。高L下的相對優勢和各方法可達到的最快配置是兩個不同問題。**', '',
        '## 準備成本與完整程序', '',
        '| 方法 | 設計 | 參數載入秒 | 金鑰建立秒 | 完整證明程序秒 | 完整驗證程序秒 | 驗證程序最高MiB |',
        '|---|---|---:|---:|---:|---:|---:|']
    for r in main_rows:
        lines.append(f"| {r['case']} | {LABELS[r['config']]} | {r['params_load_seconds']:.4f} | {r['keygen_seconds']:.4f} | {r['actual_prover_process_seconds']:.4f} | {r['actual_verifier_process_seconds']:.4f} | {mib(r['verifier_lifetime_peak_rss_bytes']):.2f} |")
    lines += ['', '完整程序時間由外部計時，包含讀檔、建立金鑰、暖機及輸出等；完整驗證程序另外包含暖機驗證與錯誤輸出拒絕檢查，所以不能當成只驗合法證明的部署耗時。',
        '所有尺寸的共同參數先在別的程序裁切準備；該一次性參數產生／裁切未計入主時間，也沒有宣稱主欄是從零建立系統的總耗時。', '',
        '## 電路調整與官方依據', '',
        '原電路每input使用104個計算欄、89次lookup（查表約束,證明值屬於允許表格）。專用GELU保留原48-bit輸出界，移除exp檢查並縮緊距離／餘數界：16列表時為68欄、53次查表；使用者同意的256列表對照則為44欄、29次查表。',
        '每列3筆將計算欄分成3組，係數表與範圍表仍各一份；公開input/output也同步重排。降低每筆查表成本與適量並排，是不同且可疊加的改動。',
        'PSE固定版本會為每個查表約束建立全長資料，說明為何減少查表次數即使不降列數也能省工作。[PSE原始碼](https://github.com/privacy-scaling-explorations/halo2/blob/73408a140737d8336490452193b21f5a7a94e7de/halo2_proofs/src/plonk/lookup/prover.rs#L25-L44)',
        'Axiom官方測試也顯示欄數／列數需要共同選擇，列數最低不一定最快；該測試是其他電路和版本，本報告的改善數字全部來自本機新實測。[官方測試](https://github.com/axiom-crypto/halo2-lib#secp256k1-ecdsa)',
        '完整來源查核見[OFFICIAL_RESEARCH.md](OFFICIAL_RESEARCH.md)；固定版本、先前結果及沒有採用的長期協定方向均保留。', '',
        '## 驗證與限制', '',
        f"共{evidence['total_measured_workloads']}次完整10,000筆量測，其中三輪確認{evidence['confirmed_runs']}次；正式證明共{evidence['all_measured_formal_proofs']}份、暖機{evidence['all_measured_warmup_proofs']}份。每份皆獨立驗證，錯誤公開輸出拒絕；額外數值／邊界／通道綁定檢查不混入正式量測次數。",
        f"正式記憶體抽樣目標1ms；全部量測最大實際間隔為{1000*evidence['maximum_formal_sampling_gap_seconds']:.3f}ms。保留原始軌跡及作業系統最高值，不把抽樣值稱為保證瞬時峰值。",
        'input來自既有一段64 tokens的模型資料、12層固定選點，不代表完整模型所有input。只量局部GELU證明，沒有全模型證明、模型品質重測或同誤差配對。YC-style是共同四係數控制版本，不是原YC程式逐位重跑。',
        '本機非獨占，每配置僅三輪確認；不同階段未完全同時配對。不宣稱全域最佳、所有機器都能得到同一比例，或小表在任何電路下都較快。',
        '追加記憶體確認曾因統計加總的浮點數直接相等檢查而停止，差距約8.88×10^-16秒，並非證明驗證失敗。修正為明確數值容差後，以另存的恢復程式接續未完成項目；前三份完整資料保留且未重跑，原計畫、程式與修正紀錄都保存。',
        '來源摘要、原始量測、跑前選擇與程式／執行檔指紋全部列於final_summary.json；原三階段報告保持不變。', '',
        '已做：整合三階段確認與全部探索，核對每次完整工作量及獨立驗證。  ',
        '是否成功：以本報告各案例的實測時間與記憶體判定，未用縮小列數代替效益。  ',
        '你的下一步：依較快完成或較低記憶體的需求，採用對應已確認配置。', '']
    # Verify sources stayed unchanged while reading, then create both new artifacts exclusively.
    assert all(sha(Path(p))==digest for p,digest in source_hashes.items())
    with final_json.open('x') as stream:
        json.dump(final,stream,ensure_ascii=False,indent=2);stream.write('\n')
    with final_md.open('x') as stream:stream.write('\n'.join(lines))
    print(json.dumps(dict(report=str(final_md),summary=str(final_json),recommendations=recommendations,evidence=evidence),ensure_ascii=False,indent=2))


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('output',nargs='?',type=Path,default=DEFAULT_OUT)
    main(parser.parse_args().output)
