"""Audit and report the user-requested four-round stopping point.

Original eight-round plan and executed runner remain frozen in the output.
The shortening amendment predates the stopping point and is not result-based.
"""
import argparse
import csv
import hashlib
import json
import statistics
from pathlib import Path


def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,obj):p.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n')


def main(out):
    plan=read(out/'plan.json');amend=read(out/'shortening_amendment.json')
    stopped=read(out/'controlled_stop.json');raw=read(out/'raw_timings.json')
    assert stopped['user_requested'] and amend['effective_rounds']==4
    assert sha(out/'plan.json')==amend['original_plan_sha256']==(out/'plan.sha256').read_text().strip()
    assert len(raw)==16
    for r,t in zip(raw,plan['order'][:16]):
        assert all(r[k]==t[k] for k in ['id','round','interval','method','pair_order'])
    for path,h in plan['source_hashes'].items():assert sha(Path(path))==h
    binary=Path(__file__).resolve().parents[2]/'scripts/gelu_proof_bench/target/release/dual_table_repeat_bench'
    assert sha(binary)==plan['binary_sha256'] and sha(out/'params/k14.bin')==plan['parameter_sha256']
    entries={e['id']:e for e in plan['entries']};common=None;max_gap=0
    for e in entries.values():
        case=out/'cases'/f"{e['id']}.json";assert sha(case)==e['case_sha256']
        c=read(case);seq=[(x['kind'],x['x']) for x in c['inputs']]
        assert len(seq)==10000 and sum(k==1 for k,x in seq)==5000 and sum(k==2 for k,x in seq)==5000
        if common is None:common=seq
        else:assert seq==common
        assert read(out/f"correctness_{e['id']}"/'independent_verification.json')['passed']
    for r in raw:
        folder=out/r['directory'];saved=read(folder/'timing.json')
        assert all(r[k]==saved[k] for k in saved)
        assert read(folder/'independent_verification.json')['passed']
        assert (r['inputs'],r['k'],r['domain_rows'],r['independent_coefficient_tables'],r['range_lookup_rows'])==(10000,14,16384,2,16)
        assert r['gelu_table_rows']==entries[r['id']]['gelu_rows'] and r['exp_table_rows']==entries[r['id']]['exp_rows']
        for t in r['trials']:
            trace=read(folder/f"trial_{t['trial']}_rss.json")
            assert trace[0][0]==0 and trace[-1][0]==t['seconds']
            assert all(a[0]<=b[0] for a,b in zip(trace,trace[1:]))
            assert max(v for _,v in trace)==t['peak_rss_bytes']
            assert max(b[0]-a[0] for a,b in zip(trace,trace[1:]))==t['max_sampling_gap_seconds']
            assert t['verified'] and t['wrong_output_rejected']
            assert (folder/f"trial_{t['trial']}.proof").stat().st_size==t['proof_bytes']
            if not t['warmup']:max_gap=max(max_gap,t['max_sampling_gap_seconds'])
    measures=[];pairs=[];comparisons=[]
    for e in entries.values():
        rows=[r for r in raw if r['id']==e['id']];assert len(rows)==4
        formal=[r['trials'][1] for r in rows]
        shape={k:rows[0][k] for k in ['k','domain_rows','advice_columns','fixed_columns','instance_columns','lookup_arguments','constraint_degree']}
        assert all(all(r[k]==v for k,v in shape.items()) for r in rows)
        measures.append(dict(e,**shape,seconds=[t['seconds'] for t in formal],
            median_seconds=statistics.median(t['seconds'] for t in formal),
            min_seconds=min(t['seconds'] for t in formal),max_seconds=max(t['seconds'] for t in formal),
            rss_peaks_mib=[t['peak_rss_bytes']/2**20 for t in formal],
            median_peak_rss_mib=statistics.median(t['peak_rss_bytes']/2**20 for t in formal),
            max_peak_rss_mib=max(t['peak_rss_bytes']/2**20 for t in formal)))
    for h in [0.5,0.25]:
        these=[]
        for turn in range(1,5):
            a=next(r for r in raw if r['interval']==h and r['round']==turn and r['method']=='H_uniform')
            b=next(r for r in raw if r['interval']==h and r['round']==turn and r['method']=='HR_tails')
            ta,tb=a['trials'][1],b['trials'][1]
            p=dict(interval=h,round=turn,order=a['pair_order'],yc_seconds=ta['seconds'],th_seconds=tb['seconds'],
                time_change_percent=100*(tb['seconds']/ta['seconds']-1),
                yc_rss_mib=ta['peak_rss_bytes']/2**20,th_rss_mib=tb['peak_rss_bytes']/2**20)
            these.append(p);pairs.append(p)
        a=next(m for m in measures if m['interval']==h and m['method']=='H_uniform')
        b=next(m for m in measures if m['interval']==h and m['method']=='HR_tails')
        comparisons.append(dict(interval=h,pairs=these,
            median_time_change_percent=100*(b['median_seconds']/a['median_seconds']-1),
            median_paired_time_change_percent=statistics.median(p['time_change_percent'] for p in these),
            slower_pairs=sum(p['time_change_percent']>0 for p in these),total_pairs=4,
            minimum_paired_change_percent=min(p['time_change_percent'] for p in these),
            maximum_paired_change_percent=max(p['time_change_percent'] for p in these),
            order_mean_changes={order:statistics.mean(p['time_change_percent'] for p in these if p['order']==order) for order in ['YC_TH','TH_YC']},
            maximum_rss_change_percent=100*(b['max_peak_rss_mib']/a['max_peak_rss_mib']-1),
            median_peak_rss_change_percent=100*(b['median_peak_rss_mib']/a['median_peak_rss_mib']-1)))
    result=dict(passed=True,rounds=4,formal_proofs=16,warmup_proofs=16,correctness_proofs=4,
        measurements=measures,comparisons=comparisons,maximum_formal_sampling_gap_ms=1000*max_gap,
        cause_identified=False,earlier_gelu_only_data_not_pooled=True,
        stopping_reason='Explicit user speed request recorded before completion, no result-based exclusion',
        limitations=['Same precision scales, but different approximation outputs and table content.',
            'New joint two-table circuit does not exactly repeat the old GELU-only circuit.',
            'Four local pairs support a preliminary direction check, not universal or precise statistical inference.',
            'Whole-process sampled RSS includes retained allocation; not guaranteed instantaneous peak.',
            'YC-style shared four-coefficient control; not original YC endpoint/slope executable.'])
    save(out/'summary.json',result)
    with (out/'paired_measurements.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(pairs[0]));writer.writeheader();writer.writerows(pairs)
    lines=['# GELU＋exp：同電路、兩張表、四輪交錯重測','',
        '每份證明GELU 5,000筆＋exp 5,000筆，共10,000筆。GELU只查GELU係數表；exp只查exp係數表，兩張表獨立，共用16列範圍檢查表。',
        'YC與TH精度設定完全相同：輸入倍率2,048、係數倍率262,144、輸出倍率2,048。兩邊均4 threads、k14、16,384列。',
        'TH使用原GELU頭尾＋[-4,4]熱區H＋R；exp左側合併區為零、熱區[-8,0]使用原H＋R，沒有常數上移。exp原本的減去每列最大值前處理保持，不在電路內證明。',
        'YC保留之前共同四係數控制版的均勻GELU與exp表；不是原YC endpoint/slope程式的逐位重跑。','',
        '| interval | 方法 | GELU表列數 | exp表列數 | 電路列數 | proving time中位秒 | memory最高MiB | 每次記憶體峰值的中位MiB |',
        '|---|---|---:|---:|---:|---:|---:|---:|']
    for m in measures:
        label='YC對照' if m['method']=='H_uniform' else 'TH頭尾＋熱區'
        lines.append(f"| {m['interval']} | {label} | {m['gelu_rows']} | {m['exp_rows']} | {m['domain_rows']} | {m['median_seconds']:.4f} | {m['max_peak_rss_mib']:.2f} | {m['median_peak_rss_mib']:.2f} |")
    lines+=['','| interval | TH時間相對變化（中位數之比） | 同輪配對差範圍 | TH較慢次數 | YC先跑時平均差 | TH先跑時平均差 |',
        '|---|---:|---:|---:|---:|---:|']
    for c in comparisons:
        lines.append(f"| {c['interval']} | {c['median_time_change_percent']:+.2f}% | {c['minimum_paired_change_percent']:+.2f}%～{c['maximum_paired_change_percent']:+.2f}% | {c['slower_pairs']}/4 | {c['order_mean_changes']['YC_TH']:+.2f}% | {c['order_mean_changes']['TH_YC']:+.2f}% |")
    lines+=['','原訂每設定8輪；使用者要求加速後，在停止前保存shortening_amendment.json，改為每設定4輪。每個interval都是YC先跑兩輪、TH先跑兩輪；不因結果快慢排除任何正式值。',
        '每次使用新程序，先暖機一次再正式量一次。proving time只計create_proof到finalize，不含準備輸入、setup、keygen、驗證、寫檔。',
        f'記憶體是產生證明期間整個程序的最高抽樣RSS，包含參數、金鑰、輸入和保留配置；目標1ms，正式實際最大取樣間隔{1000*max_gap:.3f}ms。不是純表格大小，也不是保證瞬時峰值。',
        '4份正確性、16份暖機、16份正式證明共36份均經獨立程序驗證。全部40,000筆輸出和所有邊界相鄰刻度核對通過，錯誤拒絕檢查另做且不計時。',
        '四輪只能確認本機本輪是否持續出現差距，沒有定位差距的原因，也不宣稱算法普遍較慢。',
        '本輪加入exp且使用兩張獨立係數表，不能冒充舊GELU-only電路原4%差距的完全同設定重測。先前資料與計畫不覆寫、不混算。',
        '不含完整softmax、GPT-2或模型品質評估；同精度倍率不代表各方法的近似誤差相同。','']
    (out/'RESULTS.md').write_text('\n'.join(lines))
    save(out/'completion_validation.json',dict(passed=True,proofs=36,all_expected_rounds_complete=True,
        plan_and_source_hashes_match=True,all_raw_memory_traces_recomputed=True,
        same_inputs_and_precision=True,two_separate_coefficient_tables=True,exp_constant_shift_absent=True,
        old_sources_unchanged=True,formal_after_shortening=16,maximum_formal_sampling_gap_ms=1000*max_gap))
    save(out/'artifact_hashes.json',{str(f.relative_to(out)):sha(f) for f in out.rglob('*') if f.is_file() and f.name!='artifact_hashes.json'})
    print('\n'.join(lines))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('output',type=Path);main(p.parse_args().output)
