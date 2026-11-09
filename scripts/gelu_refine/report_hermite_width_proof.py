"""Audit every raw proof/trace for three uniform cubic Hermite grid widths."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import shutil
import statistics

IDS = ['H05', 'H025', 'H0125']


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def save(path, data):
    Path(path).write_text(json.dumps(data, indent=2, ensure_ascii=False) + '\n')


def sci(x):
    if not x:
        return '0'
    e = math.floor(math.log10(abs(x)))
    return f'{x / 10**e:.6f} × 10^{e}'


def main(out):
    complete, freeze, plan = [read(out / name) for name in ['run_complete.json', 'execution_freeze.json', 'plan.json']]
    assert complete['all_cases_completed'] and complete['fresh_processes'] == 18
    assert sha(out / 'execution_freeze.json') == (out / 'execution_freeze.sha256').read_text().strip()
    assert sha(out / 'plan.json') == freeze['plan_sha256']
    assert sha(out / 'review.json') == freeze['independent_review_sha256']
    assert freeze['schedule'] == plan['rounds']
    assert sha(out / 'input_freeze.json') == freeze['input_freeze_sha256']
    for mapping in [read(out / 'input_freeze.json'), freeze['source_files']]:
        for name, digest in mapping.items():
            assert sha(out / name) == digest, name
    assert sha(out / 'params/k15.bin') == freeze['shared_params_sha256']
    cases = {name: read(out / f'{name}.json') for name in IDS}
    assert all(case['inputs'] == cases['H05']['inputs'] for case in cases.values())
    assert len(cases['H05']['inputs']) == 16384
    assert [cases[name]['cells'] for name in IDS] == [12, 24, 48]
    prep = read(out / 'preparation_validation.json')
    assert prep['all_passed']
    curves = read(out / 'curve_accuracy.json')
    measurements, traces, layouts = [], [], {}
    expected_order = [(r['round'], j, name) for r in plan['rounds'] for j, name in enumerate(r['order'], 1)]
    assert [(r['round'], r['position'], r['id']) for r in complete['records']] == expected_order
    for entry in complete['records']:
        result_file = out / entry['result']
        assert sha(result_file) == entry['result_sha256']
        result, folder, name = read(result_file), result_file.parent, entry['id']
        assert result['id'] == name and result['operations'] == 16384
        assert result['k'] == 15 and result['threads'] == '4'
        assert result['checks']['passed'] and len(result['checks']['rejected_mutations']) >= 10
        assert (result['advice_columns'], result['fixed_columns'], result['lookup_arguments']) == (26,9,19)
        assert result['constraint_degree'] == 5 and result['extended_domain_rows'] == 131072
        assert result['degree'] == 3 and not result['phi_factored']
        attack = result['checks']['fractional_byte_control']
        assert attack['unsafe_scaled_only_lookup_accepted'] and attack['production_short_table_rejected']
        assert not attack['unsafe_variant_available_to_cli']
        assert attack['direct_high_digit_range'] == [0, {'H05':127,'H025':63,'H0125':31}[name]]
        assert result['proof_tamper_and_wrong_public_output_rejected']
        integer = read(folder / 'full_integer_output_check.json')
        assert integer['passed'] and integer['exact_python_rust_outputs_match'] and integer['operations'] == 16384
        layout = {k: result[k] for k in ['advice_columns', 'fixed_columns', 'lookup_arguments', 'constraint_degree', 'extended_domain_rows']}
        if name in layouts:
            assert layout == layouts[name]
        layouts[name] = layout
        assert len(result['trials']) == 2
        for trial in result['trials']:
            n = trial['trial']
            assert trial == read(folder / f'trial_{n}.json')
            assert trial['verified'] and trial['warmup'] == (n == 0)
            proof = folder / f'trial_{n}.proof'
            assert proof.stat().st_size == trial['proof_bytes']
            trace_file = folder / f'trial_{n}_memory.json'
            trace = read(trace_file)
            times = [v['seconds'] for v in trace]
            assert len(trace) == trial['memory_samples'] and len(trace) > 3
            assert times == sorted(times) and times[0] == 0 and times[-1] == trial['proving_seconds']
            assert trace[0]['resident_bytes'] == trial['resident_before_bytes']
            assert trace[-1]['resident_bytes'] == trial['resident_after_bytes']
            assert max(v['resident_bytes'] for v in trace) == trial['peak_proving_resident_bytes']
            assert trial['incremental_peak_bytes'] == trial['peak_proving_resident_bytes'] - trial['resident_before_bytes']
            measurements.append(dict(round=entry['round'], position=entry['position'], id=name, **trial))
            traces.append(dict(round=entry['round'], id=name, trial=n, proof_sha256=sha(proof),
                trace_sha256=sha(trace_file), result_sha256=sha(result_file),
                max_sample_gap_seconds=max(b-a for a,b in zip(times,times[1:])), passed=True))
    assert len(measurements) == 36
    formal = [r for r in measurements if not r['warmup']]
    assert len(formal) == 18
    rows = []
    for name in IDS:
        trials = [r for r in formal if r['id'] == name]
        assert len(trials) == 6 and sorted(r['round'] for r in trials) == list(range(1,7))
        t = [r['proving_seconds'] for r in trials]
        m = [r['peak_proving_resident_bytes'] for r in trials]
        check = next(v for v in prep['cases'] if v['id'] == name)
        curve = next(v for v in curves['cases'] if v['id'] == name)
        rows.append(dict(id=name, cells=cases[name]['cells'], interval=cases[name]['interval'],
            proving_seconds_median=statistics.median(t), proving_seconds_min=min(t), proving_seconds_max=max(t),
            proving_peak_rss_mib_max=max(m)/1048576, proving_peak_rss_mib_median=statistics.median(m)/1048576,
            proving_peak_rss_mib_min=min(m)/1048576,
            incremental_peak_mib_max=max(v['incremental_peak_bytes'] for v in trials)/1048576,
            pre_proving_rss_mib_median=statistics.median(v['resident_before_bytes'] for v in trials)/1048576,
            fixed_sample_max_abs=float(check['real_input_error_at_quantized_input']['max_abs']),
            fixed_sample_mean_abs=float(check['real_input_error_at_quantized_input']['mean_abs']),
            ideal_curve_max_abs=float(curve['max_abs']), ideal_curve_mean_abs=float(curve['mean_abs']),
            interpolation_coefficient_bytes=cases[name]['cells']*4*8,
            **layouts[name]))
    assert all(layouts[name] == layouts['H05'] for name in IDS)
    comparisons, paired = [], []
    for base_id, fine_id in [('H05','H025'),('H05','H0125'),('H025','H0125')]:
        baseline=next(r for r in rows if r['id']==base_id)
        finer=next(r for r in rows if r['id']==fine_id)
        pairs=[]
        for i in range(1,7):
            a=next(r for r in formal if r['round']==i and r['id']==base_id)
            b=next(r for r in formal if r['round']==i and r['id']==fine_id)
            pairs.append(dict(round=i,baseline=base_id,finer=fine_id,
                baseline_seconds=a['proving_seconds'],finer_seconds=b['proving_seconds'],
                time_ratio=b['proving_seconds']/a['proving_seconds'],
                baseline_peak_rss_mib=a['peak_proving_resident_bytes']/1048576,
                finer_peak_rss_mib=b['peak_proving_resident_bytes']/1048576,
                rss_ratio=b['peak_proving_resident_bytes']/a['peak_proving_resident_bytes']))
        paired.extend(pairs)
        comparisons.append(dict(baseline=base_id,finer=fine_id,
            time_change_percent=100*(finer['proving_seconds_median']/baseline['proving_seconds_median']-1),
            rss_max_change_percent=100*(finer['proving_peak_rss_mib_max']/baseline['proving_peak_rss_mib_max']-1),
            rss_median_change_percent=100*(finer['proving_peak_rss_mib_median']/baseline['proving_peak_rss_mib_median']-1),
            faster_pairs=sum(p['time_ratio']<1 for p in pairs),lower_rss_pairs=sum(p['rss_ratio']<1 for p in pairs),
            paired_time_ratio_median=statistics.median(p['time_ratio'] for p in pairs),
            paired_time_ratio_min=min(p['time_ratio'] for p in pairs),paired_time_ratio_max=max(p['time_ratio'] for p in pairs),
            paired_rss_ratio_median=statistics.median(p['rss_ratio'] for p in pairs),
            curve_max_error_ratio=finer['ideal_curve_max_abs']/baseline['ideal_curve_max_abs'],
            curve_mean_error_ratio=finer['ideal_curve_mean_abs']/baseline['ideal_curve_mean_abs']))
    summary=dict(rows=rows,comparisons=comparisons,paired_rounds=paired,
        all_proofs_verified=True,total_proofs=36,measured_proofs=18,measured_per_case=6,
        warmups_excluded=True,same_inputs_and_params=True,same_circuit_layout=True,no_new_model_ppl=True,
        layouts=layouts,memory_definition=freeze['memory'],time_definition=freeze['time'],
        hardware={k:freeze[k] for k in ['cpu','system_memory_bytes','threads','platform']},
        limitations=['Local [-4,2] and 16384 archived activations, not full model proof or PPL',
            'Six permutations on a non-exclusive machine; small differences do not establish stable gains',
            'RSS sampled absolute process memory including retained keys/allocations; not raw coefficient storage',
            'Corrected short-byte range checks included in all methods',
            'Changes restricted to grid widths, coefficients, row counts and range-table contents; layout preserved'])
    save(out/'comparison_summary.json',summary)
    save(out/'measurement_validation.json',dict(all_passed=True,total_proofs=36,measured_proofs=18,
        frozen_files_unchanged=True,inputs_and_parameters_match=True,same_circuit_layout=True,trace_checks=traces))
    for filename,data in [('comparison.csv',rows),('paired_rounds.csv',paired),('raw_measurements.csv',measurements)]:
        keys=list(dict.fromkeys(k for r in data for k in r))
        with (out/filename).open('w',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=keys);writer.writeheader();writer.writerows(data)
    lines=['# Hermite均勻格寬0.5、0.25、0.125：相同電路結構實測','',
        '日期2026-11-03。三組本輪重新量測，範圍[-4,2]，相同16,384筆輸入、數值精度、參數、4threads、k=15。','',
        '| 方法 | 格寬 | 格數 | proving time中位秒 | 六次時間範圍秒 | 最高抽樣RSS MiB | 峰值RSS中位MiB |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        lines.append(f"| {r['id']} | {r['interval']} | {r['cells']} | {r['proving_seconds_median']:.6f} | {r['proving_seconds_min']:.6f}–{r['proving_seconds_max']:.6f} | {r['proving_peak_rss_mib_max']:.3f} | {r['proving_peak_rss_mib_median']:.3f} |")
    lines+=['','## 切細前後比較','','負值代表切細後較少；保留逐輪方向，避免只看單一最高值。','',
        '| 比較 | 時間中位變化 | 最高RSS變化 | RSS中位變化 | 較快輪數 | RSS較低輪數 |',
        '|---|---:|---:|---:|---:|---:|']
    for c in comparisons:
        lines.append(f"| {c['baseline']} → {c['finer']} | {c['time_change_percent']:+.3f}% | {c['rss_max_change_percent']:+.3f}% | {c['rss_median_change_percent']:+.3f}% | {c['faster_pairs']}/6 | {c['lower_rss_pairs']}/6 |")
    lines+=['','三組皆保留26個運算欄位、9個固定欄位、19個lookup、最高約束次數5及131,072延伸運算列。切細改變表格內容與局部座標上限，沒有減少每筆三次公式的欄位或檢查數。',
        '效能結論須依本輪表格與逐輪一致性判讀，不能預設切細一定更省；本機未獨占，小差異不等於已證實穩定加速。','',
        '## 精準度與係數儲存','',
        '| 方法 | 曲線最大絕對誤差 | 曲線均勻平均絕對誤差 | 樣本最大絕對誤差 | 樣本平均絕對誤差 | 插值係數bytes |',
        '|---|---:|---:|---:|---:|---:|']
    for r in rows:
        lines.append(f"| {r['id']} | {sci(r['ideal_curve_max_abs'])} | {sci(r['ideal_curve_mean_abs'])} | {sci(r['fixed_sample_max_abs'])} | {sci(r['fixed_sample_mean_abs'])} | {r['interpolation_coefficient_bytes']} |")
    lines+=['','曲線數值引用已核對指紋的既有分析；平均是[-4,2]的abs(error)積分除以6。樣本誤差對本輪相同16,384個量化輸入，以110位GELU重新核對。兩者均不是模型PPL；係數bytes不含索引、控制資料、欄位展開或證明記憶體。','',
        '## 六輪原始數據','',
        '| 輪次 | 順序 | H05秒 | H025秒 | H0125秒 | H05 MiB | H025 MiB | H0125 MiB |',
        '|---:|---|---:|---:|---:|---:|---:|---:|']
    for r in plan['rounds']:
        ts=[next(v for v in formal if v['round']==r['round'] and v['id']==name) for name in IDS]
        vals=[f"{v['proving_seconds']:.6f}" for v in ts]+[f"{v['peak_proving_resident_bytes']/1048576:.3f}" for v in ts]
        lines.append('| '+str(r['round'])+' | '+' → '.join(r['order'])+' | '+' | '.join(vals)+' |')
    lines+=['','## 公平條件與核對','',
        '- 三組皆直接計算Hermite三次多項式，每格4係數；同S=2^24輸入、C=2^40係數/輸出，係數最近偶數捨入，最後floor一次。沒有換成Φ線性、加補償、取絕對值或尾端近似。',
        '- 三組最高局部byte直接查0..127、0..63、0..31整數短表；全部修復scaled-only規則漏洞，保留舊控制接受、新正式電路拒絕同一錯格證人的證據。',
        '- 相同公開X/Y綁定、整數商餘數與signed範圍、no-wrap界檢查。全部輸入與邊界先經Python高精度核對，再由每個Rust程序核對全部整數輸出。',
        '- 三方法六種排列事前固定，各方法在每個執行位置各兩次；每方法每輪獨立程序1暖機+1正式，36份proof全部驗證成功，18次正式各6。暖機排除，不刪慢結果。',
        '- proving time只含create_proof至finalize，不含準備/keygen/寫檔/verify。memory是同時段整個程序最高抽樣RSS，包含參數、金鑰、輸入與配置器保留空間；不是表格大小、proof大小或新增配置量。MiB=1,048,576 bytes。',
        f"- 目標5ms抽樣，全部36次最大實際間距 {1000*max(v['max_sample_gap_seconds'] for v in traces):.3f}ms；可能漏掉短暫尖峰。保留每程序前後host_observations。",
        '- 每個程序均核對損壞proof與錯公開輸出被拒絕；本報告逐筆重算trace峰值、增量、抽樣間距、正式統計及全部凍結指紋。',
        '- 只新增獨立hermite_width_bench.rs與此量測。舊Rust、原始資料、模型正式雙總覽與ZIP不改；沒有新PPL或完整模型證明。',
        '- 原始資料：runs/；跑前設定與指紋：plan.json、input_freeze.json、execution_freeze.json、review.json；彙整：comparison_summary.json、comparison.csv、paired_rounds.csv、raw_measurements.csv。','',
        '已做：完成三種Hermite格寬六輪實測。',
        '是否成功：全部證明通過；精準度與效能取捨如表。',
        '你的下一步：依誤差門檻與本輪實測選擇格寬。','']
    (out/'RESULTS.md').write_text('\n'.join(lines))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(10,4.5),layout='constrained')
    for ax,key,title,unit in [(axes[0],'proving_seconds','Proving time','Seconds'),
                            (axes[1],'peak_proving_resident_bytes','Peak sampled process memory','MiB')]:
        for name in IDS:
            series=sorted((v for v in formal if v['id']==name),key=lambda v:v['round'])
            ax.plot(range(1,7),[v[key]/(1048576 if unit=='MiB' else 1) for v in series],marker='o',label=name)
        ax.set(title=title,xlabel='Counterbalanced round',ylabel=unit,ylim=(0,None),xticks=range(1,7))
        ax.spines[['top','right']].set_visible(False)
    axes[0].legend(frameon=False)
    fig.suptitle('Cubic Hermite: h=0.5 / 0.25 / 0.125 | same circuit layout\n16,384 shared inputs in [-4,2] | 4 threads | six permutations',fontsize=11)
    fig.savefig(out/'comparison.png',dpi=180);plt.close(fig)
    shutil.copy2(__file__,out/'execution_source'/Path(__file__).name)
    save(out/'artifact_hashes.json',{str(p.relative_to(out)):sha(p) for p in sorted(out.rglob('*')) if p.is_file() and p.name!='artifact_hashes.json'})
    print(json.dumps(dict(rows=rows,comparisons=comparisons,all_passed=True),indent=2,ensure_ascii=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    main(parser.parse_args().output.resolve())
