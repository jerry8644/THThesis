"""Audit all raw proofs/traces and report H1/H05 versus symmetric P18."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import shutil
import statistics

IDS = ['H1', 'H05', 'P18']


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
    assert all(case['inputs'] == cases['H1']['inputs'] for case in cases.values())
    assert len(cases['H1']['inputs']) == 16384
    assert [cases[name]['cells'] for name in IDS] == [6, 12, 18]
    prep = read(out / 'preparation_validation.json')
    assert prep['all_passed']
    usage = read(out / 'sample_usage.json')
    assert usage['total'] == 16384 and sum(usage['by_magnitude_section'].values()) == 16384
    curves = read(out / 'curve_accuracy.json')
    measurements, traces, layouts, designs = [], [], {}, {}
    expected_order = [(r['round'], j, name) for r in plan['rounds'] for j, name in enumerate(r['order'], 1)]
    assert [(r['round'], r['position'], r['id']) for r in complete['records']] == expected_order
    for entry in complete['records']:
        result_file = out / entry['result']
        assert sha(result_file) == entry['result_sha256']
        result, folder, name = read(result_file), result_file.parent, entry['id']
        assert result['id'] == name and result['operations'] == 16384
        assert result['k'] == 15 and result['threads'] == '4'
        assert result['checks']['passed'] and len(result['checks']['rejected_mutations']) >= 10
        assert (result['advice_columns'], result['fixed_columns'], result['lookup_arguments']) == {
            'H1':(26,8,19), 'H05':(26,9,19), 'P18':(30,8,23)}[name]
        assert result['constraint_degree'] == 5 and result['extended_domain_rows'] == 131072
        if name == 'H05':
            attack = result['checks']['fractional_byte_control']
            assert attack['unsafe_scaled_only_lookup_accepted'] and attack['production_seven_bit_lookup_rejected']
            assert not attack['unsafe_variant_available_to_cli']
        if name == 'P18':
            assert result['checks']['fractional_plain_byte_rejected']
            assert result['checks']['boundary_outputs_and_table_ids_match']
        assert result['proof_tamper_and_wrong_public_output_rejected']
        integer = read(folder / 'full_integer_output_check.json')
        assert integer['passed'] and integer['exact_python_rust_outputs_match'] and integer['operations'] == 16384
        layout = {k: result[k] for k in ['advice_columns', 'fixed_columns', 'lookup_arguments', 'constraint_degree', 'extended_domain_rows']}
        if name in layouts:
            assert layout == layouts[name]
        layouts[name] = layout
        if name in designs:
            assert designs[name] == result['design']
        designs[name] = result['design']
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
        rows.append(dict(id=name, cells=cases[name]['cells'],
            proving_seconds_median=statistics.median(t), proving_seconds_min=min(t), proving_seconds_max=max(t),
            proving_peak_rss_mib_max=max(m)/1048576, proving_peak_rss_mib_median=statistics.median(m)/1048576,
            proving_peak_rss_mib_min=min(m)/1048576,
            incremental_peak_mib_max=max(v['incremental_peak_bytes'] for v in trials)/1048576,
            pre_proving_rss_mib_median=statistics.median(v['resident_before_bytes'] for v in trials)/1048576,
            fixed_sample_max_abs=float(check['real_input_error_at_quantized_input']['max_abs']),
            fixed_sample_mean_abs=float(check['real_input_error_at_quantized_input']['mean_abs']),
            ideal_curve_max_abs=float(curve['max_abs']), ideal_curve_mean_abs=float(curve['mean_abs']),
            interpolation_coefficient_bytes=cases[name]['cells']*(2 if name == 'P18' else 4)*8,
            **layouts[name]))
    candidate = rows[-1]
    comparisons, paired = [], []
    for baseline in rows[:2]:
        pairs = []
        for i in range(1,7):
            h = next(r for r in formal if r['round'] == i and r['id'] == baseline['id'])
            p = next(r for r in formal if r['round'] == i and r['id'] == 'P18')
            pairs.append(dict(round=i, baseline=baseline['id'], baseline_seconds=h['proving_seconds'],
                p18_seconds=p['proving_seconds'], time_ratio=p['proving_seconds']/h['proving_seconds'],
                baseline_peak_rss_mib=h['peak_proving_resident_bytes']/1048576,
                p18_peak_rss_mib=p['peak_proving_resident_bytes']/1048576,
                rss_ratio=p['peak_proving_resident_bytes']/h['peak_proving_resident_bytes']))
        paired.extend(pairs)
        comparisons.append(dict(baseline=baseline['id'], candidate='P18',
            time_change_percent=100*(candidate['proving_seconds_median']/baseline['proving_seconds_median']-1),
            rss_max_change_percent=100*(candidate['proving_peak_rss_mib_max']/baseline['proving_peak_rss_mib_max']-1),
            candidate_faster_pairs=sum(v['time_ratio']<1 for v in pairs),
            candidate_lower_rss_pairs=sum(v['rss_ratio']<1 for v in pairs),
            paired_time_ratio_median=statistics.median(v['time_ratio'] for v in pairs),
            paired_rss_ratio_median=statistics.median(v['rss_ratio'] for v in pairs)))
    summary = dict(rows=rows, comparisons=comparisons, paired_rounds=paired,
        all_proofs_verified=True, total_proofs=36, measured_proofs=18, measured_per_case=6,
        warmups_excluded=True, same_inputs_and_params=True, no_new_model_ppl=True,
        layouts=layouts, circuit_designs=designs, input_usage=usage, memory_definition=freeze['memory'], time_definition=freeze['time'],
        hardware={key:freeze[key] for key in ['cpu','system_memory_bytes','threads','platform']},
        limitations=['Local [-4,2] activation proof, not full GPT-2 proving or PPL',
                     '18 positive-side interpolation cells plus explicit control/lookup columns; unequal cell counts',
                     'Six repetitions per method on a non-exclusive machine',
                     'Sampled RSS includes keys and retained allocations; not raw LUT size or guaranteed instantaneous peak',
                     'Candidate uses specified tail approximation; methods need not have equal accuracy'])
    save(out/'comparison_summary.json',summary)
    save(out/'measurement_validation.json',dict(all_passed=True,total_proofs=36,measured_proofs=18,
        frozen_files_unchanged=True,inputs_and_parameters_match=True,trace_checks=traces))
    for filename, data in [('comparison.csv',rows),('paired_rounds.csv',paired),('raw_measurements.csv',measurements)]:
        keys=list(dict.fromkeys(k for r in data for k in r))
        with (out/filename).open('w',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=keys);writer.writeheader();writer.writerows(data)
    lines=['# 單側18格線性Φ乘x vs 均勻Hermite：局部證明實測','',
        '三組在同次重新量測。範圍[-4,2]、相同16,384筆已封存GPT-2輸入；本機Halo2，4threads，k=15。','',
        '| 方法 | 插值格數 | proving time中位秒 | 六次時間範圍秒 | 最高抽樣記憶體MiB | 峰值記憶體中位MiB |',
        '|---|---:|---:|---:|---:|---:|']
    for r in rows:
        label={'H1':'Hermite interval=1','H05':'Hermite interval=0.5','P18':'線性Φ乘x，單側共用'}[r['id']]
        lines.append(f"| {label} | {r['cells']} | {r['proving_seconds_median']:.6f} | {r['proving_seconds_min']:.6f}–{r['proving_seconds_max']:.6f} | {r['proving_peak_rss_mib_max']:.3f} | {r['proving_peak_rss_mib_median']:.3f} |")
    lines += ['', 'P18相對兩組Hermite（負值代表較少）：','']
    for c in comparisons:
        lines.append(f"- 對{c['baseline']}：時間 {c['time_change_percent']:+.3f}%，記憶體 {c['rss_max_change_percent']:+.3f}%；六輪中較快 {c['candidate_faster_pairs']}/6，記憶體較少 {c['candidate_lower_rss_pairs']}/6。")
    lines += ['', '## 新方案定義與公平條件','',
        '- u=abs(x)，[0,1]四格、[1,2]八格、[2,3.5]六格；格寬依序0.25、0.125、0.25。正負側共用同一份18格係數。',
        '- u>=3.5取Φ(u)=1；正尾GELU=x，負尾GELU=0。負側使用Φ(-u)=1-Φ(u)。本次輸入範圍只包含負側尾端；不將正側範圍外輸入算入正式時間。',
        f"- 本批輸入依|x|分區：{usage['by_magnitude_section']}，其中尾端實際有{usage['by_table_id']['19']}筆，全部18個插值格均有樣本。詳細符號與選格次數在sample_usage.json。",
        '- 18格只計插值格，另有1個尾端控制列與1個停用列，主要tuple表共20列；還有byte範圍表。所有選格、符號、範圍、lookup與整數檢查均納入實際電路成本。不能把18稱為全部lookup欄位或列數。',
        '- 輸入S=2^24、係數/輸出C=2^40；係數最近偶數捨入，最後floor一次。中間Φ不取整。原始係數儲存不含控制資料與Halo2欄位展開。',
        '- H1與H05直接插值GELU；H05的最高位範圍限制已修正，修正成本計入本輪。沒有拿歷史存在漏洞的H05量測當比較值。',
        '- 符號、絕對值、分區、尾端與輸出均在證明內檢查；不是在外部先告知答案再省略檢查。相同公開輸入/輸出綁定及同一參數檔。',
        '- 六輪採三方法全部六種排列，各方法在第一/第二/第三位置各兩次；每方法每輪獨立程序，1次暖機、1次正式，共36份有效proof、18次正式。全部資料保留。',
        '- proving time只含create_proof至finalize；不含準備、keygen、寫檔與verify。主值為六次正式時間中位數。',
        '- memory size為證明期間整個程序最高抽樣RSS，包含金鑰、參數、輸入與保留配置；不是lookup大小、proof大小或新增記憶體。MiB=1,048,576 bytes。',
        f"- RSS目標每5ms抽樣，本輪最長實際間距 {1000*max(v['max_sample_gap_seconds'] for v in traces):.3f}ms；可能漏掉短暫尖峰。本機非獨占，保留程序前後host_observations。",'',
        '## 實際樣本精準度與電路資料','',
        '以下精準度為相同16,384個量化輸入對精確GELU，非全域誤差上界，也不是模型PPL。','',
        '| 方法 | 最大絕對誤差 | 平均絕對誤差 | 插值係數bytes | advice | fixed | lookup | 最高約束次數 |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        lines.append(f"| {r['id']} | {sci(r['fixed_sample_max_abs'])} | {sci(r['fixed_sample_mean_abs'])} | {r['interpolation_coefficient_bytes']} | {r['advice_columns']} | {r['fixed_columns']} | {r['lookup_arguments']} | {r['constraint_degree']} |")
    lines += ['', '另外保存[-4,2]理想實數曲線的數值極值及積分（非嚴格區間證書）：','',
        '| 方法 | 曲線最大絕對誤差 | 曲線均勻平均絕對誤差 |','|---|---:|---:|']
    for r in rows:
        lines.append(f"| {r['id']} | {sci(r['ideal_curve_max_abs'])} | {sci(r['ideal_curve_mean_abs'])} |")
    lines += ['', 'P18在-3.5的尾端切換有約8.142018 × 10^-4的跳躍，已計入曲線誤差；不能把尾端近似當成無誤差。精準度比較以各表為準，沒有做新的模型PPL。']
    lines += ['', '## 原始輪次','',
        '| 輪次 | 執行順序 | H1秒 | H05秒 | P18秒 | H1 MiB | H05 MiB | P18 MiB |',
        '|---:|---|---:|---:|---:|---:|---:|---:|']
    for r in plan['rounds']:
        trials=[next(v for v in formal if v['round']==r['round'] and v['id']==name) for name in IDS]
        values=[f"{v['proving_seconds']:.6f}" for v in trials]+[f"{v['peak_proving_resident_bytes']/1048576:.3f}" for v in trials]
        lines.append('| '+str(r['round'])+' | '+' → '.join(r['order'])+' | '+' | '.join(values)+' |')
    lines += ['', '## 核對與限制','',
        '- 三組原始輸入、係數、整數公式與邊界先經高精度核對；每個Rust程序再次核對全部輸出，包含拒絕錯誤證人檢查。',
        '- 36份實際proof全部驗證成功，並檢查損壞proof與錯誤公開輸出會遭拒絕。逐筆重算所有記憶體軌跡、正式統計與凍結指紋。',
        '- 本次只比較指定設定；格數、近似形式與誤差不同，不宣稱等精度下的全域最佳。固定尾端近似有自己的誤差，不能視為精確GELU。',
        '- 尚未測新方案模型PPL或完整模型證明，不由本次局部時間推論整體加速。原模型雙總覽、ZIP、既有資料與舊binary來源均不覆寫。',
        '- RESULTS.md與comparison_summary.json為結果，runs/為全部proof/trace；plan.json、input_freeze.json與execution_freeze.json保存跑前設定及指紋，REVIEW.md保存獨立電路審查。','',
        '已做：完成三方法六輪實測及原始資料核對。',
        '是否成功：全部證明通過；效能取捨以本報告主表為準。',
        '你的下一步：依實測取捨選擇要進行模型品質驗證的固定配置。','']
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
    fig.suptitle('H1: Hermite 6 cells | H05: Hermite 12 cells | P18: symmetric Phi 18 cells\n16,384 shared inputs in [-4,2] | 4 threads | six permutations',fontsize=11)
    fig.savefig(out/'comparison.png',dpi=180);plt.close(fig)
    shutil.copy2(__file__,out/'execution_source'/Path(__file__).name)
    save(out/'artifact_hashes.json',{str(p.relative_to(out)):sha(p) for p in sorted(out.rglob('*')) if p.is_file() and p.name!='artifact_hashes.json'})
    print(json.dumps(dict(rows=rows,comparisons=comparisons,all_passed=True),indent=2,ensure_ascii=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    main(parser.parse_args().output.resolve())
