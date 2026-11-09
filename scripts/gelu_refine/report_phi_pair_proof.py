"""Validate every paired proof trace and report H1 versus factored Phi PL48."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import shutil
import statistics


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')


def sci(value):
    value = float(value)
    if not value:
        return '0'
    exponent = math.floor(math.log10(abs(value)))
    return f'{value / 10**exponent:.6f} × 10^{exponent}'


def main(out):
    complete = json.loads((out / 'run_complete.json').read_text())
    freeze = json.loads((out / 'execution_freeze.json').read_text())
    plan = json.loads((out / 'plan.json').read_text())
    prep = json.loads((out / 'preparation_validation.json').read_text())
    assert complete['all_cases_completed'] and complete['fresh_processes'] == 12
    assert sha(out / 'execution_freeze.json') == (out / 'execution_freeze.sha256').read_text().strip()
    assert sha(out / 'plan.json') == freeze['plan_sha256']
    assert freeze['schedule'] == plan['paired_rounds']
    assert sha(out / 'input_freeze.json') == freeze['input_freeze_sha256']
    for name, digest in json.loads((out / 'input_freeze.json').read_text()).items():
        assert sha(out / name) == digest, name
    for name, digest in freeze['source_files'].items():
        assert sha(out / name) == digest, name
    assert sha(out / 'params/k15.bin') == freeze['shared_params_sha256']
    cases = {name: json.loads((out / f'{name}.json').read_text()) for name in ['H1', 'PL48']}
    assert cases['H1']['inputs'] == cases['PL48']['inputs']
    assert len(cases['H1']['inputs']) == 16384
    measurements, trace_checks, layouts = [], [], {}
    for entry in complete['records']:
        result_file = out / entry['result']
        assert sha(result_file) == entry['result_sha256']
        result = json.loads(result_file.read_text())
        name, folder = entry['id'], result_file.parent
        assert result['id'] == name and result['operations'] == 16384
        assert result['k'] == 15 and result['threads'] == '4'
        assert result['constraint_degree'] == 5
        assert result['advice_columns'] == (26 if name == 'H1' else 21)
        assert result['fixed_columns'] == (8 if name == 'H1' else 7)
        assert result['lookup_arguments'] == (19 if name == 'H1' else 16)
        integer_check = json.loads((folder / 'full_integer_output_check.json').read_text())
        assert integer_check['passed'] and integer_check['exact_python_rust_outputs_match']
        assert integer_check['operations'] == 16384
        assert result['checks']['passed'] and len(result['checks']['rejected_mutations']) >= 10
        if name == 'PL48':
            attack = result['checks']['fractional_byte_control']
            assert attack['unsafe_scaled_only_lookup_accepted']
            assert attack['production_five_bit_lookup_rejected']
            assert not attack['unsafe_variant_available_to_cli']
        assert result['proof_tamper_and_wrong_public_output_rejected']
        assert len(result['trials']) == 2
        layouts[name] = {key: value for key, value in result.items()
                         if key not in ['trials', 'params_seconds', 'keygen_seconds']}
        for trial in result['trials']:
            number = trial['trial']
            assert trial == json.loads((folder / f'trial_{number}.json').read_text())
            assert trial['verified'] and trial['warmup'] == (number == 0)
            proof = folder / f'trial_{number}.proof'
            assert proof.stat().st_size == trial['proof_bytes']
            trace_file = folder / f'trial_{number}_memory.json'
            trace = json.loads(trace_file.read_text())
            assert len(trace) == trial['memory_samples'] and len(trace) > 3
            times = [sample['seconds'] for sample in trace]
            assert times == sorted(times) and times[0] == 0 and times[-1] == trial['proving_seconds']
            assert trace[0]['resident_bytes'] == trial['resident_before_bytes']
            assert trace[-1]['resident_bytes'] == trial['resident_after_bytes']
            assert max(sample['resident_bytes'] for sample in trace) == trial['peak_proving_resident_bytes']
            assert trial['incremental_peak_bytes'] == trial['peak_proving_resident_bytes'] - trial['resident_before_bytes']
            gap = max(b - a for a, b in zip(times, times[1:]))
            measurements.append(dict(round=entry['round'], position=entry['position'], id=name, **trial))
            trace_checks.append(dict(round=entry['round'], id=name, trial=number,
                trace_sha256=sha(trace_file), proof_sha256=sha(proof),
                result_sha256=sha(result_file), max_sample_gap_seconds=gap, passed=True))
    assert len(measurements) == 24
    formal = [record for record in measurements if not record['warmup']]
    assert len(formal) == 12
    accuracy = json.loads((out / 'accuracy_reference.json').read_text())
    assert sha(accuracy['source']) == accuracy['source_sha256']
    rows = []
    for name in ['H1', 'PL48']:
        trials = [record for record in formal if record['id'] == name]
        assert len(trials) == 6 and sorted(record['round'] for record in trials) == list(range(1, 7))
        times = [record['proving_seconds'] for record in trials]
        memories = [record['peak_proving_resident_bytes'] for record in trials]
        numerical = next(record for record in accuracy['cases'] if record['cells'] == cases[name]['cells'])
        fixed = next(record for record in prep['cases'] if record['id'] == name)
        rows.append(dict(id=name, cells=cases[name]['cells'], interval=cases[name]['interval'],
            proving_seconds_median=statistics.median(times), proving_seconds_min=min(times), proving_seconds_max=max(times),
            proving_peak_rss_bytes_max=max(memories), proving_peak_rss_bytes_median=statistics.median(memories),
            proving_peak_rss_mib_max=max(memories) / 1048576,
            proving_peak_rss_mib_median=statistics.median(memories) / 1048576,
            proving_peak_rss_mib_min=min(memories) / 1048576,
            pre_proving_rss_mib_median=statistics.median(record['resident_before_bytes'] for record in trials) / 1048576,
            incremental_peak_mib_max=max(record['incremental_peak_bytes'] for record in trials) / 1048576,
            ideal_curve_max_abs=numerical['max_abs'], ideal_curve_mean_abs=numerical['mean_abs'],
            fixed_sample_max_abs=float(fixed['real_input_error_at_quantized_input']['max_abs']),
            fixed_sample_mean_abs=float(fixed['real_input_error_at_quantized_input']['mean_abs']),
            raw_coefficient_bytes=numerical['raw_coefficients_64bit_bytes'],
            operations=16384, k=15, advice_columns=layouts[name]['advice_columns'],
            constraint_degree=layouts[name]['constraint_degree']))
    baseline, candidate = rows
    paired = []
    for number in range(1, 7):
        h = next(record for record in formal if record['round'] == number and record['id'] == 'H1')
        p = next(record for record in formal if record['round'] == number and record['id'] == 'PL48')
        paired.append(dict(round=number, order='H1 → PL48' if h['position'] == 1 else 'PL48 → H1',
            hermite_seconds=h['proving_seconds'], phi_seconds=p['proving_seconds'],
            time_ratio=p['proving_seconds'] / h['proving_seconds'],
            hermite_peak_rss_mib=h['peak_proving_resident_bytes'] / 1048576,
            phi_peak_rss_mib=p['peak_proving_resident_bytes'] / 1048576,
            rss_ratio=p['peak_proving_resident_bytes'] / h['peak_proving_resident_bytes']))
    comparison = dict(
        time_ratio=candidate['proving_seconds_median'] / baseline['proving_seconds_median'],
        rss_max_ratio=candidate['proving_peak_rss_bytes_max'] / baseline['proving_peak_rss_bytes_max'],
        rss_median_ratio=candidate['proving_peak_rss_bytes_median'] / baseline['proving_peak_rss_bytes_median'],
        time_change_percent=100 * (candidate['proving_seconds_median'] / baseline['proving_seconds_median'] - 1),
        rss_max_change_percent=100 * (candidate['proving_peak_rss_bytes_max'] / baseline['proving_peak_rss_bytes_max'] - 1),
        candidate_faster_pairs=sum(record['time_ratio'] < 1 for record in paired),
        candidate_lower_rss_pairs=sum(record['rss_ratio'] < 1 for record in paired),
        paired_time_ratio_median=statistics.median(record['time_ratio'] for record in paired),
        paired_rss_ratio_median=statistics.median(record['rss_ratio'] for record in paired),
        curve_precision_better=(candidate['ideal_curve_max_abs'] < baseline['ideal_curve_max_abs'] and candidate['ideal_curve_mean_abs'] < baseline['ideal_curve_mean_abs']),
        sample_precision_better=(candidate['fixed_sample_max_abs'] < baseline['fixed_sample_max_abs'] and candidate['fixed_sample_mean_abs'] < baseline['fixed_sample_mean_abs']))
    comparison['all_three_primary_metrics_better_in_this_measurement'] = (
        comparison['curve_precision_better'] and comparison['sample_precision_better'] and
        comparison['time_ratio'] < 1 and comparison['rss_max_ratio'] < 1)
    summary = dict(rows=rows, paired_rounds=paired, comparison=comparison,
        all_proofs_verified=True, total_proofs=24, measured_proofs=12, measured_per_case=6,
        warmups_excluded=True, same_inputs_and_params=True, no_new_model_ppl=True,
        memory_definition=freeze['memory'], time_definition=freeze['time'], layouts=layouts,
        hardware={key: freeze[key] for key in ['cpu', 'system_memory_bytes', 'threads', 'platform']},
        limitations=['Local 16384 operations from one archived GPT-2 prompt, not full-model proving or PPL',
                     'Six counterbalanced pairs on a non-exclusive machine; no universal speedup claim',
                     'RSS is sampled process memory including retained keys and allocations, not raw LUT size',
                     'Both methods use their specified table sizes, not equal cell budgets',
                     'Correctness checks are not a complete cryptographic security audit'])
    save(out / 'comparison_summary.json', summary)
    save(out / 'measurement_validation.json', dict(all_passed=True, total_proofs=24, measured_proofs=12,
        inputs_and_parameters_match=True, frozen_files_unchanged=True, trace_checks=trace_checks))
    for filename, data in [('comparison.csv', rows), ('paired_rounds.csv', paired), ('raw_measurements.csv', measurements)]:
        keys = list(dict.fromkeys(key for record in data for key in record))
        with (out / filename).open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=keys)
            writer.writeheader()
            writer.writerows(data)
    conclusion = ('這次局部實測中，候選的曲線／樣本精準度、時間中位數及最高抽樣RSS都較好。'
                  if comparison['all_three_primary_metrics_better_in_this_measurement'] else
                  '這次局部實測沒有達成精準度、時間中位數與最高抽樣RSS三項同時較好；各項取捨見表。')
    lines = ['# Hermite 6格 vs 線性Φ乘x 48格：局部證明實測', '',
        '日期：2026-11-02。H1與PL48都在本輪重跑，沒有拿歷史H1時間作比較。', '',
        '**' + conclusion + '** 結果只限本次範圍、輸入、定點表示及Halo2實作，不能直接推論模型PPL或所有ZKP系統。', '',
        '| 方法 | 格數 | proving time中位秒 | 六次時間範圍秒 | 最高抽樣RSS MiB | 六次峰值RSS中位 MiB |',
        '|---|---:|---:|---:|---:|---:|']
    for record in rows:
        lines.append(f"| {record['id']} | {record['cells']} | {record['proving_seconds_median']:.6f} | {record['proving_seconds_min']:.6f}–{record['proving_seconds_max']:.6f} | {record['proving_peak_rss_mib_max']:.3f} | {record['proving_peak_rss_mib_median']:.3f} |")
    lines += ['', f"PL48相對H1：時間中位數變化 {comparison['time_change_percent']:+.3f}%；最高抽樣RSS變化 {comparison['rss_max_change_percent']:+.3f}%。負值代表較少。六輪中時間較少 {comparison['candidate_faster_pairs']}/6，RSS較少 {comparison['candidate_lower_rss_pairs']}/6。", '',
        '## 精準度與係數儲存', '',
        '| 方法 | 理想曲線最大絕對誤差 | 理想曲線均勻平均絕對誤差 | 16,384定點輸出最大誤差 | 16,384定點輸出平均誤差 | 原始係數bytes |',
        '|---|---:|---:|---:|---:|---:|']
    for record in rows:
        lines.append(f"| {record['id']} | {sci(record['ideal_curve_max_abs'])} | {sci(record['ideal_curve_mean_abs'])} | {sci(record['fixed_sample_max_abs'])} | {sci(record['fixed_sample_mean_abs'])} | {record['raw_coefficient_bytes']} |")
    lines += ['',
        '曲線範圍[-4,2]；均勻平均為abs(error)積分除以6，引用前次已核對數值分析。定點誤差在本次重新以110位精確GELU、相同量化輸入核對；它不是PPL。原始係數bytes按i64計，未含索引與欄位展開；不能當成證明RSS。PL48用了更多格數而非同格數勝出。', '',
        '## 每輪原始比較', '',
        '| 輪次 | 順序 | H1秒 | PL48秒 | 時間比PL48/H1 | H1 RSS MiB | PL48 RSS MiB |',
        '|---:|---|---:|---:|---:|---:|---:|']
    for record in paired:
        lines.append(f"| {record['round']} | {record['order']} | {record['hermite_seconds']:.6f} | {record['phi_seconds']:.6f} | {record['time_ratio']:.4f} | {record['hermite_peak_rss_mib']:.3f} | {record['phi_peak_rss_mib']:.3f} |")
    lines += ['', '## 公平條件與計算定義', '',
        '- 兩組相同16,384個已封存GPT-2輸入，範圍只看[-4,2]；不是整個GPT-2的證明。相同公開輸入/輸出綁定，沒有把一方改成更弱的任務。',
        '- 輸入縮放S=2^24，係數與輸出C=2^40；輸入/係數最近偶數捨入，最後只floor一次。H1六格每格四係數；PL48間距1/8，每格[B=Phi(left), A=secant slope]兩係數。',
        '- H1證明整數三次多項式；PL48證明 N=X*(A*T+B*S)=Y*S²+r，0<=r<S²。T為整數局部座標，輸出為Y/C。沒有中間Phi取整；全部係數、選格、邊界、商餘數與整數界檢查都保留。',
        '- PSE Halo2 v0.3.0固定commit，BN254 KZG SHPLONK，k=15，4threads，使用與歷史基準完全相同的參數檔。舊main.rs保持原樣，本次新增獨立phi_pair_bench binary。',
        '- H1運算欄位26，PL48為21；兩者最高約束次數5，延伸運算容量仍相同。實測不是只用乘法次數或表格大小推估。',
        '- PL48正式量測前修正區段範圍檢查：最高位直接查0..31短表，避免有限體內的非整數值通過原乘8再查0..255的限制。修正成本已計入；H1固定欄位8，PL48為7（不是初評估算的6）。',
        '- 事先固定六輪交替AB/BA。每方法每輪獨立程序，先1次完整暖機，再1次正式；共12個程序、24份有效proof，12次正式量測。暖機不納入主表，沒有挑掉較慢結果。',
        '- 時間只從create_proof到transcript.finalize，不含資料準備、keygen、寫檔、verify。',
        '- memory size是同一證明時段整個程序RSS最高抽樣值，包含金鑰、參數、輸入與保留空間；不是proof size、係數表大小或新增用量。MiB=1,048,576 bytes。',
        f"- 目標RSS抽樣間距5ms，全部24次紀錄的最長實際間隔為 {1000 * max(record['max_sample_gap_seconds'] for record in trace_checks):.3f}ms。可能漏掉短暫尖峰。",
        '- 本機非獨占，保留每個程序前後的load/swap/記憶體觀察於host_observations.jsonl；不能由單一CPU快照解釋個別差異。', '',
        '## 核對與限制', '',
        '- 全部輸入輸出先經Python整數及110位公式核對，Rust再次核對全部16,384筆；邊界及相鄰刻度、錯係數/錯格/錯輸出/錯範圍/有限體假答案拒絕檢查均保留。',
        '- 全部24份實際proof驗證成功，各程序暖機proof另核對損壞proof及錯公開輸出會被拒絕。trace、proof、結果與跑前凍結指紋由本報告腳本逐筆重新核對。',
        '- 獨立審查先重現舊式範圍限制接受錯格證人的反例，再確認正式PL48拒絕同一反例。原H1間距1不受此漏洞影響；歷史H05/H025的縮放範圍檢查有同類疑慮，舊數值輸出不因此變成錯誤，但不能沿用其檢查結果宣稱範圍約束健全。舊程式與歷史結果原樣保留，修復及重測不屬本次兩組比較。',
        '- 新候選在不跨零格上有理想GELU輸出偏低的方向性。雖然本次最大/平均絕對誤差較小，沒有跑新的模型PPL、top-1或獨立資料泛化驗證。',
        '- 本次是指定的H1對PL48局部比較，不是全域最少格、最佳電路或完整密碼學安全稽核；本機參數只供開發實測。',
        '- 原始實驗、前次初評、原模型雙總覽與ZIP沒有被覆寫；本次只新增局部證明與獨立比較報告。', '',
        '## 保存資料', '',
        '- plan.json / input_freeze.json：跑前設定、原輸入與係數。',
        '- execution_freeze.json / execution_source/：本次binary指紋、原始碼、依賴、輪次與硬體。',
        '- runs/round_01–round_06：所有24份proof、逐次時間、RSS軌跡與檢查日誌。',
        '- comparison_summary.json / comparison.csv / paired_rounds.csv / raw_measurements.csv：彙整及原始數字。',
        '- measurement_validation.json：每份proof與記憶體軌跡的重算和指紋。', '',
        '已做：完成H1與PL48六輪配對實測與原始資料核對。',
        '是否成功：全部proof通過；三項比較結果以本報告主表為準，未推論模型PPL。',
        '你的下一步：依實測收益決定是否進行固定配置的模型品質驗證。', '']
    (out / 'RESULTS.md').write_text('\n'.join(lines))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), layout='constrained')
    colors = {'H1': '#3069a1', 'PL48': '#d98232'}
    for axis, key, title, ylabel in [(axes[0], 'proving_seconds', 'Proving time', 'Seconds'),
                                     (axes[1], 'peak_proving_resident_bytes', 'Peak sampled process memory', 'MiB')]:
        for name in ['H1', 'PL48']:
            series = sorted((record for record in formal if record['id'] == name), key=lambda record: record['round'])
            values = [record[key] / (1048576 if key.endswith('bytes') else 1) for record in series]
            axis.plot(range(1, 7), values, marker='o', color=colors[name], label=name)
        axis.set_title(title)
        axis.set_xlabel('Counterbalanced pair')
        axis.set_ylabel(ylabel)
        axis.set_xticks(range(1, 7))
        axis.set_ylim(bottom=0)
        axis.spines[['top', 'right']].set_visible(False)
    axes[0].legend(frameon=False)
    fig.suptitle('H1: cubic Hermite, 6 cells | PL48: linear Phi times x, 48 cells\n16,384 shared inputs | PSE Halo2 | 4 threads | fresh process + warmup', fontsize=11)
    fig.savefig(out / 'comparison.png', dpi=180)
    plt.close(fig)
    shutil.copy2(__file__, out / 'execution_source' / Path(__file__).name)
    save(out / 'artifact_hashes.json', {str(path.relative_to(out)): sha(path) for path in sorted(out.rglob('*'))
                                      if path.is_file() and path.name != 'artifact_hashes.json'})
    print(json.dumps(dict(rows=rows, comparison=comparison, all_passed=True), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    main(parser.parse_args().output.resolve())
