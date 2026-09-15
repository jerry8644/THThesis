"""Verify both finished runs and write the comparison and four-figure gallery."""
import csv
import hashlib
import json
from pathlib import Path
import mpmath as mp

ROOT=Path(__file__).resolve().parents[3]
BASE=ROOT/'results/gelu_uniform_hermite_mae'


def read(path):
    with path.open() as stream:return list(csv.DictReader(stream))


def main():
    mp.mp.dps=170
    summaries=[];source_hashes=[]
    for h,folder in [('0.5','2026-09-10-h0.5'),('0.25','2026-09-09-v2'),('0.125','2026-09-10-h0.125')]:
        out=BASE/folder;manifest=json.loads((out/'manifest.json').read_text())
        assert (manifest['stage1'],manifest['stage2'],manifest['status'])==('complete','complete','complete')
        n=int(128/mp.mpf(h));rows=read(out/'uniform_interval_stats.csv')
        layers=read(out/'interval_stats.csv');pooled=read(out/'pooled_interval_stats.csv')
        assert len(rows)==n and len(layers)==12*n and len(pooled)==n
        coverage=json.loads((out/'coverage.json').read_text());assert coverage['pooled']['total']==421982208
        assert json.loads((out/'precision_checks.json').read_text())['stage2']['all_passed']
        audit=json.loads((out/'reuse_audit.json').read_text());assert audit['all_passed']
        source_hashes.append([r['sha256'] for r in audit['raw_files']])
        if h!='0.25':
            assert manifest['empirical_errors_recomputed_for_h']==h
            assert json.loads((out/'independent_integral_checks.json').read_text())['all_passed']
            for p in (out/'source').glob('*.py'):compile(p.read_text(),str(p),'exec')
        for r in layers+pooled:
            j=int(r['interval']);assert r['uniform_interval_mae']==rows[j]['uniform_interval_mae']
            assert r['interval_mean_curvature']==rows[j]['interval_mean_curvature']
            if int(r['count']):
                e,u=mp.mpf(r['empirical_mae']),mp.mpf(r['uniform_interval_mae'])
                assert abs(mp.mpf(r['mae_difference'])-(e-u))/u<mp.mpf('1e-90')
                assert abs(mp.mpf(r['mae_ratio'])-e/u)/max(1,abs(e/u))<mp.mpf('1e-90')
            else:
                assert all(r[field]=='' for field in ['empirical_mae','mae_difference','mae_ratio','sample_max_abs_error','mean_t2_one_minus_t2'])
        for j,p in enumerate(pooled):
            group=[layers[layer*n+j] for layer in range(12)]
            count=sum(int(r['count']) for r in group);assert count==int(p['count'])
            if count:
                expected=mp.fsum(mp.mpf(r['sum_abs_error']) for r in group if int(r['count']))/count
                assert abs(expected-mp.mpf(p['empirical_mae']))/expected<mp.mpf('1e-95')
        assert sum(int(p['count']) for p in pooled)==coverage['pooled']['inside']
        correlations=read(out/'correlations.csv');assert len(correlations)==212
        assert not any(r['status']=='unresolved' for r in correlations)
        peak=max(mp.mpf(r['uniform_interval_mae']) for r in rows)
        highest=[f"[{r['left']}, {r['right']})" for r in rows if mp.mpf(r['uniform_interval_mae'])==peak]
        weighted=mp.fsum(mp.mpf(p['sum_abs_error']) for p in pooled if int(p['count']))/coverage['pooled']['inside']
        assert abs(weighted-mp.mpf(coverage['pooled']['weighted_empirical_mae']))/weighted<mp.mpf('1e-95')
        summaries.append({'h':h,'folder':folder,'intervals':n,'peak_uniform_mae':mp.nstr(peak,16),
                          'peak_intervals':highest,'uniform_mae_full_range':mp.nstr(mp.fsum(mp.mpf(r['uniform_interval_mae']) for r in rows)/n,16),
                          'pooled_empirical_mae':mp.nstr(weighted,16),'inputs':coverage['pooled']['total']})
    assert source_hashes[0]==source_hashes[1]==source_hashes[2]
    derivative_files=[BASE/f'2026-09-10-h{h}'/'figures/fourth_derivative_samples.csv' for h in ['0.5','0.125']]
    assert derivative_files[0].read_bytes()==derivative_files[1].read_bytes()
    out=BASE/'2026-09-10-step-comparison';out.mkdir(exist_ok=True)
    (out/'validation.json').write_text(json.dumps({'all_passed':True,'summaries':summaries,
        'raw_inputs_identical_all_three_h':True,'fourth_derivative_samples_identical':True,
        'layer_and_pooled_counts_means_differences_ratios_verified':True,
        'old_h025_results_preserved':True},ensure_ascii=False,indent=2)+'\n')
    lines=['# GELU：h＝0.5、0.25、0.125 結果比較','',
           'h＝0.5、0.125 的兩個階段均已完成。h＝0.25 使用原有結果，保留原檔不變。',
           '同一批 100 段文字、GPT-2 全部 12 層，共 421,982,208 個原始輸入；兩個新 h 均重新計算全部實際誤差及分格統計，未沿用 h＝0.25 的誤差。原始輸入的檔案指紋一致，且各次均通過第一段全部 12 層模型輸入逐位元重現核對。','',
           '| h | 全範圍格數 | 最大均勻區間誤差 U | 全範圍均勻平均誤差 | 實際輸入合併平均誤差 |',
           '|---:|---:|---:|---:|---:|']
    for row in summaries:
        lines.append(f"| {row['h']} | {row['intervals']} | {row['peak_uniform_mae']} | {row['uniform_mae_full_range']} | {row['pooled_empirical_mae']} |")
    lines+=['','全範圍是 [-64,64]。各 h 的格界不同，最大 U 比較的是各自最差的格子；全範圍均勻平均誤差則在相同範圍對每個位置同等加權。實際輸入合併平均誤差按真實出現次數加權。U 不是未知輸入分布的誤差上限。','',
            '## 附圖','',
            '四階導數只由 GELU 函數決定，與 h 無關，因此兩份曲線相同；圖上 h 僅標示配對實驗。取樣間隔均維持 0.01，繪圖範圍為 [-5,5]。',
            '兩張長條圖使用相同誤差單位 ×10⁻⁶，但縱軸範圍各自調整，請依刻度比較。每張另有同名 SVG（向量圖,放大仍能維持清晰）可供排版。','']
    for h in ['0.5','0.125']:
        prefix=f'../2026-09-10-h{h}'
        lines += [f'### h＝{h}','',f'[完整兩階段報告]({prefix}/report.md)｜[設定]({prefix}/spec.md)｜[完整均勻誤差表]({prefix}/uniform_interval_stats.csv)｜[全層合併表]({prefix}/pooled_interval_stats.csv)','',
                  f'![h={h} 四階導數]({prefix}/figures/gelu_abs_fourth_derivative_h{h}.png)','',
                  f'![h={h} 均勻區間誤差]({prefix}/figures/uniform_interval_mae_h{h}.png)','']
    lines+=['## 驗證與重跑','',
            '全部區間通過 80/160 位精度、細分積分、端點條件、鏡像一致性檢查。另用原始函數的反導函數逐格獨立核對，兩個新 h 的相對差均小於 10⁻⁹⁰。h＝0.5 有兩格的有符號誤差在格內變號，已分段後取絕對值積分，沒有讓正負誤差抵消。',
            '實際輸入計算使用 GMP（高精度數值工具,以更多有效位數計算）384 位元，對每個有資料區間最多 10 個固定真實輸入用 80/160 位原公式核對；全部輸入逐格計數、誤差直接加總與分組加總、合併加權、空格缺值及 212 組相關分析均通過。',
            'h＝0.125 首次第二階段在係數讀取時中止，尚未產生誤差批次；修正係數讀取及最後核對迴圈的格數設定後，重新執行並通過全部檢查。','',
            '程式位於 `src/experiments/gelu_curvature_hermite_mae/step_sweep*.py`。各次 `source/` 保留實際使用的程式，`manifest.json` 與各檢查檔記錄設定和指紋；`raw/` 連向既有原始輸入，保留來源目錄即可重現。','',
            '```sh',
            '../.venv/bin/python src/experiments/gelu_curvature_hermite_mae/step_sweep.py --h 0.5 --stage uniform',
            '../.venv/bin/python src/experiments/gelu_curvature_hermite_mae/step_sweep.py --h 0.5 --stage empirical',
            '../.venv/bin/python src/experiments/gelu_curvature_hermite_mae/step_sweep_figures.py results/gelu_uniform_hermite_mae/2026-09-10-h0.5',
            '# h＝0.125 時將上述 0.5 替換為 0.125',
            '../.venv/bin/python src/experiments/gelu_curvature_hermite_mae/step_sweep_report.py','```','']
    (out/'report.md').write_text('\n'.join(lines))
    print(json.dumps(summaries,ensure_ascii=False,indent=2))
    print(out/'report.md')


if __name__=='__main__':main()
