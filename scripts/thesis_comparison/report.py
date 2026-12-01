"""Assemble verified measurements; preserve all candidates and original files."""
import argparse,csv,hashlib,json,shutil
from pathlib import Path
from numerics import S,C,O,save

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def main(out):
    rows=[]
    for name in ['gelu_metrics.json','exp_metrics.json','hermite_tails_metrics.json','wide_metrics.json']:
        rows.extend(json.loads((out/name).read_text()))
    by={(r['kind'],r['method'],r['interval']):r for r in rows}
    audits=[]
    for name in ['numerical_audit.json','fit_audit.json','hermite_tails_numerical_audit.json','hermite_tails_fit_audit.json','wide_numerical_audit.json','wide_fit_audit.json']:
        a=json.loads((out/name).read_text());assert a['all_passed'];audits.append(name)
        if 'numerical' in name:
            for c in a['cases']:assert sha(out/(c['id']+'.json'))==c['case_sha256']
    proofs=[]
    for name in ['proofs','proofs_hermite_tails','proofs_wide']:
        completion=json.loads((out/name/'completion.json').read_text());assert completion['all_passed']
        for c in completion['cases']:
            p=out/name/c['id'];v=json.loads((p/'verification.json').read_text());ind=json.loads((p/'independent_verification.json').read_text())
            assert v['passed'] and ind['passed'] and not ind['loaded_witness']
            assert sha(out/name/(c['id']+'.json'))==c['case_sha256']
            proofs.append(v)
    assert len(rows)==32 and len(proofs)==16
    capture=json.loads((out/'ranges/ranges.json').read_text());assert capture['all_baseline_losses_and_top1_matched']
    comparisons=[]
    pairs=[('scenario1','H_uniform','HR_uniform'),('scenario2_no_remez','H_uniform','H_tails'),
           ('scenario2_with_remez','H_uniform','HR_tails'),('remez_with_same_merged_tails','H_tails','HR_tails')]
    for kind in ['gelu','exp']:
        for h in [1.,.5,.25,2.,4.]:
            for scenario,baseline,target in pairs:
                if (kind,baseline,h) not in by or (kind,target,h) not in by:continue
                a,b=by[kind,baseline,h],by[kind,target,h]
                comparisons.append(dict(function=kind,interval=h,comparison=scenario,baseline=baseline,candidate=target,
                    baseline_rows=a['table_rows'],candidate_rows=b['table_rows'],row_reduction_percent=100*(1-b['table_rows']/a['table_rows']),
                    baseline_mae=a['mean_absolute_error'],candidate_mae=b['mean_absolute_error'],
                    mae_reduction_percent=100*(1-b['mean_absolute_error']/a['mean_absolute_error']),
                    error_improvement_factor=a['mean_absolute_error']/b['mean_absolute_error'],
                    candidate_error_over_baseline=b['mean_absolute_error']/a['mean_absolute_error']))
    with (out/'comparison.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(comparisons[0]));writer.writeheader();writer.writerows(comparisons)
    save(out/'comparison_summary.json',dict(all_passed=True,measurements=rows,comparisons=comparisons,
        input_scale=S,coefficient_scale=C,output_scale=O,proofs=proofs,range_capture=capture))
    lines=['# 固定倍率的 GELU／exp 兩場景比較','',
        '本輪是 YC-style Hermite 與 THThesis 的共同四係數控制實作；不是原 YCRepo 編碼的逐位重跑。',
        'YCRepo 原表保存端點值／斜率，原簡化整數式要求係數倍率隨格寬改變。本輪依使用者要求固定倍率，兩邊統一改成 t=(x-a)/(b-a) 的四個三次式係數，避免把編碼差異混入同分割的 Remez 比較。',
        '倍率取自 YCRepo canonical_experiments/hermite_erf_budget512_full_layer/config.windows.json：輸入 2048、係數 262144、輸出 2048；所有函數、方法及 interval 共用。這不代表逐位重現原表的端點／斜率量化結果。','',
        '## 範圍與指標','',
        '- GELU 完整 [-64,64]，中央 [-4,4]；合併時左右尾區各一格。',
        f"- exp 實測完整 [{capture['global_ranges']['exp']['min']},0]，中央 [-8,0]；合併時左尾一格。來自全部 2,185 段、12 層未遮罩且減去每列最大值的注意力分數。",
        '- exp 表格左端只向外補到最近輸入刻度；均勻格從 0 向左切，最左不足一格保留短格。兩個方法平均誤差都只積分相同的原始實測範圍，沒有把外補部分混入平均。',
        '- 平均絕對誤差 = 完整範圍內 |實際整數輸出/2048 − 精確函數| 的積分／範圍長度。尾區、輸入最近偶數取整、端點直接回傳與最後向下取整全部納入；不是實際輸入頻率加權，也不是 PPL。',
        '- 表格每格一列。列數不等於資料 bytes、證明電路總列數或記憶體。沒有以 GELU 與 exp 的不同範圍平均誤差任意相加。',
        '- exp 若取整後多項式有負值，所有方法採同一規則：只上移常數項至整格非負，再計算實際誤差。H_tails 沒有使用 Remez，但保留這項 softmax 必要的非負修正；各列修正量均保存。','',
        '## 主結果：已包含取整的平均絕對誤差','',
        'H = Hermite only；HR = Hermite＋三次 Remez。以下誤差顯示值全部乘 10^-6，完整精度見 JSON／CSV。空白表示沒有測試，不以其他 interval 代替。','']
    for kind in ['gelu','exp']:
        lines.extend([f'### {kind}','', '| interval | 均勻列數 | 合併列數 | 均勻 H | 均勻 HR | 合併 H | 合併 HR |','|---:|---:|---:|---:|---:|---:|---:|'])
        for h in [1.,.5,.25,2.,4.]:
            base=by[kind,'H_uniform',h];merged=by[kind,'HR_tails',h]
            vals=[f"{by[kind,m,h]['mean_absolute_error']*1e6:.6f}" if (kind,m,h) in by else '—' for m in ['H_uniform','HR_uniform','H_tails','HR_tails']]
            lines.append(f"| {h:g} | {base['table_rows']} | {merged['table_rows']} | "+' | '.join(vals)+' |')
        lines.append('')
    lines.extend(['## 同 interval 的列數／誤差變化','',
        '平均誤差減少為正代表改善，為負代表變差。改善倍數小於 1 也是變差。','',
        '| 函數 | interval | 比較 | 列數減少 % | 平均誤差減少 % | 誤差改善倍數 |','|---|---:|---|---:|---:|---:|'])
    for c in comparisons:
        lines.append(f"| {c['function']} | {c['interval']:g} | {c['baseline']} → {c['candidate']} | {c['row_reduction_percent']:.6f} | {c['mae_reduction_percent']:.6f} | {c['error_improvement_factor']:.6f} |")
    lines.extend(['','## GELU 與 exp 同一電路','',
        '16 組設定均產生真正的聯合證明，每份包含同一批 192 個 GELU 與 192 個 exp 整數輸入；分別由另一程序只讀公開資料、參數與驗證金鑰完成驗證。另以真正電路檢查器核對每一格邊界與相鄰刻度。',
        '電路檢查函數種類、區間、整列係數、端點分支、整數多項式、商餘數範圍、exp 非負及公開輸入輸出。錯誤函數／係數／輸出／範圍刻度、非整數刻度、損壞證明、錯誤公開資料與被替換的表格金鑰都拒絕。',
        '證明從公開整數函數輸入開始；沒有證明輸入來自 GPT-2，沒有涵蓋遮罩、找最大值、分數相減或 softmax 最後除法，不能稱完整 softmax 或整個模型證明。沒有測近似模型 PPL，也沒有證明成本優勢的量測設計。','',
        '## 範圍檢查與係數表分開','',
        '固定輸入倍率 2048。一格寬 h 的整數距離為 w=2048h，電路實際限制 0≤X−A≤w；端點單獨分支，內部必須 1≤X−A≤w−1。',
        '| interval | 一格整數距離 w | 含左右端點的可表示刻度數 |','|---:|---:|---:|'])
    for h in [1,.5,.25,2,4]:lines.append(f'| {h:g} | {int(S*h)} | {int(S*h)+1} |')
    lines.extend(['',
        '實作採 byte（位元組，每個值介於 0 到 255）拆解與非負補數檢查，所以共用 256 列範圍表即可證明不同 w；不需要把每個合法整數全列成一張大表。這個 256 與係數表列數無關。尾區用自己的真實寬度，沒有沿用中央 h 的上限。',
        '聯合係數表包含 GELU 與 exp 各自的列，另加一個停用列；256 列範圍表另列。兩張表在不同欄位中可共用行位置，不能把列數相加當作實際電路行數。','',
        '## 核對與限制','',
        '- 32 個函數配置的全部輸入刻度，以另一份 Python 任意精度整數式重算，和 C++ 全部逐值一致。',
        '- 平均誤差在每個輸入取整小區間分開處理，再切開函數極值與誤差零點；4 點與 8 點積分交叉核對，另有全域 Taylor 誤差界檢查與 70 位直接積分抽查。',
        '- 非微小尾段的 Hermite 端點值／斜率、Remez 五個交錯極值與最大誤差由另一套導數找根流程核對。|x|≥12 的 GELU 微小殘差以 <1e-28 界記錄，取整係數不受影響，不冒稱這些格執行了 Remez 收斂。',
        '- ideal_before_quantization_mae 是額外診斷，未含輸入／係數／輸出取整，也未含 exp 非負修正；不可代替主結果。',
        '- 範圍收集使用已知 WikiText-2 test，全部 2,185 段原模型 loss 與最後預測逐位重現。沒有新增獨立資料泛化驗證。',
        '- 本輪只有固定設定比較，沒有找最佳邊界或最佳 interval，不宣稱全域最佳或實際加速。既有 GELU／SiLU 模型總覽與原始數據未修改。',
        '- 初始 1／0.5／0.25 的結果保留；純 Hermite 尾區組及 interval 2／4 各有獨立追加計畫。wide_metadata_amendment.json 記錄補正繼承的 interval 標籤，係數、節點、輸出及誤差完全未改。','',
        '## 檔案','',
        '- comparison.csv：所有比較與完整精度比例。',
        '- comparison_summary.json：32 組數據、16 份證明與來源範圍。',
        '- *_outputs.npy：每個整數輸入刻度的完整輸出。',
        '- *_audit.json：獨立數值與係數核對。',
        '- proofs*/：各組聯合證明、公開輸入輸出、驗證金鑰及獨立驗證紀錄。',
        '- source_initial／source_final：初始與最後使用的程式；README.txt 提供重現順序。'])
    (out/'RESULTS.md').write_text('\n'.join(lines)+'\n')
    source=out/'source_final';source.mkdir(exist_ok=True)
    for p in HERE.iterdir():
        if p.is_file():shutil.copy2(p,source/p.name)
    shutil.copy2(ROOT/'scripts/gelu_proof_bench/src/bin/joint_function_check.rs',source/'joint_function_check.rs')
    original=ROOT/'YCThesisRepo-macos/reference/zk-gelu-research-hermiteLUT-main/canonical_experiments/hermite_erf_budget512_full_layer/config.windows.json'
    shutil.copy2(original,out/'yc_original_scale_config.json')
    save(out/'completion_evidence.json',dict(all_passed=True,function_configurations=len(rows),joint_proofs=len(proofs),
        integer_points_checked=sum(r['integer_inputs_enumerated'] for r in rows),audit_files=audits,
        original_yc_config_sha256=sha(original),joint_rust_source_sha256=sha(source/'joint_function_check.rs'),
        reports={n:sha(out/n) for n in ['RESULTS.md','comparison.csv','comparison_summary.json']},
        scope='fixed-scale controlled GELU/exp function comparison; sampled joint function proofs; not full model or full softmax'))
    print(f'Complete: {len(rows)} function configurations, {len(proofs)} joint proofs')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('output',type=Path);main(p.parse_args().output)
