"""Independently aggregate saved per-position diagnostic metrics and report them."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def scientific(value):
    if not value:
        return '0'
    exponent = math.floor(math.log10(abs(value)))
    return f'{value / 10**exponent:.6f} × 10^{exponent}'


def main():
    p = argparse.ArgumentParser()
    p.add_argument('directory', type=Path)
    out = p.parse_args().directory.resolve()
    plan = json.loads((out/'plan.json').read_text())
    assert sha(out/'plan.json') == (out/'plan.sha256').read_text().strip()
    old_hashes = json.loads((out/'artifact_hashes.json').read_text())
    for name, digest in old_hashes.items():
        assert sha(out/name) == digest, name
    validation = json.loads((out/'validation.json').read_text())
    assert validation['passed'] and validation['baseline_self_distance_zero']
    summary = json.loads((out/'summary.json').read_text())
    with (out/'paragraph_metrics.csv').open() as f:
        rows = list(csv.DictReader(f))
    comparisons = {}
    for split, spec in plan['datasets'].items():
        sm = summary[split]
        values = {}
        for name in plan['cases']:
            arrays = [np.load(out/split/f'{i:04}_{name}_token_metrics.npz') for i in spec['indices']]
            values[name] = np.concatenate([a['tv'] for a in arrays])
            assert len(values[name]) == sm['scored_positions']
            for field, key in [('mean_tv', 'tv'), ('mean_kl', 'kl'),
                               ('mean_logit_rmse', 'logit_rmse'),
                               ('mean_centered_logit_rmse', 'centered_logit_rmse')]:
                actual = np.concatenate([a[key] for a in arrays]).mean()
                assert abs(actual-sm['cases'][name][field]) < 1e-14
            assert sum(int(a['top1_match'].sum()) for a in arrays) == sm['cases'][name]['top1_matches']
            per = [r for r in rows if r['split'] == split and r['case'] == name]
            assert len(per) == sm['paragraphs']
            for field, expected in [('candidate_nll', sm['cases'][name]['ppl']), ('baseline_nll', sm['baseline_ppl'])]:
                loss = math.fsum(float(r[field])*int(r['count']) for r in per)/sm['scored_positions']
                assert math.exp(loss) == expected
            absolute_sum = 0.
            elements = 0
            for i in spec['indices']:
                local = json.loads((out/split/f'{i:04}_local_errors.json').read_text())[name]
                absolute_sum += sum(local['abs_sum'])
                elements += 12*local['elements_per_layer']
            assert abs(absolute_sum/elements-sm['cases'][name]['same_input_gelu_mae']) < 1e-15
            # Probe probability distances computed again in NumPy, from saved logits.
            probe = np.load(out/split/f'probe_{name}.npz')
            a = probe['exact_logits'].astype(float); b = probe['candidate_logits'].astype(float)
            pa = np.exp(a-a.max()); pa /= pa.sum()
            pb = np.exp(b-b.max()); pb /= pb.sum()
            assert abs(.5*np.abs(pa-pb).sum()-values[name][0]) < 1e-12
        comparisons[split] = {}
        for name in ['F1','F2','F6','U2']:
            x, u = sm['cases'][name], sm['cases']['U1']
            by_case = {int(r['sample']): r for r in rows if r['split'] == split and r['case'] == name}
            by_base = {int(r['sample']): r for r in rows if r['split'] == split and r['case'] == 'U1'}
            comparisons[split][name] = dict(
                local_error_pct_of_U1=100*x['same_input_gelu_mae']/u['same_input_gelu_mae'],
                output_tv_pct_of_U1=100*x['mean_tv']/u['mean_tv'],
                tokens_worse_than_U1=int(np.sum(values[name]>values['U1'])),
                paragraphs_worse_than_U1=sum(float(by_case[i]['mean_tv'])>float(by_base[i]['mean_tv']) for i in spec['indices']),
                paragraphs_local_mae_better_than_U1=sum(float(by_case[i]['local_gelu_mae'])<float(by_base[i]['local_gelu_mae']) for i in spec['indices']))
    save(out/'paired_comparison.json', comparisons)
    lines = [
        '# 均勻與頻率拆細：還原原 model 的小規模檢查', '',
        '日期：2026-11-02。這是既有配置的診斷重測，沒有新增或調整格點。', '',
        '**結果：這次整體平均沒有支持「較粗的均勻 U1 反而還原得更好」。頻率拆細第1、2、6步在兩批文字都降低 GELU 平均誤差與最後輸出機率差距；但個別預測位置仍可能變差。**', '',
        '## 固定方式', '',
        '- 精確對照為本專案的 erf GELU GPT-2，不是原設定 gelu_new。權重、輸入文字與全部12層均相同。',
        '- 既有 WikiText-2 test、validation 各固定32段，從全部長度大於1的段落等距選取，不依分數挑選。各段最多64個 token（文字片段,模型讀取文字的單位）。',
        '- test 有1699個預測位置，validation 有1715個，共3414個；各段最後沒有實際下一字的位置不納入本次距離平均。',
        '- 兩批資料先前都用於研究，不稱為整個研究從未看過的新資料。計畫、來源指紋與樣本清單在推論前固定；沒有依結果調格點。',
        '- 沿用 float32（單精度,模型儲存與計算數值的精度）模型、float64（雙精度,近似內部使用較細的數值精度）Hermite 運算、一次一段、4個執行緒。機率及距離用雙精度計算。', '',
        '## 配置', '',
        'F1/F2/F6 只是本報告別名，不是新增的正式實驗 ID。它們是既有 U1 頻率固定排名的第1、2、6步；排名原始來源並非本次重新統計。', '',
        '| 方案 | 配置 | [-4,2]格數 | 完整[-64,64]格數 |',
        '|---|---|---:|---:|',
        '| U1 | 完整範圍均勻，格寬1 | 6 | 128 |',
        '| F1 | U1只將[-1,0]拆成0.5 | 7 | 129 |',
        '| F2 | U1將[-2,0]拆成0.5 | 8 | 130 |',
        '| F6 | U1將[-4,2]拆成0.5，其餘仍1 | 12 | 134 |',
        '| U2 | 完整範圍均勻，格寬0.5 | 12 | 256 |', '',
        '**這不是相同格數的均勻／不均勻競賽。** F1/F2/F6 是在 U1 上增加格數；本次檢查這些選擇性提高精度是否實際讓輸出更遠。F6在[-4,2]內均勻，但完整範圍不均勻。', '',
        '## 指標定義', '',
        '1. GELU平均絕對誤差：先跑精確 model，保存每層實際輸入；所有方案在這一模一樣的輸入上計算誤差，再對全部計分位置、3072通道與12層取平均。這是使用次數加權的實際輸入誤差，不是正式圖上均勻連續輸入的積分平均，也不是把各方案不同路徑的輸入混在一起比較。',
        '2. 主要輸出差距 TV（總變差距離,把整組預測機率的差異合成一個非負距離）=每個位置的 `0.5 × sum(abs(精確機率-近似機率))`，再平均；包含全部50257個詞彙，越小越接近。',
        '3. 輔助保存 KL（相對熵,另一種比較兩組機率的距離）、logits（機率轉換前的分數）、扣除共同平移後分數的差距、每個計分位置的首選預測是否相同，以及 PPL。主要判斷不用PPL總分差代替輸出距離。', '',
        '## 平均結果（各批自己的U1設為100，越小越好）', '',
        '| 方案 | test GELU誤差 | test機率差距 | validation GELU誤差 | validation機率差距 |',
        '|---|---:|---:|---:|---:|',
        '| U1 | 100.00 | 100.00 | 100.00 | 100.00 |',
    ]
    for name in ['F1','F2','F6','U2']:
        a,b = comparisons['test'][name], comparisons['validation'][name]
        lines.append(f'| {name} | {a["local_error_pct_of_U1"]:.2f} | {a["output_tv_pct_of_U1"]:.2f} | {b["local_error_pct_of_U1"]:.2f} | {b["output_tv_pct_of_U1"]:.2f} |')
    lines += ['', 'F6與U2的輸出差距非常接近，兩批的TV先後順序不同，不能依這個極小差別宣稱誰穩定較好。F6在主要區域已有與U2相同格點，而範圍外較粗；本次也未測實際速度。', '',
              '## 原始尺度', '', '| 資料 | 方案 | GELU平均絕對誤差 | 平均TV | 首選相同／位置數 | 相對PPL |', '|---|---|---:|---:|---:|---:|']
    for split, sm in summary.items():
        for name,x in sm['cases'].items():
            lines.append(f'| {split} | {name} | {scientific(x["same_input_gelu_mae"])} | {scientific(x["mean_tv"])} | {x["top1_matches"]}/{sm["scored_positions"]} | {x["relative_ppl_pct"]:+.9f}% |')
    lines += ['', '## 個別位置與PPL的提醒', '',
              '| 相對U1 | test變差位置 | validation變差位置 | 兩批變差段落數 |', '|---|---:|---:|---:|']
    for name in ['F1','F2','F6']:
        a,b=comparisons['test'][name],comparisons['validation'][name]
        lines.append(f'| {name} | {a["tokens_worse_than_U1"]}/1699 | {b["tokens_worse_than_U1"]}/1715 | {a["paragraphs_worse_than_U1"]+b["paragraphs_worse_than_U1"]}/64 |')
    lines += ['',
              'F1共有265/3414個位置的機率距離變大（約7.76%），但每一段的平均都變小。這說明平均改善不等於每次都改善；本次沒有保存逐位置GELU誤差，因此不宣稱這265個位置各自的局部GELU誤差也都變小。', '',
              'F1在兩批的PPL都比U1更遠離精確對照，然而其輸出機率、KL、原始與扣除平移後分數的平均差距全部變小。validation的U1相對PPL僅+0.000106128%，F1為−0.144104347%；只用這兩個總分會誤判還原優劣。', '',
              '## 可以與不能下的結論', '',
              '- 可以說：這些既有方案與這64段中，按頻率提高局部精度有助於平均還原；沒有看到U1因為全域均勻就保有較好的平均還原。',
              '- 可以說：個別位置確實仍可能由U1更接近；平均誤差與總分不能保證每個位置。',
              '- 不能說：所有不均勻方案都較好、所有模型與資料都成立、相同格數下頻率策略必勝、或局部誤差與輸出距離必然單調。',
              '- 要比較格數配置策略本身，需另做相同起點、相同修改範圍、相同區域格數與相同區域外設定的受控對照。', '',
              '## 核對與檔案', '',
              '既有係數及分數指紋、五組獨立高精度公式檢查通過；test全部重測的逐段損失與最後首選精確重現原紀錄；validation精確對照與U2也精確重現。每批首段的五個方案重跑輸出逐位相同；從保存的分數獨立重算機率距離，並由逐位置檔案重新彙整所有平均，均通過。', '',
              'plan.json／plan.sha256：跑前固定條件。summary.json：全部指標。paired_comparison.json：相對U1的變化。paragraph_metrics.csv：逐段結果。test/、validation/：逐位置機率距離、逐層誤差與原始分數抽查。', '',
              '本輪只診斷既有設定，不建立新格點，不把32段分數寫入2185段正式總覽，不新增重複面板；兩份正式PDF及原始資料保持原樣。', '',
              '重現：`.venv/bin/python scripts/gelu_refine/check_output_fidelity.py output/NEW_FIDELITY_CHECK`，再執行 `.venv/bin/python scripts/gelu_refine/report_output_fidelity.py output/NEW_FIDELITY_CHECK`。', '',
              '已做／完成既有五方案的成對診斷與核對。', '是否成功／全部檢查通過；結論限本次固定的小樣本。', '你的下一步／把逐位置輸出差距列為還原效果的主要指標。', '']
    (out/'RESULTS.md').write_text('\n'.join(lines))
    save(out/'aggregation_validation.json', dict(passed=True, all_original_artifact_hashes_verified=True,
         all_token_metrics_reaggregated=True, all_local_errors_reaggregated=True,
         saved_logits_probability_probes_rechecked=True, all_subset_ppl_recomputed=True))
    save(out/'report_artifact_hashes.json', {name: sha(out/name) for name in
         ['RESULTS.md','paired_comparison.json','aggregation_validation.json']})
    print('REPORT VERIFIED', out/'RESULTS.md')


if __name__ == '__main__':
    main()
