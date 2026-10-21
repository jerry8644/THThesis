"""Reaggregate saved B0 gradients x (B1-B0), verify probes, compare with B1.

This is a retrospective check of an existing experiment, not a blind forecast.
No original experiment or overview is modified.
"""
import argparse
import csv
import hashlib
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / 'output/gelu-section-error-diagnosis-2026-10-06'


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def close(a, b, tolerance=1e-11):
    assert math.isclose(a, b, rel_tol=tolerance, abs_tol=tolerance), (a, b)


def probe_gradients(rows):
    # Independently rerun two paragraphs using the original analytic B0
    # Hermite derivative and native B1 output on the same B0 inputs.
    sys.path.insert(0, str(SOURCE))
    import torch
    from all_groups_runtime import Runtime
    from all_groups_nll_sensitivity import Capture
    rt = Runtime()
    acts = [Capture(rt.direct('B0')) for _ in range(12)]
    for block, act in zip(rt.model.transformer.h, acts):
        block.mlp.act = act
    hook = rt.model.transformer.wte.register_forward_hook(
        lambda module, inputs, output: output.detach().requires_grad_(True))
    alternative = rt.native('B1')
    cells = rt.changed_cells('B0', 'B1')
    operators = {}
    for a, b in cells:
        import numpy as np
        lo = int(np.searchsorted(alternative.nodes, a))
        hi = int(np.searchsorted(alternative.nodes, b))
        operators[a, b] = type(alternative)(
            alternative.nodes[lo:hi+1], alternative.values[lo:hi+1],
            alternative.slopes[2*lo:2*hi], alternative.lib)
    saved = {r['sample']: r for r in rows}
    checks = []
    try:
        for sample in [0, 100]:
            tokens = torch.tensor([rt.ids[sample]])
            logits = rt.model(input_ids=tokens, attention_mask=torch.ones_like(tokens),
                              use_cache=False).logits
            loss = torch.nn.functional.cross_entropy(
                logits[:, :-1].reshape(-1, logits.shape[-1]), tokens[:, 1:].reshape(-1))
            close(loss.item(), rt.results['B0']['samples'][sample]['nll'], 5e-5)
            grads = torch.autograd.grad(loss * int(rt.weights[sample]), [a.y for a in acts])
            terms = []
            with torch.no_grad():
                for act, grad in zip(acts, grads):
                    assert torch.count_nonzero(grad[:, -1]).item() == 0
                    z, old = act.x.detach(), act.y.detach()
                    for a, b in cells:
                        mask = (z >= a) & (z < b)
                        if b == 64:
                            mask |= z == 64
                        delta = operators[a, b](z[mask]) - old[mask]
                        terms.append(float((grad[mask].double() * delta.double()).sum()))
            predicted = math.fsum(terms)
            expected = saved[sample]['predicted_sum_nll_change']
            close(predicted, expected, 1e-8)
            checks.append(dict(sample=sample, recomputed_sum=predicted,
                               saved_sum=expected, absolute_difference=abs(predicted-expected),
                               passed=True))
    finally:
        hook.remove()
    return checks


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    out = args.output.resolve()
    assert not out.exists(), 'Use a new output directory; existing results are preserved.'
    plan_path = SOURCE / 'all_groups_nll_plan_B0.json'
    edge_path = SOURCE / 'all_groups_nll_B0_B1.json'
    plan, edge = read(plan_path), read(edge_path)
    rows, summary = edge['paragraphs'], edge['summary']
    assert summary['before'] == 'B0' and summary['after'] == 'B1'
    assert plan['all_paragraphs'] and plan['limit'] is None
    sources = {k: Path(plan['sources'][k]['path']) for k in ['erf', 'B0', 'B1']}
    for name, path in sources.items():
        assert sha(path) == plan['sources'][name]['sha256'], name
    results = {k: read(p) for k, p in sources.items()}
    assert read(sources['B1'].with_name('audit_validation.json'))['passed']
    ids_path = sources['erf'].with_name('token_ids.json')
    assert sha(ids_path) == plan['token_ids_sha256']
    ids = read(ids_path)
    assert len(ids) == 2185
    expected_samples = [i for i, tokens in enumerate(ids) if len(tokens) > 1]
    assert [r['sample'] for r in rows] == expected_samples
    assert all(r['scored_positions'] == len(ids[r['sample']])-1 for r in rows)
    n = sum(r['scored_positions'] for r in rows)
    assert n == 113711 == summary['scored_positions']
    # Prediction consumes only B0 PPL and saved parent-gradient products.
    total = math.fsum(r['predicted_sum_nll_change'] for r in rows)
    delta = total/n
    close(delta, summary['first_order_delta_mean_nll'])
    close(delta, math.fsum(summary['layer_first_order_nll_contributions']))
    close(delta, math.fsum(r['population_first_order_nll_contribution']
                           for r in summary['region_sensitivity'].values()))
    b0, baseline = results['B0']['ppl'], results['erf']['ppl']
    predicted = b0 * math.exp(delta)
    close(predicted, summary['linearized_child_ppl'])
    # Actual B1 results are introduced only in the following validation.
    actual = results['B1']['ppl']
    close(actual, summary['actual_child_ppl'])
    for name, result in results.items():
        assert sum(r['scored_tokens'] for r in result['samples']) == n
        close(math.exp(math.fsum(r['nll']*r['scored_tokens']
                                for r in result['samples'] if r['scored_tokens'])/n), result['ppl'])
    actual_delta = math.log(actual/b0)
    close(actual_delta, summary['actual_delta_mean_nll'])
    close(actual_delta, math.fsum(r['actual_sum_nll_change'] for r in rows)/n)
    probes = probe_gradients(rows)
    relative = lambda ppl: 100*(ppl/baseline-1)
    r0, rp, ra = map(relative, [b0, predicted, actual])
    comparison = dict(
        baseline_erf_ppl=baseline, b0_ppl=b0, predicted_b1_ppl=predicted,
        actual_b1_ppl=actual, b0_relative_ppl_pct=r0,
        predicted_b1_relative_ppl_pct=rp, actual_b1_relative_ppl_pct=ra,
        predicted_change_in_total_nll=total, scored_positions=n,
        predicted_change_in_mean_nll=delta, actual_change_in_mean_nll=actual_delta,
        absolute_ppl_prediction_error=abs(predicted-actual),
        absolute_relative_ppl_prediction_error_percentage_points=abs(rp-ra),
        ppl_prediction_error_relative_to_actual_pct=100*abs(predicted/actual-1),
        predicted_b0_to_b1_ppl_change=predicted-b0,
        actual_b0_to_b1_ppl_change=actual-b0,
        ppl_change_captured_pct=100*(predicted-b0)/(actual-b0),
        ppl_increase_direction_matches=(predicted>b0)==(actual>b0),
        closer_to_erf_predicted=abs(rp)<abs(r0),
        closer_to_erf_actual=abs(ra)<abs(r0),
        baseline_side_matches=(rp>0)==(ra>0))
    receipt = dict(
        status='complete', date='2026-10-13',
        method='sum B0 sum-NLL output gradient * (B1(x_B0)-B0(x_B0)); PPL_B0*exp(sum/N)',
        evaluation='retrospective validation; B1 was already measured; no fitting to actual B1',
        computation='reaggregate existing full-population products; independently recompute two gradient probes',
        correction_direction='B1 minus B0 at the same B0 paragraph/layer/position/channel input',
        full_paragraphs=len(ids), scored_paragraphs=len(rows),
        unscored_single_token_paragraphs=len(ids)-len(rows),
        comparison=comparison,
        validation=dict(passed=True, source_hashes_match=True, all_scored_samples_covered=True,
                        sample_layer_region_sums_match=True, saved_ppls_recomputed=True,
                        b1_existing_audit_passed=True, fresh_gradient_probes=probes),
        source_hashes={str(p):sha(p) for p in [plan_path, edge_path, ids_path, *sources.values(),
            SOURCE/'all_groups_nll_sensitivity.py', SOURCE/'all_groups_runtime.py',
            ROOT/'scripts/gelu_refine/audit.py', Path(__file__)]})
    out.mkdir(parents=True)
    (out/'comparison.json').write_text(json.dumps(receipt, ensure_ascii=False, indent=2)+'\n')
    with (out/'comparison.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['版本', 'PPL', '相對 erf PPL 變化 (%)', '距離 0 (%)'])
        for label, ppl, r in [('erf baseline', baseline, 0.), ('B0 實測', b0, r0),
                               ('B1 預測', predicted, rp), ('B1 實測', actual, ra)]:
            writer.writerow([label, f'{ppl:.10f}', f'{r:+.10f}', f'{abs(r):.10f}'])
    report = f'''B0 → B1：B0 梯度 × B1−B0 GELU 修正量，PPL 預測驗證

目標：相對同一 erf GELU baseline 的 PPL 變化，絕對值越接近 0 越好。
算法：同一 B0 輸入的梯度與 B1−B0 修正量逐項相乘，再加總。
梯度目標：全部下一個位置的總扣分；不是最後首選或單一 logit。
預測：PPL_B1 = PPL_B0 × exp(乘積總和 / 113711)。
資料：2185 段；2179 段有計分位置，6 段單一輸入無 PPL 貢獻。
全量乘積沿用既有保存資料，本次重新加總；另外重新計算第0、100段梯度，核對通過。
本次是既有 B1 的事後驗證，沒有使用實測 B1 調整預測公式。

erf baseline PPL：{baseline:.8f}
B0 實測：PPL={b0:.8f}；相對 erf={r0:+.6f}%；距離0={abs(r0):.6f}%
B1 預測：PPL={predicted:.8f}；相對 erf={rp:+.6f}%；距離0={abs(rp):.6f}%
B1 實測：PPL={actual:.8f}；相對 erf={ra:+.6f}%；距離0={abs(ra):.6f}%

乘積總和：{total:+.12f}
預測平均扣分變化：{delta:+.12f}
實測平均扣分變化：{actual_delta:+.12f}
PPL 絕對預測誤差：{abs(predicted-actual):.8f}
相對 PPL 的預測誤差：{abs(rp-ra):.6f} 個百分點
預測 PPL 增加量：{predicted-b0:+.8f}
實測 PPL 增加量：{actual-b0:+.8f}
只預測到實際 PPL 增加量的 {comparison['ppl_change_captured_pct']:.2f}%。

判斷：預測與實測都認為 B1 比 B0 更接近 erf，值得做的方向判對。
限制：幅度明顯低估；預測仍低於 erf，實測已略高於 erf。
因此這個案例支持方向篩選，不能認定它能精準預測 PPL 或普遍可靠。
剩餘差值不能只歸因於某一層或某一種機制。

已做：完成重新加總、PPL 換算、來源與兩段梯度核對。
是否成功：方向判斷成功，數值預測不夠準。
你的下一步：以同一公式驗證更多修改，再評估是否適合當實驗篩選依據。
'''
    (out/'comparison.txt').write_text(report)
    print(json.dumps(comparison, ensure_ascii=False, indent=2), flush=True)
    print(f'VALIDATION PASSED: {out}', flush=True)


if __name__ == '__main__':
    main()
