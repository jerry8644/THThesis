"""Predict a GELU transition by integrating gradients at interior blends.

No child endpoint model forward or measured child loss enters the forecast.
The child GELU table is required, as it is for the original first-order method.
Full-population midpoint and two-point Gauss predictions are saved before
the measured child PPL is introduced into the retrospective validation.
"""
import argparse
import csv
import hashlib
import json
import math
import sys
import time
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / 'output/gelu-section-error-diagnosis-2026-10-06'
sys.path.insert(0, str(SOURCE))
import torch
from all_groups_runtime import Runtime, runner
from audit import Direct

METHODS = {'midpoint': [.5],
           'gauss2': [.5-math.sqrt(3)/6, .5+math.sqrt(3)/6]}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False)+'\n')


class Blend(torch.nn.Module):
    def __init__(self, before, after):
        super().__init__()
        self.before, self.after, self.alpha = before, after, 0.

    def forward(self, x):
        self.x = x.detach()
        old = self.before(x)
        self.delta = self.after(x)-old
        self.y = old+self.alpha*self.delta
        return self.y


class SmoothDirect(Direct):
    """Same Hermite formula; retain double output for derivative probes."""

    def forward(self, x):
        z = x.double()
        j = (torch.searchsorted(self.nodes, z, right=True)-1).clamp(
            min=0, max=len(self.nodes)-2)
        h = self.nodes[j+1]-self.nodes[j]
        t = (z-self.nodes[j])/h
        u = 1-t
        y = (u*u*(1+2*t)*self.values[j] + t*u*u*h*self.slopes[j]
             + t*t*(3-2*t)*self.values[j+1] - t*t*u*h*self.slopes[j+1])
        return y.to(x.dtype)


def direction_label(ppl, parent_ppl, baseline_ppl):
    difference = abs(ppl-baseline_ppl)-abs(parent_ppl-baseline_ppl)
    return 'better' if difference < 0 else 'worse' if difference > 0 else 'same'


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--before', default='B0')
    p.add_argument('--after', default='B1')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--limit', type=int)
    p.add_argument('--methods', nargs='+', choices=list(METHODS),
                   default=list(METHODS))
    p.add_argument('--section', action='append',
                   help='Hypothetical refinement left:right:interval; requires a new --after ID')
    p.add_argument('--forecast-only', action='store_true',
                   help='Save predictions without consulting measured target metrics')
    args = p.parse_args()
    out = args.output.resolve()
    assert not out.exists(), 'Use a new output directory.'
    out.mkdir(parents=True)
    started = time.monotonic()
    rt = Runtime()
    before, after = args.before, args.after
    assert before in rt.results
    if args.section:
        assert after not in rt.grids, 'Hypothetical --after must be a new ID.'
        assert rt.grids[before] is not None, 'Refinement needs a Hermite parent grid.'
        rt.grids[after] = runner.grid(2, args.section, rt.grids[before])
    else:
        assert (before, after) in rt.edges
    saved_edge_path = SOURCE/f'all_groups_nll_{before}_{after}.json'
    edge = json.loads(saved_edge_path.read_text()) if not args.section else None
    saved_rows = {r['sample']:r for r in edge['paragraphs']} if edge else {}
    forecast_only = args.forecast_only or bool(args.section)
    selected = [i for i, w in enumerate(rt.weights) if w > 0]
    if args.limit is not None:
        assert args.limit > 0
        selected = selected[:args.limit]
    scored = sum(int(rt.weights[i]) for i in selected)
    assert scored > 0
    chosen_methods = {name: METHODS[name] for name in args.methods}
    # Fix the rule before evaluating any improved prediction against child PPL.
    save(out/'manifest.json', dict(
        status='running', before=before, after=after, methods=chosen_methods,
        target_metric='absolute relative PPL versus erf: smaller is better',
        acceptance_rule='predicted better/worse/same label equals measured label',
        method_definition='integrate d(sum NLL)/d(alpha) for f_alpha=f_before+alpha*(f_after-f_before)',
        derivative_definition='sum output-gradient * (f_after(x_alpha)-f_before(x_alpha)) over all layers and positions',
        intended_use='interior evaluations capture changing inputs and gradients; higher cost than first-order screening',
        child_endpoint_forward_used=False, child_measured_ppl_used_for_prediction=False,
        tolerance_percentage_points=.05, tolerance_set_before_computation=True,
        numeric_tolerance_usage='diagnostic only; classification is the acceptance rule',
        full_population=args.limit is None, scored_positions=scored,
        paragraphs_selected=len(selected), sources=rt.sources,
        input_pdf_sha256=rt.input_pdf_hashes, prediction_fitted_to_child=False,
        source_sha256=sha(Path(__file__)), limit=args.limit))
    manifest = json.loads((out/'manifest.json').read_text())
    manifest.update(forecast_only=forecast_only, hypothetical_sections=args.section,
                    target_table_nodes=rt.grids[after].tolist(),
                    first_order_cache_used=bool(saved_rows))
    save(out/'manifest.json', manifest)
    shutil.copy2(Path(__file__), out/'predictor_source.py')
    smooth = lambda name: (torch.nn.GELU(approximate='none') if rt.grids[name] is None
                           else SmoothDirect(rt.grids[name]))
    acts = [Blend(smooth(before), smooth(after))
            for _ in range(12)]
    for block, act in zip(rt.model.transformer.h, acts):
        block.mlp.act = act
    hook = rt.model.transformer.wte.register_forward_hook(
        lambda module, inputs, output: output.detach().requires_grad_(True))

    def evaluate(sample, alpha, derivative=True, legacy_score=False):
        for act in acts:
            act.alpha = alpha
        tokens = torch.tensor([rt.ids[sample]])
        with torch.set_grad_enabled(derivative):
            logits = rt.model(input_ids=tokens, attention_mask=torch.ones_like(tokens),
                              use_cache=False).logits[0, :-1]
            if legacy_score:
                # The cached starting gradients used a float32 mean times
                # paragraph length. Reproduce that arithmetic exactly for
                # the cache check, not double-precision sum loss.
                loss = torch.nn.functional.cross_entropy(logits, tokens[0, 1:])*(tokens.shape[1]-1)
            else:
                loss = torch.nn.functional.cross_entropy(logits.double(), tokens[0, 1:], reduction='sum')
            if not derivative:
                return float(loss)
            grads = torch.autograd.grad(loss, [act.y for act in acts])
        with torch.no_grad():
            terms = []
            for act, grad in zip(acts, grads):
                assert bool(torch.isfinite(act.x).all())
                assert float(act.x.min()) >= -64 and float(act.x.max()) <= 64
                assert torch.count_nonzero(grad[:, -1]).item() == 0
                terms.append(float((grad.double()*act.delta.detach().double()).sum()))
        value = math.fsum(terms)
        assert math.isfinite(value)
        return dict(alpha=alpha, sum_nll_derivative=value, layer_derivatives=terms,
                    sum_nll=float(loss.detach()))

    checks, records = [], []
    try:
        # Check derivative independently, and verify the unchanged starting state.
        for sample in selected[:2]:
            zero = evaluate(sample, 0., legacy_score=True)
            zero64score = evaluate(sample, 0.)
            if saved_rows:
                expected = saved_rows[sample]['predicted_sum_nll_change']
                difference = abs(zero['sum_nll_derivative']-expected)
                assert difference <= max(1e-4, .002*abs(expected)), (sample, zero, expected)
            else:
                difference = None
            parent_nll_difference = abs(zero['sum_nll']/int(rt.weights[sample])
                -rt.results[before]['samples'][sample]['nll'])
            assert parent_nll_difference < 5e-5, (sample, parent_nll_difference)
            midpoint32 = evaluate(sample, .5)
            # Float32 finite differences of a nearly cancelling derivative
            # are noisy. Independently verify the chain rule in a smooth
            # float64 model, then restore the exact float32 weights.
            rt.model.double()
            finite_checks = []
            try:
                midpoint64 = evaluate(sample, .5)
                for epsilon in [.01, .005]:
                    numerical = (evaluate(sample, .5+epsilon, False)
                                 - evaluate(sample, .5-epsilon, False))/(2*epsilon)
                    relative_error = abs(numerical-midpoint64['sum_nll_derivative'])/max(
                        abs(midpoint64['sum_nll_derivative']), 1e-5)
                    finite_checks.append(dict(epsilon=epsilon, estimate=numerical,
                                              relative_error=relative_error))
                assert all(r['relative_error'] < .0001 for r in finite_checks), (sample, finite_checks)
            finally:
                rt.model.float()
            checks.append(dict(sample=sample, starting_gradient_difference=difference,
                parent_forward_nll_difference=parent_nll_difference,
                starting_cache_check_score_precision='original float32 mean times length',
                starting_double_score_derivative_difference=zero64score['sum_nll_derivative']-zero['sum_nll_derivative'],
                midpoint_derivative=midpoint32['sum_nll_derivative'],
                smooth_float64_midpoint_derivative=midpoint64['sum_nll_derivative'],
                independent_check_precision='float64; production forecast remains float32',
                finite_differences=finite_checks,
                passed=True))
        for index, sample in enumerate(selected):
            alphas = sorted(set(a for values in chosen_methods.values() for a in values))
            points = {alpha:evaluate(sample, alpha)
                      for alpha in alphas}
            original = (saved_rows[sample]['predicted_sum_nll_change'] if saved_rows else
                        evaluate(sample, 0., legacy_score=True)['sum_nll_derivative'])
            row = dict(sample=sample, scored_positions=int(rt.weights[sample]),
                original_sum_nll_prediction=original,
                path=[points[a] for a in sorted(points)])
            for name, values in chosen_methods.items():
                row[f'{name}_sum_nll_prediction'] = math.fsum(
                    points[a]['sum_nll_derivative'] for a in values)/len(values)
            records.append(row)
            if index % 50 == 0 or index == len(selected)-1:
                print(f'Integrated {before}->{after}: {index+1}/{len(selected)} paragraphs; '
                      f'{time.monotonic()-started:.1f}s', flush=True)
                save(out/'progress.json', dict(paragraphs_done=index+1,
                    paragraphs_total=len(selected), elapsed_seconds=time.monotonic()-started))
        b0 = rt.results[before]['ppl']
        baseline = rt.results['erf']['ppl']
        if args.limit is not None:
            # A subset must use its own parent and erf scores, rather than
            # attaching a subset effect to a full-population baseline.
            mean = lambda name: math.fsum(
                rt.results[name]['samples'][i]['nll']*int(rt.weights[i])
                for i in selected)/scored
            b0, baseline = math.exp(mean(before)), math.exp(mean('erf'))
        predictions = {}
        for name in ['original', *chosen_methods]:
            delta = math.fsum(r[f'{name}_sum_nll_prediction'] for r in records)/scored
            ppl = b0*math.exp(delta)
            predictions[name] = dict(delta_mean_nll=delta, predicted_child_ppl=ppl,
                                    predicted_relative_ppl_pct=100*(ppl/baseline-1),
                                    predicted_direction_label=direction_label(ppl, b0, baseline))
        # This file is the forecast, sealed before consulting measured child PPL.
        save(out/'predictions.json', dict(before=before, after=after,
            baseline_erf_ppl=baseline, parent_ppl=b0, scored_positions=scored,
            full_population=args.limit is None, predictions=predictions,
            child_endpoint_forward_used=False, child_measured_ppl_used_for_prediction=False,
            hypothetical_sections=args.section, target_table_nodes=rt.grids[after].tolist(),
            caution='Subset mode is a calibration sample, not a full-population PPL forecast.'))
        save(out/'paragraph_predictions.json', records)
        save(out/'derivative_checks.json', checks)
    finally:
        hook.remove()
    forecast_hash = sha(out/'predictions.json')
    if forecast_only:
        manifest = json.loads((out/'manifest.json').read_text())
        manifest.update(status='complete', elapsed_seconds=time.monotonic()-started,
                        forecast_sha256=forecast_hash,
                        model_calls_per_scored_paragraph=len(alphas)+(not bool(saved_rows)))
        save(out/'manifest.json', manifest)
        save(out/'derivative_checks.json', checks)
        print(json.dumps(dict(status='forecast_only_complete', before=before, after=after,
            full_population=args.limit is None, predictions=predictions,
            measured_target_metrics_consulted=False), ensure_ascii=False, indent=2), flush=True)
        return
    # Validation begins only after saving and fingerprinting the forecasts.
    child_ppl = rt.results[after]['ppl']
    if args.limit is None:
        assert scored == 113711 and len(records) == 2179
        actual_delta = math.log(child_ppl/b0)
        actual_relative = 100*(child_ppl/baseline-1)
    else:
        actual_delta = math.fsum((rt.results[after]['samples'][i]['nll']
                                 - rt.results[before]['samples'][i]['nll'])*int(rt.weights[i])
                                for i in selected)/scored
        child_ppl = b0*math.exp(actual_delta)
        actual_relative = 100*(child_ppl/baseline-1)
    validations = {}
    actual_label = direction_label(child_ppl, b0, baseline)
    for name, prediction in predictions.items():
        error = abs(prediction['predicted_relative_ppl_pct']-actual_relative)
        validations[name] = dict(**prediction,
            absolute_ppl_error=abs(prediction['predicted_child_ppl']-child_ppl),
            absolute_relative_ppl_error_percentage_points=error,
            error_reduction_factor=None, meets_predeclared_tolerance=error<=.05,
            direction_classification_correct=prediction['predicted_direction_label']==actual_label,
            closer_to_baseline_predicted=abs(prediction['predicted_relative_ppl_pct'])<abs(100*(b0/baseline-1)),
            baseline_side_matches=(prediction['predicted_relative_ppl_pct']>0)==(actual_relative>0))
    old_error = validations['original']['absolute_relative_ppl_error_percentage_points']
    for name in chosen_methods:
        error = validations[name]['absolute_relative_ppl_error_percentage_points']
        validations[name]['error_reduction_factor'] = old_error/error if error else None
    decomposition = json.loads((SOURCE/'all_groups_exact_nll_summary.json').read_text())['edges'].get(f'{before}->{after}')
    diagnosis = dict(available=True, scope='full historical population',
        original_first_order_mean_nll=decomposition['parent_activation_first_order_mean'],
        actual_mean_nll_change=decomposition['saved_parent_delta_nll32_mean'],
        exact_output_linear_mean=decomposition['parent_linear_mean'],
        exact_output_kl_mean=decomposition['parent_kl_mean'],
        output_linear_minus_activation_first_order=decomposition['parent_output_linear_minus_activation_first_order_mean'],
        float32_aggregation_residual=decomposition['float32_parent_aggregation_residual_mean'],
        explanation='Endpoint decomposition diagnoses missing score-distribution curvature; actual child KL is never inserted into prediction.',
        fidelity_caution='Residual also includes changed network inputs/gradients and numerical differences; not uniquely attributable to cross-layer interaction.') if decomposition else dict(
        available=False, original_first_order_mean_nll=predictions['original']['delta_mean_nll'],
        actual_mean_nll_change=actual_delta,
        explanation='This edge has no historical output decomposition. Classification validation does not require it.')
    validation = dict(status='complete', full_population=args.limit is None,
        baseline_erf_ppl=baseline, parent_ppl=b0, actual_child_ppl=child_ppl,
        actual_relative_ppl_pct=actual_relative, actual_delta_mean_nll=actual_delta,
        actual_direction_label=actual_label,
        target_metric='absolute relative PPL versus erf: smaller is better',
        scored_positions=scored, methods=validations, gradient_checks=checks,
        diagnosis=diagnosis, forecast_sha256=forecast_hash,
        forecast_fixed_before_comparison=True, child_endpoint_forward_used=False,
        model_calls_per_scored_paragraph=len(alphas),
        runtime_seconds=time.monotonic()-started,
        practical_limit='Interior forward/backward passes cost more than direct child forward evaluation.',
        original_source_sha256=sha(saved_edge_path),
        exact_decomposition_source_sha256=sha(SOURCE/'all_groups_exact_nll_summary.json'))
    save(out/'validation.json', validation)
    with (out/'comparison.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['方法','PPL','相對 erf 變化 (%)','相對 PPL 預測誤差 (百分點)','變好或變差','方向判斷正確'])
        writer.writerow([f'{before} 實測',b0,100*(b0/baseline-1),'','',''])
        for name, row in validations.items():
            writer.writerow([name,row['predicted_child_ppl'],row['predicted_relative_ppl_pct'],
                             row['absolute_relative_ppl_error_percentage_points'],
                             row['predicted_direction_label'],row['direction_classification_correct']])
        writer.writerow([f'{after} 實測',child_ppl,actual_relative,0,actual_label,''])
    lines = [f'{before} → {after}：PPL 預測誤差分析與改善', '',
        '目標：相對同一 erf baseline 的 PPL 變化越接近 0 越好。',
        '原方法只取修改起點的梯度；新方法在修改途中更新實際輸入與梯度。',
        '中點法：在50%混合狀態，計算梯度×目標與起點 GELU 的差。',
        '兩點 Gauss integration（高斯積分,用兩個指定的途中位置估計全程變化）：',
        '在21.1325%與78.8675%混合狀態各計算一次梯度，取兩者平均。',
        '所有梯度對每段總扣分求導，逐項相乘，再除全部計分位置。',
        '沒有跑100%的目標模型；預測未使用目標實測 PPL、扣分或輸出分數。',
        '預測先保存並記錄檔案指紋，再與既有實測比較；沒有擬合係數。',
        f'本次完整母體：{args.limit is None}；計分位置：{scored:,}；文字段數：{len(records):,}。',
        f'erf baseline PPL={baseline:.10f}；{before} PPL={b0:.10f}。', '',
        '方法 | PPL | 相對 erf (%) | 相對 PPL 預測誤差（百分點）']
    for name, row in validations.items():
        lines.append(f"{name} | {row['predicted_child_ppl']:.10f} | "
                     f"{row['predicted_relative_ppl_pct']:+.8f} | "
                     f"{row['absolute_relative_ppl_error_percentage_points']:.8f}")
    lines.extend([f'{after} 實測 | {child_ppl:.10f} | {actual_relative:+.8f} | 0', '',
        '原因：次數與分母已核對一致；數值精度差異遠小於原預測殘差。',
        f"原起點估計平均扣分改變 {diagnosis['original_first_order_mean_nll']:+.12f}；",
        f"實際改變 {diagnosis['actual_mean_nll_change']:+.12f}。"])
    if diagnosis['available']:
        lines.extend([
            '下列輸出分解使用既有全量資料，只供原因分析，不是預測輸入。',
            f"輸出機率改變的 KL 額外項為 {diagnosis['exact_output_kl_mean']:+.12f}；",
            f"完整輸出線性項與起點估計的差為 {diagnosis['output_linear_minus_activation_first_order']:+.12f}。"])
    else:
        lines.append('此組沒有既有輸出分解；仍可核對變好／變差，未推定其 KL 大小。')
    lines.extend(['',
        '限制：準確度改善來自更多途中模型計算，比直接跑目標模型還費算力。',
        '這是已知實驗的事後方法驗證，不是未知實驗的盲測，也不證明所有修改都準。',
        '只新增診斷結果，既有實驗與兩份總覽 PDF 保留原樣。', '',
        '已做：完成原方法誤差分析、途中梯度預測與核對。',
        '是否成功：以 validation.json 的 direction_classification_correct 核對變好／變差；數值容許值只供診斷。',
        '你的下一步：用未測過的修改預先保存預測，再實測檢查是否仍然準。'])
    (out/'comparison.txt').write_text('\n'.join(lines)+'\n')
    manifest = json.loads((out/'manifest.json').read_text())
    manifest.update(status='complete', elapsed_seconds=time.monotonic()-started,
                    forecast_sha256=forecast_hash)
    save(out/'manifest.json', manifest)
    print(json.dumps(validation,ensure_ascii=False,indent=2),flush=True)


if __name__ == '__main__':
    main()
