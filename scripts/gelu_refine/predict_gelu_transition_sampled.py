"""Add a stratified estimate of nonlinear correction to cached full first order.

Samples are selected using lengths and a fixed random seed, never child losses.
Requires an existing full parent-gradient first-order forecast for this target.
The sample correction is not fitted against the child's measured metric.
"""
import argparse
import json
import math
import random
import time
from pathlib import Path

from predict_gelu_transition_integrated import Blend, Runtime, METHODS, SOURCE, sha, save, torch


def select_samples(ids, size=128, seed=20261013):
    bounds = [(1,15),(16,31),(32,47),(48,63)]
    groups = [[i for i, tokens in enumerate(ids) if lo <= len(tokens)-1 <= hi]
              for lo, hi in bounds]
    total = sum(map(len,groups))
    assert 8 <= size <= total
    quotas = [min(len(g), max(2, int(size*len(g)/total))) for g in groups]
    while sum(quotas) < size:
        j = max((i for i,g in enumerate(groups) if quotas[i] < len(g)),
                key=lambda i: size*len(groups[i])/total-quotas[i])
        quotas[j] += 1
    while sum(quotas) > size:
        j = max((i for i in range(len(groups)) if quotas[i] > 2),
                key=lambda i: quotas[i]-size*len(groups[i])/total)
        quotas[j] -= 1
    rng = random.Random(seed)
    return [dict(length_bounds=bounds[j], population_count=len(g),
                 sample_count=quotas[j], samples=sorted(rng.sample(g, quotas[j])))
            for j,g in enumerate(groups)]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--before', default='B0')
    p.add_argument('--after', default='B1')
    p.add_argument('--sample-size', type=int, default=128)
    p.add_argument('--seed', type=int, default=20261013)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    out = args.output.resolve()
    assert not out.exists(), 'Use a new output directory.'
    out.mkdir(parents=True)
    started = time.monotonic()
    rt = Runtime()
    before, after = args.before, args.after
    source = SOURCE/f'all_groups_nll_{before}_{after}.json'
    original = json.loads(source.read_text())
    original_rows = {r['sample']:r for r in original['paragraphs']}
    strata = select_samples(rt.ids, args.sample_size, args.seed)
    selected = sorted(i for h in strata for i in h['samples'])
    n = int(rt.weights.sum())
    assert n == 113711
    full_first_order = math.fsum(r['predicted_sum_nll_change'] for r in original_rows.values())/n
    save(out/'manifest.json', dict(status='running', before=before, after=after,
        sample_size=args.sample_size, seed=args.seed, selection='length-stratified random sample',
        strata=strata, source_sha256=sha(Path(__file__)),
        original_full_prediction_source_sha256=sha(source),
        child_endpoint_forward_used=False, child_actual_ppl_used_for_prediction=False,
        alpha_points=METHODS['gauss2'], tolerance_percentage_points=.05,
        limitation='Requires a cached full first-order prediction; sampling interval excludes quadrature and model bias.'))
    acts = [Blend(rt.direct(before),rt.direct(after)) for _ in range(12)]
    for block, act in zip(rt.model.transformer.h, acts):
        block.mlp.act = act
    hook = rt.model.transformer.wte.register_forward_hook(
        lambda module, inputs, output: output.detach().requires_grad_(True))
    corrections, rows = {}, []
    try:
        for index, sample in enumerate(selected):
            tokens = torch.tensor([rt.ids[sample]])
            derivatives = []
            for alpha in METHODS['gauss2']:
                for act in acts:
                    act.alpha = alpha
                logits = rt.model(input_ids=tokens, attention_mask=torch.ones_like(tokens),
                                  use_cache=False).logits[0,:-1]
                loss = torch.nn.functional.cross_entropy(logits.double(),tokens[0,1:],reduction='sum')
                grads = torch.autograd.grad(loss,[act.y for act in acts])
                with torch.no_grad():
                    assert all(torch.count_nonzero(g[:,-1]).item() == 0 for g in grads)
                    derivatives.append(math.fsum(float((g.double()*a.delta.detach().double()).sum())
                                                 for g,a in zip(grads,acts)))
            integrated = math.fsum(derivatives)/2
            correction = integrated-original_rows[sample]['predicted_sum_nll_change']
            corrections[sample] = correction
            rows.append(dict(sample=sample, scored_positions=int(rt.weights[sample]),
                gauss2_sum_nll_prediction=integrated,
                original_sum_nll_prediction=original_rows[sample]['predicted_sum_nll_change'],
                nonlinear_correction=correction))
            if index%32 == 0 or index == len(selected)-1:
                print(f'Sampled {before}->{after}: {index+1}/{len(selected)}; '
                      f'{time.monotonic()-started:.1f}s',flush=True)
    finally:
        hook.remove()
    estimated_total, variance_total = 0.,0.
    for h in strata:
        values = [corrections[i] for i in h['samples']]
        k, population = h['sample_count'], h['population_count']
        mean = math.fsum(values)/k
        var = math.fsum((x-mean)**2 for x in values)/(k-1) if k>1 else 0.
        estimated_total += population*mean
        variance_total += population**2*(1-k/population)*var/k
        h.update(estimated_mean_correction=mean, estimated_variance=var)
    predicted_delta = full_first_order+estimated_total/n
    standard_error = math.sqrt(variance_total)/n
    parent, baseline = rt.results[before]['ppl'], rt.results['erf']['ppl']
    predicted_ppl = parent*math.exp(predicted_delta)
    relative = lambda d:100*(parent*math.exp(d)/baseline-1)
    forecast = dict(before=before,after=after,parent_ppl=parent,baseline_erf_ppl=baseline,
        sample_size=len(selected),seed=args.seed,strata=strata,
        full_first_order_mean_nll=full_first_order,
        estimated_nonlinear_correction_mean_nll=estimated_total/n,
        predicted_delta_mean_nll=predicted_delta,predicted_child_ppl=predicted_ppl,
        predicted_relative_ppl_pct=relative(predicted_delta),
        estimated_sampling_standard_error_mean_nll=standard_error,
        approximate_95pct_sampling_interval_relative_ppl_pct=[relative(predicted_delta-1.96*standard_error),
                                                              relative(predicted_delta+1.96*standard_error)],
        child_endpoint_forward_used=False,child_actual_ppl_used_for_prediction=False,
        limitation='Approximate sampling interval only; excludes first-order cache error and two-point quadrature bias.')
    save(out/'predictions.json',forecast)
    save(out/'paragraph_predictions.json',rows)
    fingerprint = sha(out/'predictions.json')
    # Only here is actual target PPL introduced into the comparison.
    actual = rt.results[after]['ppl']
    actual_relative = 100*(actual/baseline-1)
    error = abs(forecast['predicted_relative_ppl_pct']-actual_relative)
    old_error = abs(relative(full_first_order)-actual_relative)
    validation = dict(status='complete',sample_size=len(selected),scored_population_positions=n,
        forecast_sha256=fingerprint,forecast_fixed_before_comparison=True,
        actual_child_ppl=actual,actual_relative_ppl_pct=actual_relative,
        predicted_child_ppl=predicted_ppl,predicted_relative_ppl_pct=forecast['predicted_relative_ppl_pct'],
        absolute_ppl_error=abs(predicted_ppl-actual),absolute_relative_ppl_error_percentage_points=error,
        error_reduction_factor=old_error/error,meets_predeclared_tolerance=error<=.05,
        runtime_seconds=time.monotonic()-started,interior_model_gradient_calls=2*len(selected),
        computation_cost_scope='Additional correction cost after the full first-order prediction already exists.',
        baseline_side_matches=(forecast['predicted_relative_ppl_pct']>0)==(actual_relative>0))
    save(out/'validation.json',validation)
    manifest=json.loads((out/'manifest.json').read_text());manifest.update(status='complete',
        runtime_seconds=time.monotonic()-started,forecast_sha256=fingerprint)
    save(out/'manifest.json',manifest)
    print(json.dumps(validation,ensure_ascii=False,indent=2),flush=True)


if __name__ == '__main__':
    main()
