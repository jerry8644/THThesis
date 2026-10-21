"""Fresh full B0 first order plus fixed-sample B0 second-order correction.

All model primal states are B0. Candidate GELU function values are evaluated
at B0 inputs. No candidate model or intermediate model is run. Predictions
are sealed before reading the existing candidate measurement for comparison.
"""
import time
PROCESS_STARTED = time.perf_counter()
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import snapshot_download
from transformers import GPT2LMHeadModel
import run as helpers
from audit import Direct
from study_b0_only_curvature import sample_strata, estimate

ROOT = Path(__file__).resolve().parents[2]
REF = ROOT/'output/gelu-session-erf-recomputed-2026-10-05-r1/reference'


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)+'\n')


class B0Only(torch.nn.Module):
    def __init__(self, old_nodes, target_nodes):
        super().__init__()
        self.before, self.target = Direct(old_nodes), Direct(target_nodes)
        self.alpha = None

    def forward(self, x):
        assert self.alpha.detach().item()==0., 'Only B0 model execution is allowed.'
        self.x = x.detach()
        old = self.before(x)
        self.delta = self.target(self.x)-old.detach()
        # Detached function difference: neither candidate slopes nor candidate
        # model states are used in this fixed-intervention Hessian method.
        self.y = old+self.alpha*self.delta
        return self.y


def main():
    entered = time.perf_counter()
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--section', action='append', required=True)
    parser.add_argument('--candidate-id', required=True)
    parser.add_argument('--actual-source', type=Path, required=True)
    parser.add_argument('--sample-size', type=int, default=128)
    parser.add_argument('--seed', type=int, default=20261013)
    parser.add_argument('--limit', type=int, help='Calibration only; never report as full-population result.')
    args = parser.parse_args()
    out = args.output.resolve()
    assert not out.exists(), 'Use a new output directory.'
    out.mkdir(parents=True)
    torch.set_num_threads(4)
    torch.manual_seed(0)
    torch.use_deterministic_algorithms(True)
    tick = time.perf_counter()
    hashes = read(REF/'artifact_hashes.json')
    for name in ['token_ids.json','h2.json','baseline_erf.json']:
        assert sha(REF/name)==hashes[name], name
    ids, parent, baseline = read(REF/'token_ids.json'), read(REF/'h2.json'), read(REF/'baseline_erf.json')
    n_full = sum(len(t)-1 for t in ids)
    assert len(ids)==2185 and n_full==113711
    old_nodes, target_nodes = helpers.grid(2,[]), helpers.grid(2,args.section)
    strata = sample_strata(ids,args.sample_size,args.seed)
    second_samples = {i for h in strata for i in h['samples']}
    selected = list(range(len(ids))) if args.limit is None else list(range(args.limit))
    assert all(0<=i<len(ids) for i in selected)
    if args.limit is not None:
        second_samples = set(selected)
        strata = [dict(population_count=len(selected),sample_count=len(selected),samples=selected)]
    n = sum(len(ids[i])-1 for i in selected)
    sources = {str(REF/name):sha(REF/name) for name in ['token_ids.json','h2.json','baseline_erf.json']}
    manifest = dict(status='running',candidate_id=args.candidate_id,target_sections=args.section,
        target_nodes=target_nodes.tolist(),model_primal_alphas=[0.],
        child_model_forward_used=False,intermediate_model_forward_used=False,
        child_actual_metric_used_for_prediction=False,full_population=args.limit is None,
        scored_positions=n,sample_size=len(second_samples),seed=args.seed,strata=strata,
        first_order_source='Fresh full-population B0 gradients, not an existing forecast cache.',
        second_order_method='Fixed differences at B0 inputs; half directional B0 loss Hessian.',
        loss_precision='First order: original float32 paragraph mean CE * count; Hessian: float64 CE sum.',
        sources=sources,source_sha256=sha(Path(__file__)),
        comparison_scope='Known existing candidate; retrospective, not blind validation.')
    save(out/'manifest.json',manifest)
    modelpath = Path(snapshot_download('gpt2',local_files_only=True))
    reference_manifest = read(REF/'manifest.json')
    assert modelpath.name==reference_manifest['model_revision']
    for name,digest in reference_manifest['model_files'].items():
        assert sha(modelpath/name)==digest
    model = GPT2LMHeadModel.from_pretrained(modelpath,local_files_only=True,
                                           attn_implementation='eager').eval()
    model.requires_grad_(False)
    acts = [B0Only(old_nodes,target_nodes) for _ in range(12)]
    for block,act in zip(model.transformer.h,acts):
        block.mlp.act = act
    setup_seconds = time.perf_counter()-tick
    costs = dict(heavy_imports_seconds=entered-PROCESS_STARTED,
        argument_and_output_setup_seconds=tick-entered,
        data_hashes_model_and_function_setup_seconds=setup_seconds,
        B0_forward_and_candidate_function_values_seconds=0.,
        B0_first_gradient_and_paired_sum_seconds=0.,
        B0_second_order_backward_seconds=0.)
    loop_started = time.perf_counter()
    records, curvature, audit = [],{},[]
    max_nll_error = 0.
    for index,sample in enumerate(selected):
        tokens = torch.tensor([ids[sample]])
        weight = len(ids[sample])-1
        alpha = torch.tensor(0.,requires_grad=bool(weight))
        for act in acts:
            act.alpha = alpha
        tick = time.perf_counter()
        with torch.set_grad_enabled(bool(weight)):
            logits = model(input_ids=tokens,attention_mask=torch.ones_like(tokens),use_cache=False).logits
        costs['B0_forward_and_candidate_function_values_seconds'] += time.perf_counter()-tick
        audit.append(dict(sample=sample,alpha=0.,second_order=sample in second_samples and bool(weight)))
        assert int(logits[0,-1].argmax())==parent['samples'][sample]['last_top1']
        if not weight:
            records.append(dict(sample=sample,scored_positions=0,mean_nll=None,first_sum_nll_change=0.))
            continue
        loss32 = torch.nn.functional.cross_entropy(logits[:,:-1].reshape(-1,logits.shape[-1]),
                                                   tokens[:,1:].reshape(-1))
        difference = abs(loss32.item()-parent['samples'][sample]['nll'])
        max_nll_error = max(max_nll_error,difference)
        assert difference<5e-5,(sample,difference)
        take_second = sample in second_samples
        tick = time.perf_counter()
        grads = torch.autograd.grad(loss32*weight,[a.y for a in acts],retain_graph=take_second)
        with torch.no_grad():
            assert all(torch.count_nonzero(g[:,-1]).item()==0 for g in grads)
            assert all(bool(torch.isfinite(a.x).all()) and float(a.x.min())>=-64
                       and float(a.x.max())<=64 for a in acts)
            terms = [float((g.double()*a.delta.detach().double()).sum()) for g,a in zip(grads,acts)]
        first_sum = math.fsum(terms)
        costs['B0_first_gradient_and_paired_sum_seconds'] += time.perf_counter()-tick
        row = dict(sample=sample,scored_positions=weight,mean_nll=loss32.item(),
                   first_sum_nll_change=first_sum,first_order_layer_sums=terms)
        if take_second:
            tick = time.perf_counter()
            loss64 = torch.nn.functional.cross_entropy(logits[0,:-1].double(),tokens[0,1:],reduction='sum')
            derivative = torch.autograd.grad(loss64,alpha,create_graph=True)[0]
            hessian = torch.autograd.grad(derivative,alpha)[0]
            addition = .5*hessian.item()
            assert math.isfinite(addition)
            curvature[sample] = addition
            row.update(second_order_addition=addition,local_first_derivative64=derivative.item())
            costs['B0_second_order_backward_seconds'] += time.perf_counter()-tick
            del loss64,derivative,hessian
        records.append(row)
        del logits,loss32,grads
        if index%100==0 or index==len(selected)-1:
            elapsed = time.perf_counter()-PROCESS_STARTED
            print(f'B0-only {args.candidate_id}: {index+1}/{len(selected)} paragraphs; '
                  f'Hessian {len(curvature)}/{len(second_samples)}; {elapsed:.1f}s',flush=True)
            save(out/'progress.json',dict(paragraphs_done=index+1,paragraphs_total=len(selected),
                                         second_order_done=len(curvature),elapsed_seconds=elapsed))
    loop_seconds = time.perf_counter()-loop_started
    costs['validation_bookkeeping_and_progress_seconds'] = loop_seconds-sum(
        costs[k] for k in ['B0_forward_and_candidate_function_values_seconds',
                          'B0_first_gradient_and_paired_sum_seconds','B0_second_order_backward_seconds'])
    if args.limit is None:
        assert len(records)==2185 and len(curvature)==128 and n==113711
    parent_recomputed = math.exp(math.fsum(r['mean_nll']*r['scored_positions']
                                          for r in records if r['scored_positions'])/n)
    if args.limit is None:
        assert abs(math.log(parent_recomputed/parent['ppl']))<5e-5
    first_delta = math.fsum(r['first_sum_nll_change'] for r in records)/n
    addition,se = estimate(curvature,strata,n)
    delta = first_delta+addition
    ppl = lambda d:parent['ppl']*math.exp(d)
    relative = lambda d:100*(ppl(d)/baseline['ppl']-1)
    tick = time.perf_counter()
    forecast = dict(scope='B0-only',candidate_id=args.candidate_id,target_sections=args.section,
        parent_ppl=parent['ppl'],baseline_ppl=baseline['ppl'],parent_relative_ppl_pct=100*(parent['ppl']/baseline['ppl']-1),
        full_population=args.limit is None,scored_positions=n,sample_size=len(curvature),
        first_order_delta_mean_nll=first_delta,second_order_addition_mean_nll=addition,
        predicted_delta_mean_nll=delta,predicted_ppl=ppl(delta),predicted_relative_ppl_pct=relative(delta),
        first_order_ppl=ppl(first_delta),first_order_relative_ppl_pct=relative(first_delta),
        sampling_standard_error_mean_nll=se,
        approximate_95pct_sampling_interval_relative_ppl_pct=[relative(delta-1.96*se),relative(delta+1.96*se)],
        child_model_forward_used=False,intermediate_model_forward_used=False,
        child_actual_metric_used_for_prediction=False,
        method='Fresh full B0 gradient dot fixed candidate-minus-B0 function differences; add sampled half B0 Hessian.',
        uncertainty='Sampling interval only; excludes Taylor truncation and fixed-difference approximation bias.',
        extra_second_order_model_forwards=0,
        costs_through_calculation=costs)
    save(out/'predictions.json',forecast)
    save(out/'paragraph_predictions.json',records)
    save(out/'model_execution_audit.json',dict(passed=True,all_model_primal_alphas=[0.],calls=audit,
        child_model_forward_used=False,intermediate_model_forward_used=False,
        parent_nll_max_difference=max_nll_error,parent_recomputed_ppl=parent_recomputed))
    fingerprint = sha(out/'predictions.json')
    costs['aggregation_forecast_sealing_and_audit_seconds'] = time.perf_counter()-tick
    costs['prediction_end_to_end_seconds'] = time.perf_counter()-PROCESS_STARTED
    # No candidate metric, coefficients or forward data are read before here.
    tick = time.perf_counter()
    actual_source = args.actual_source.resolve()
    actual = read(actual_source)
    if args.limit is None:
        assert sum(r['scored_tokens'] for r in actual['samples'])==n
        measured_ppl = math.exp(math.fsum(r['nll']*r['scored_tokens']
                                        for r in actual['samples'] if r['scored_tokens'])/n)
        assert math.isclose(measured_ppl,actual['ppl'],abs_tol=1e-10)
        assert read(actual_source.with_name('audit_validation.json'))['passed']
        assert np.array_equal(np.load(actual_source.with_name('coefficients.npz'))['nodes'],target_nodes)
    actual_ppl = actual['ppl']
    actual_relative = 100*(actual_ppl/baseline['ppl']-1)
    error = abs(relative(delta)-actual_relative)
    first_error = abs(relative(first_delta)-actual_relative)
    validation = dict(full_population=args.limit is None,actual_ppl=actual_ppl,
        actual_relative_ppl_pct=actual_relative,predicted_ppl=ppl(delta),
        predicted_relative_ppl_pct=relative(delta),absolute_ppl_error=abs(ppl(delta)-actual_ppl),
        absolute_relative_ppl_error_percentage_points=error,
        first_order_error_percentage_points=first_error,
        error_reduction_factor=first_error/error,
        predicted_closer_to_baseline=abs(relative(delta))<abs(forecast['parent_relative_ppl_pct']),
        actually_closer_to_baseline=abs(actual_relative)<abs(forecast['parent_relative_ppl_pct']),
        forecast_fixed_before_actual_read=True,forecast_sha256=fingerprint,
        actual_source_sha256=sha(actual_source),historic_actual_run_seconds=actual.get('seconds'),
        actual_model_reexecuted=False,all_B0_inputs_and_metrics_verified=True,
        scope='Existing result comparison; not unknown-candidate blind validation.')
    save(out/'validation.json',validation)
    costs['existing_measurement_comparison_and_validation_seconds'] = time.perf_counter()-tick
    for path,digest in sources.items():
        assert sha(Path(path))==digest
    costs['program_end_to_end_seconds_before_final_files'] = time.perf_counter()-PROCESS_STARTED
    save(out/'costs.json',costs)
    manifest.update(status='complete',forecast_sha256=fingerprint)
    save(out/'manifest.json',manifest)
    print(json.dumps(validation,ensure_ascii=False,indent=2),flush=True)
    print(json.dumps(costs,ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':
    main()
