"""B0-only curvature study. No B1 or intermediate model is evaluated.

B1 is specified as a GELU grid, generated without reading measured B1 data.
Every model call is guarded at alpha=0. B0 derivatives supply output-score
curvature or directional second derivatives. Measured B1 data are read only
after the forecasts have been saved and fingerprinted.
"""
import argparse
import hashlib
import json
import math
import random
import sys
import time
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from transformers import GPT2LMHeadModel
import run as helpers
from audit import Direct

ROOT = Path(__file__).resolve().parents[2]
REF = ROOT/'output/gelu-session-erf-recomputed-2026-10-05-r1/reference'


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False)+'\n')


def sample_strata(ids, size, seed):
    bounds = [(1,15),(16,31),(32,47),(48,63)]
    groups = [[i for i,t in enumerate(ids) if lo<=len(t)-1<=hi] for lo,hi in bounds]
    population = sum(map(len,groups))
    assert 8<=size<=population
    quotas = [min(len(g),max(2,int(size*len(g)/population))) for g in groups]
    while sum(quotas)<size:
        j=max((i for i,g in enumerate(groups) if quotas[i]<len(g)),
              key=lambda i:size*len(groups[i])/population-quotas[i])
        quotas[j]+=1
    while sum(quotas)>size:
        j=max((i for i,q in enumerate(quotas) if q>2),
              key=lambda i:quotas[i]-size*len(groups[i])/population)
        quotas[j]-=1
    rng=random.Random(seed)
    return [dict(length_bounds=bounds[j],population_count=len(g),sample_count=quotas[j],
                 samples=sorted(rng.sample(g,quotas[j]))) for j,g in enumerate(groups)]


class B0Direction(torch.nn.Module):
    """Primal is always B0; alpha only defines the local derivative direction."""
    def __init__(self, before_nodes, after_nodes):
        super().__init__()
        self.before, self.after = Direct(before_nodes), Direct(after_nodes)
        self.alpha = None
        self.function_aware = False

    def forward(self, x):
        assert self.alpha.detach().item()==0., 'Only B0 model execution is permitted.'
        old = self.before(x)
        if self.function_aware:
            # Extra candidate information is the local GELU-function slope at
            # the same B0 input; it never evaluates another model state.
            difference = self.after(x)-old
        else:
            # Fixed activation-output intervention: candidate function values
            # are evaluated solely at detached B0 inputs.
            difference = self.after(x.detach())-old.detach()
        return old+self.alpha*difference


def estimate(values, strata, denominator):
    total, variance = 0.,0.
    for h in strata:
        xs=[values[i] for i in h['samples']]
        k,m=h['sample_count'],h['population_count']
        mean=math.fsum(xs)/k
        var=math.fsum((x-mean)**2 for x in xs)/(k-1) if k>1 else 0.
        total += m*mean
        variance += m*m*(1-k/m)*var/k
    return total/denominator, math.sqrt(variance)/denominator


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--section',action='append',default=None)
    parser.add_argument('--first-order-cache',type=Path,required=True,
                        help='Prediction-only full-population B0 first-order contributions.')
    parser.add_argument('--actual-source',type=Path,
                        help='Optional measured target file; read only AFTER saving forecasts.')
    parser.add_argument('--sample-size',type=int,default=128)
    parser.add_argument('--seed',type=int,default=20261013)
    args=parser.parse_args()
    out=args.output.resolve()
    assert not out.exists(),'Use a new output directory.'
    out.mkdir(parents=True)
    started=time.monotonic()
    torch.set_num_threads(4)
    torch.manual_seed(0)
    torch.use_deterministic_algorithms(True)
    hashes=read(REF/'artifact_hashes.json')
    for name in ['token_ids.json','h2.json','baseline_erf.json']:
        assert sha(REF/name)==hashes[name],name
    ids,parent,baseline=read(REF/'token_ids.json'),read(REF/'h2.json'),read(REF/'baseline_erf.json')
    n=sum(len(t)-1 for t in ids)
    assert len(ids)==2185 and n==113711
    cache=read(args.first_order_cache)
    assert cache['before']=='B0' and cache['scored_positions']==n
    assert cache['token_ids_sha256']==sha(REF/'token_ids.json')
    sections=args.section or ['-2:2:1']
    before_nodes=helpers.grid(2,[])
    after_nodes=helpers.grid(2,sections)
    assert cache['target_nodes']==after_nodes.tolist()
    first_order=math.fsum(r['predicted_sum_nll_change'] for r in cache['paragraphs'])/n
    strata=sample_strata(ids,args.sample_size,args.seed)
    selected=sorted(i for h in strata for i in h['samples'])
    plan=dict(status='running',scope='B0-only pre-experiment information study',
        model_primal_alphas=[0.],intermediate_model_forward_used=False,
        child_model_forward_used=False,child_actual_metric_used_for_prediction=False,
        target_sections=sections,target_nodes=after_nodes.tolist(),strata=strata,
        sample_size=len(selected),seed=args.seed,
        original_full_first_order_cache_sha256=sha(args.first_order_cache),
        source_sha256=sha(Path(__file__)),
        acceptance='B0-only execution is mandatory; report numerical error, uncertainty and cost separately',
        no_fit_to_actual_child=True,
        sources={str(REF/name):sha(REF/name) for name in ['token_ids.json','h2.json','baseline_erf.json']})
    save(out/'manifest.json',plan)
    modelpath=Path(snapshot_download('gpt2',local_files_only=True))
    reference_manifest=read(REF/'manifest.json')
    assert modelpath.name==reference_manifest['model_revision']
    for name,digest in reference_manifest['model_files'].items():
        assert sha(modelpath/name)==digest
    model=GPT2LMHeadModel.from_pretrained(modelpath,local_files_only=True,
                                         attn_implementation='eager').eval()
    model.requires_grad_(False)
    acts=[B0Direction(before_nodes,after_nodes) for _ in range(12)]
    reference_functions=[Direct(before_nodes) for _ in range(12)]
    calls=[]

    def attach_direction():
        for block,act in zip(model.transformer.h,acts):block.mlp.act=act

    def scores(sample,alpha,aware,mode):
        assert alpha.detach().item()==0., 'No target or intermediate model allowed.'
        for act in acts:act.alpha,act.function_aware=alpha,aware
        calls.append(dict(sample=sample,alpha=0.,mode=mode))
        tokens=torch.tensor([ids[sample]])
        logits=model(input_ids=tokens,attention_mask=torch.ones_like(tokens),use_cache=False).logits[0,:-1]
        return logits

    # Same model, inputs, precision and thread setting: timing reference only.
    benchmark_samples=sorted({i for h in strata for i in h['samples'][:4]})
    for block,act in zip(model.transformer.h,reference_functions):block.mlp.act=act
    forward_seconds=0.
    with torch.no_grad():
        for sample in benchmark_samples:
            tokens=torch.tensor([ids[sample]])
            tick=time.monotonic()
            logits=model(input_ids=tokens,attention_mask=torch.ones_like(tokens),use_cache=False).logits[0,:-1]
            loss=torch.nn.functional.cross_entropy(logits.double(),tokens[0,1:],reduction='sum')
            forward_seconds+=time.monotonic()-tick
            calls.append(dict(sample=sample,alpha=0.,mode='B0_forward_reference'))
            assert abs(loss.item()/(len(ids[sample])-1)-parent['samples'][sample]['nll'])<5e-5
    attach_direction()
    first_gradient_seconds=0.
    for sample in benchmark_samples:
        targets=torch.tensor(ids[sample][1:])
        alpha=torch.tensor(0.,requires_grad=True)
        tick=time.monotonic()
        logits=scores(sample,alpha,False,'B0_first_gradient_reference')
        loss=torch.nn.functional.cross_entropy(logits.double(),targets,reduction='sum')
        torch.autograd.grad(loss,alpha)
        first_gradient_seconds+=time.monotonic()-tick

    methods=['output_quadratic','output_nonlinear','fixed_delta_hessian','function_aware_hessian']
    additions={name:{} for name in methods}
    times={'output_direction':0.,'fixed_delta_hessian':0.,'function_aware_hessian':0.}
    rows=[]
    for index,sample in enumerate(selected):
        targets=torch.tensor(ids[sample][1:])
        tick=time.monotonic()
        with torch.no_grad():
            z,dz=torch.func.jvp(lambda alpha:scores(sample,alpha,False,'B0_output_direction'),
                                (torch.tensor(0.),),(torch.tensor(1.),))
            z,dz=z.double(),dz.double()
            loss0=torch.nn.functional.cross_entropy(z,targets,reduction='sum')
            assert abs(loss0.item()/(len(ids[sample])-1)-parent['samples'][sample]['nll'])<5e-5
            prob=torch.softmax(z,dim=-1)
            mean=(prob*dz).sum(-1)
            linear=(mean-dz.gather(1,targets[:,None]).squeeze(1)).sum().item()
            quadratic=.5*((prob*dz.square()).sum(-1)-mean.square()).sum().item()
            nonlinear=(torch.nn.functional.cross_entropy(z+dz,targets,reduction='sum')-loss0).item()-linear
        times['output_direction']+=time.monotonic()-tick
        additions['output_quadratic'][sample]=quadratic
        additions['output_nonlinear'][sample]=nonlinear
        row=dict(sample=sample,scored_positions=len(ids[sample])-1,
                 output_linear_sum=linear,output_quadratic_addition=quadratic,
                 output_nonlinear_addition=nonlinear)
        for aware,name in [(False,'fixed_delta_hessian'),(True,'function_aware_hessian')]:
            alpha=torch.tensor(0.,requires_grad=True)
            tick=time.monotonic()
            logits=scores(sample,alpha,aware,'B0_'+name)
            loss=torch.nn.functional.cross_entropy(logits.double(),targets,reduction='sum')
            first=torch.autograd.grad(loss,alpha,create_graph=True)[0]
            second=torch.autograd.grad(first,alpha)[0]
            times[name]+=time.monotonic()-tick
            assert math.isfinite(second.item())
            assert abs(first.item()-linear)<=max(.01,.01*abs(linear)),(sample,first.item(),linear)
            additions[name][sample]=.5*second.item()
            row[name+'_addition']=.5*second.item()
        rows.append(row)
        if index%32==0 or index==len(selected)-1:
            print(f'B0-only curvature: {index+1}/{len(selected)}; {time.monotonic()-started:.1f}s',flush=True)
    predictions={}
    r=lambda delta:100*(parent['ppl']*math.exp(delta)/baseline['ppl']-1)
    for name in methods:
        addition,se=estimate(additions[name],strata,n)
        delta=first_order+addition
        timing=times['output_direction'] if name.startswith('output_') else times[name]
        predictions[name]=dict(predicted_delta_mean_nll=delta,estimated_addition=addition,
            predicted_ppl=parent['ppl']*math.exp(delta),relative_ppl_pct=r(delta),
            sampling_standard_error_mean_nll=se,
            approximate_95pct_sampling_interval_relative_ppl_pct=[r(delta-1.96*se),r(delta+1.96*se)],
            measured_extra_seconds=timing,
            candidate_function_information='function values and local slopes at B0 inputs' if name=='function_aware_hessian' else 'function values at B0 inputs only')
    forecast=dict(scope='B0-only',parent_ppl=parent['ppl'],baseline_ppl=baseline['ppl'],
        first_order_ppl=parent['ppl']*math.exp(first_order),first_order_relative_ppl_pct=r(first_order),
        sample_size=len(selected),scored_population_positions=n,predictions=predictions,
        child_model_forward_used=False,intermediate_model_forward_used=False,
        child_actual_metric_used_for_prediction=False,
        caution='Sampled B0 curvature added to full first order; interval excludes approximation bias.',
        measured_B0_forward_reference_seconds=forward_seconds,
        measured_B0_first_gradient_reference_seconds=first_gradient_seconds,
        benchmark_samples=benchmark_samples,
        total_research_runtime_seconds=time.monotonic()-started)
    save(out/'predictions.json',forecast)
    save(out/'paragraph_curvatures.json',rows)
    save(out/'model_execution_audit.json',dict(passed=all(c['alpha']==0 for c in calls),
        all_model_primal_alphas=sorted({c['alpha'] for c in calls}),calls=calls,
        child_model_forward_used=False,intermediate_model_forward_used=False))
    fingerprint=sha(out/'predictions.json')
    if args.actual_source:
        # Actual target is read only after the forecast is fixed.
        actual=read(args.actual_source)['ppl']
        actual_relative=100*(actual/baseline['ppl']-1)
        original_error=abs(forecast['first_order_relative_ppl_pct']-actual_relative)
        comparison={}
        for name,pr in predictions.items():
            error=abs(pr['relative_ppl_pct']-actual_relative)
            comparison[name]=dict(**pr,absolute_relative_ppl_error_percentage_points=error,
                absolute_ppl_error=abs(pr['predicted_ppl']-actual),
                error_reduction_factor=original_error/error,
                closer_to_baseline_predicted=abs(pr['relative_ppl_pct'])<abs(100*(parent['ppl']/baseline['ppl']-1)))
        save(out/'validation.json',dict(actual_ppl=actual,actual_relative_ppl_pct=actual_relative,
            first_order_error_percentage_points=original_error,methods=comparison,
            forecast_sha256=fingerprint,actual_source_sha256=sha(args.actual_source),
            forecast_fixed_before_actual_read=True,B0_only_execution_verified=True,
            scope='retrospective comparison, not blind validation'))
        print(json.dumps(comparison,ensure_ascii=False,indent=2),flush=True)
    plan.update(status='complete',forecast_sha256=fingerprint,
                total_research_runtime_seconds=time.monotonic()-started)
    save(out/'manifest.json',plan)


if __name__=='__main__':
    main()
