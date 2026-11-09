"""Uniform independent additive noise at every scalar GELU output; full-data scoring."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import json
import math
import multiprocessing
from pathlib import Path
import shutil

import numpy as np
import torch
from transformers import GPT2LMHeadModel
import run as runner

SEED = 20261104

def read(p): return json.loads(p.read_text())

class NoisyGELU(torch.nn.Module):
    def __init__(self, epsilon, layer, seed=SEED):
        super().__init__()
        self.epsilon = epsilon
        self.generator = torch.Generator(device='cpu').manual_seed(seed+100003*layer)
        self.calls = self.elements = 0
        self.low, self.high = math.inf, -math.inf
        self.sample_count = 0
        self.noise_sum = self.noise_abs_sum = self.noise_square_sum = 0.
        self.noise_min, self.noise_max = math.inf, -math.inf

    def forward(self, x):
        assert x.device.type == 'cpu' and x.dtype == torch.float32
        y = torch.nn.functional.gelu(x, approximate='none')
        noise = (torch.rand(x.shape, dtype=torch.float64, generator=self.generator)*2-1)*self.epsilon
        result = (y.double()+noise).float()
        self.calls += 1
        self.elements += x.numel()
        self.low = min(self.low,float(x.min())); self.high=max(self.high,float(x.max()))
        # Distribution check samples the first 64 scalar noises per call only.
        sample=noise.reshape(-1)[:64]
        self.sample_count += sample.numel()
        self.noise_sum += float(sample.sum()); self.noise_abs_sum += float(sample.abs().sum())
        self.noise_square_sum += float(sample.square().sum())
        self.noise_min=min(self.noise_min,float(sample.min()));self.noise_max=max(self.noise_max,float(sample.max()))
        return result

def prepare(out):
    out.mkdir(parents=True,exist_ok=False)
    ref=runner.DEFAULT_REFERENCE;hashes=read(ref/'artifact_hashes.json')
    names=['token_ids.json','baseline_erf.json','manifest.json','run_model.py']
    for name in names:
        assert runner.sha(ref/name)==hashes[name]
        shutil.copy2(ref/name,out/('reference_'+name))
    shutil.copy2(Path(__file__),out/Path(__file__).name)
    shutil.copy2(runner.HERE/'run.py',out/'runner_source.py')
    cases=[dict(id=f'RN{p}',power=p,epsilon=10.**(-p),seed=SEED) for p in [1,2,3]]
    plan=dict(cases=cases,reference=str(ref),reference_hashes={n:runner.sha(ref/n) for n in names},
              formula='float32(float64(torch GELU approximate=none(x)) + Uniform[-epsilon,+epsilon))',
              scope='Every scalar GELU output, all x, all 12 layers, all input positions',
              layer_seed='20261104 + 100003*layer_index',independent_pseudorandom_scalar_draws=True,
              common_random_numbers_across_epsilon=True,repetitions=1,
              model='GPT-2',dataset='WikiText-2 raw test',paragraphs=2185,scored_tokens=113711,
              max_tokens=64,batch_size=1,threads=4,quantization=False,attention='eager',
              model_dtype='float32',noise_and_addition_dtype='float64',activation_output_dtype='float32',
              top1='Each paragraph last-position argmax vs exact erf GELU',
              relative_ppl='100*(candidate_ppl/baseline_ppl-1)',
              epsilon_definition='Maximum noise magnitude, not mean magnitude; expected absolute noise = epsilon/2',
              source_sha256=runner.sha(Path(__file__)),runner_sha256=runner.sha(runner.HERE/'run.py'),
              request='User selected uniform random noise and requested quick completion; one full run per epsilon')
    runner.save(out/'plan.json',plan);(out/'plan.sha256').write_text(runner.sha(out/'plan.json')+'\n')
    for name in ['baseline_control']+[c['id'] for c in cases]:(out/name).mkdir()

def initialize(output):
    global OUT,PLAN,MODEL,ENCODED,BASELINE,SOURCE
    OUT=Path(output);PLAN=read(OUT/'plan.json');ref=Path(PLAN['reference'])
    assert runner.sha(OUT/'plan.json')==(OUT/'plan.sha256').read_text().strip()
    assert runner.sha(Path(__file__))==PLAN['source_sha256']
    assert runner.sha(runner.HERE/'run.py')==PLAN['runner_sha256']
    for name,digest in PLAN['reference_hashes'].items():assert runner.sha(ref/name)==digest
    manifest=read(ref/'manifest.json')
    assert torch.__version__==manifest['torch'] and __import__('transformers').__version__==manifest['transformers']
    torch.set_num_threads(4);torch.set_num_interop_threads(1)
    torch.manual_seed(0);torch.use_deterministic_algorithms(True)
    MODEL=GPT2LMHeadModel.from_pretrained(runner.verified_model_path(manifest),local_files_only=True,attn_implementation='eager').eval()
    MODEL.requires_grad_(False)
    ids=read(ref/'token_ids.json');BASELINE=read(ref/'baseline_erf.json')
    assert len(ids)==2185 and sum(len(x)-1 for x in ids)==113711
    ENCODED=[dict(input_ids=torch.tensor([x]),attention_mask=torch.ones((1,len(x)),dtype=torch.long)) for x in ids]
    SOURCE=runner.load_module(ref/'run_model.py','random_error_reference')

def evaluate(case):
    exp=OUT/case['id'];SOURCE.HERE=exp
    if case['id']=='baseline_control':
        result,_=SOURCE.evaluate(MODEL,ENCODED,None,None,None,None)
        assert result['samples']==BASELINE['samples'] and result['ppl']==BASELINE['ppl']
        runner.save(exp/'validation.json',dict(passed=True,all_2185_samples_bitwise_reproduced=True))
        return dict(id=case['id'],ppl=result['ppl'])
    epsilon=case['epsilon']
    points=torch.tensor([-100.,-64.,-4.,-2.,-1.,0.,1.,2.,64.,100.])
    actual=NoisyGELU(epsilon,0)(points)
    gen=torch.Generator().manual_seed(SEED)
    noise=(torch.rand(points.shape,dtype=torch.float64,generator=gen)*2-1)*epsilon
    exact=torch.nn.functional.gelu(points,approximate='none').numpy()
    expected=np.array([np.float32(float(v)+float(n)) for v,n in zip(exact,noise)])
    assert np.array_equal(actual.numpy(),expected)
    assert torch.equal(NoisyGELU(epsilon,0)(points),actual)
    assert not torch.equal(NoisyGELU(epsilon,1)(points),actual)
    runner.save(exp/'kernel_validation.json',dict(passed=True,scalar_formula_checked=True,
                reproducible=True,different_layers_have_different_streams=True,noise=noise.tolist()))
    layers=iter(range(12))
    SOURCE.Hermite=lambda h,lib:NoisyGELU(epsilon,next(layers))
    result,_=SOURCE.evaluate(MODEL,ENCODED,1,(),None,[r['last_top1'] for r in BASELINE['samples']])
    (exp/'h1.json').rename(exp/'refined.json')
    acts=[b.mlp.act for b in MODEL.transformer.h]
    count=sum(a.sample_count for a in acts)
    stats=dict(sampled_scalar_noises=count,total_scalar_noises=sum(a.elements for a in acts),
               mean=sum(a.noise_sum for a in acts)/count,mean_absolute=sum(a.noise_abs_sum for a in acts)/count,
               mean_square=sum(a.noise_square_sum for a in acts)/count,
               min=min(a.noise_min for a in acts),max=max(a.noise_max for a in acts),
               expected_mean=0.,expected_mean_absolute=epsilon/2,expected_mean_square=epsilon**2/3)
    assert -epsilon<=stats['min']<=stats['max']<=epsilon
    assert abs(stats['mean'])<epsilon*.005 and abs(stats['mean_absolute']/(epsilon/2)-1)<.005
    assert abs(stats['mean_square']/(epsilon**2/3)-1)<.005
    runner.save(exp/'noise_sample_statistics.json',stats)
    assert math.exp(math.fsum(r['nll']*r['scored_tokens'] for r in result['samples'] if r['scored_tokens'])/113711)==result['ppl']
    assert result['paragraphs']==2185 and result['scored_tokens']==113711 and len(result['layer_audit'])==12
    assert [r['sample'] for r in result['samples']]==list(range(2185))
    row=dict(**case,**runner.summary(result,BASELINE,case['id']),seconds=result['seconds'])
    runner.save(exp/'result.json',row)
    runner.save(exp/'audit_validation.json',dict(passed=True,full_loss_recomputed=True,
                all_layers_and_elements_counted=True,noise_distribution_sample_checked=True))
    print('DONE '+json.dumps(row),flush=True)
    return row

def report(out):
    plan=read(out/'plan.json');assert read(out/'baseline_control/validation.json')['passed']
    baseline=read(out/'baseline_control/baseline_erf.json');rows=[]
    for c in plan['cases']:
        exp=out/c['id'];assert read(exp/'audit_validation.json')['passed']
        r=read(exp/'refined.json')
        assert r['ppl']==math.exp(math.fsum(s['nll']*s['scored_tokens'] for s in r['samples'] if s['scored_tokens'])/113711)
        row=read(exp/'result.json')
        assert row['matching_paragraphs']==sum(a['last_top1']==b['last_top1'] for a,b in zip(r['samples'],baseline['samples']))
        rows.append(row)
    runner.save(out/'results.json',rows)
    with (out/'comparison.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    lines=['每次 GELU 輸出加入均勻隨機誤差：完整 GPT-2 實測','',
           '12層每個輸出各自加入 Uniform[−ε,+ε]；每組一次、相同亂數起點20261104。',
           '全部2,185段、113,711個計分位置；top-1 match為每段最後位置。',
           f'精確 erf GELU PPL = {baseline["ppl"]:.14f}，已全量重跑逐段重現。','',
           '| 誤差上限 ε | top-1 match | PPL | 相對 PPL |','|---|---:|---:|---:|']
    for r in rows:
        power={1:'¹',2:'²',3:'³'}[r['power']]
        lines.append(f'| 10⁻{power} | {r["matching_paragraphs"]}/2185（{r["last_token_top1_match_pct"]:.4f}%） | {r["ppl"]:.8f} | {r["delta_ppl_pct"]:+.8f}% |')
    lines += ['', '相對PPL = 100×(本組PPL/精確PPL−1)。ε是最大幅度，平均絕對加入量約為ε/2。',
              '每組只跑一次，不代表所有亂數結果；不是所有同誤差上限近似公式的保證。',
              '從float32精確GELU輸出，以float64產生並加入雜訊，再轉回float32；實際輸出差另含捨入。']
    (out/'RESULTS.md').write_text('\n'.join(lines)+'\n')
    runner.save(out/'completion.json',dict(passed=True,cases=3,repetitions=1,full_baseline_reproduced=True))
    runner.save(out/'artifact_hashes.json',{str(p.relative_to(out)):runner.sha(p) for p in out.rglob('*') if p.is_file() and p.name!='artifact_hashes.json'})
    print('\n'.join(lines),flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('output',type=Path);p.add_argument('--workers',type=int,default=3)
    args=p.parse_args();out=args.output.resolve()
    if not out.exists():prepare(out)
    tasks=[dict(id='baseline_control')]+read(out/'plan.json')['cases']
    tasks=[c for c in tasks if not (out/c['id']/('validation.json' if c['id']=='baseline_control' else 'audit_validation.json')).exists()]
    with ProcessPoolExecutor(max_workers=args.workers,mp_context=multiprocessing.get_context('spawn'),initializer=initialize,initargs=(str(out),)) as pool:
        fs=[pool.submit(evaluate,c) for c in tasks]
        for f in as_completed(fs):print('VERIFIED '+f.result()['id'],flush=True)
    report(out)

if __name__=='__main__':main()
