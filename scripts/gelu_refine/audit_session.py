"""Independent checks for a fresh full-session recomputation."""
import argparse,json,math
from pathlib import Path
import numpy as np
import mpmath as mp
import torch
from transformers import GPT2LMHeadModel
from huggingface_hub import snapshot_download
import run as runner
from audit import Direct

def main():
    p=argparse.ArgumentParser();p.add_argument('output',type=Path);args=p.parse_args();out=args.output.resolve()
    manifest=json.loads((out/'manifest.json').read_text());assert manifest['status']=='complete' and manifest['historical_results_reused'] is False
    baseline=json.loads((out/'baseline_erf.json').read_text());ids=json.loads((out/'token_ids.json').read_text());rows=json.loads((out/'results.json').read_text())
    assert len(ids)==2185 and sum(len(x)-1 for x in ids)==113711
    nll=math.fsum(r['nll']*r['scored_tokens'] for r in baseline['samples'] if r['scored_tokens'])/113711;assert math.exp(nll)==baseline['ppl']
    expected={'h2':[-2,0,2],'center_interval1':[-2,-1,0,1,2],'negative_step1':[-2,-1.5,-1,0,1,2],'negative_step2':[-2,-1.5,-1,-.5,0,1,2],'symmetric_outer':[-2,-1.5,-1,0,1,1.5,2],'symmetric_full':list(np.arange(-2,2.1,.5))}
    results={}
    for metric in rows[1:]:
        name=metric['condition'];directory=out/name;result=json.loads((directory/'inference.json').read_text());nodes=np.load(directory/'coefficients.npz')['nodes']
        assert np.array_equal(nodes[(nodes>=-2)&(nodes<=2)],expected[name]);assert np.array_equal(nodes[(nodes<-2)|(nodes>2)],np.arange(-64,66,2)[(np.arange(-64,66,2)<-2)|(np.arange(-64,66,2)>2)])
        samples=result['samples'];assert [r['sample'] for r in samples]==list(range(2185));assert [r['scored_tokens'] for r in samples]==[len(x)-1 for x in ids]
        nll=math.fsum(r['nll']*r['scored_tokens'] for r in samples if r['scored_tokens'])/113711
        matches=sum(a['last_top1']==b['last_top1'] for a,b in zip(samples,baseline['samples']))
        assert math.exp(nll)==result['ppl']==metric['ppl']
        assert matches==result['matching_paragraphs']==metric['matching_paragraphs']
        assert metric['last_token_top1_match_pct']==100*matches/2185
        assert metric['delta_ppl_pct']==100*(result['ppl']/baseline['ppl']-1)
        assert len(result['layer_audit'])==12
        for layer in result['layer_audit']:
            assert layer['calls']==2185 and layer['elements']==sum(map(len,ids))*3072 and -64<=layer['input_min']<=layer['input_max']<=64
        assert json.loads((directory/'kernel_validation.json').read_text())['passed']
        results[name]=dict(metric_recomputed=True,requested_grid_verified=True,all_12_layers_verified=True)
    cells=json.loads((out/'integration_validation.json').read_text())['cells'];errors=[]
    with mp.workdps(75):
        for row in cells:
            a,b=mp.mpf(row['left']),mp.mpf(row['right']);h=b-a
            f=lambda x:x*mp.erfc(-x/mp.sqrt(2))/2
            ya,yb,ma,mb=f(a),f(b),mp.diff(f,a),mp.diff(f,b)
            def residual(x):
                t=(x-a)/h;u=1-t
                return f(x)-(u*u*(1+2*t)*ya+t*u*u*h*ma+t*t*(3-2*t)*yb-t*t*u*h*mb)
            cuts=[a];xs=[a+h*i/128 for i in range(1,128)]
            for l,r in zip(xs,xs[1:]):
                if residual(l)*residual(r)<0:
                    for _ in range(200):
                        m=(l+r)/2
                        if residual(l)*residual(m)>0:l=m
                        else:r=m
                    cuts.append((l+r)/2)
            cuts.append(b)
            oracle=mp.fsum(mp.quad(lambda x:abs(residual(x)),[l,r]) for l,r in zip(cuts,cuts[1:]))/h
            error=abs(oracle-mp.mpf(row['uniform_interval_mae']))/oracle;assert error<mp.mpf('1e-35');errors.append(float(error))
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
    model=GPT2LMHeadModel.from_pretrained(snapshot_download('gpt2',local_files_only=True),local_files_only=True,attn_implementation='eager').eval();model.requires_grad_(False)
    probes={}
    with torch.inference_mode():
        for name in ['baseline_erf']+list(expected):
            if name=='baseline_erf':sample_rows=baseline['samples'];act=torch.nn.GELU(approximate='none')
            else:sample_rows=json.loads((out/name/'inference.json').read_text())['samples'];act=Direct(np.load(out/name/'coefficients.npz')['nodes'])
            for block in model.transformer.h:block.mlp.act=act
            checks=[]
            for i in [0,1,100,500,967,1000,2184]:
                x=torch.tensor([ids[i]]);logits=model(input_ids=x,attention_mask=torch.ones_like(x),use_cache=False).logits
                top=int(logits[0,-1].argmax());assert top==sample_rows[i]['last_top1']
                loss=None if len(ids[i])==1 else float(torch.nn.functional.cross_entropy(logits[:,:-1].reshape(-1,logits.shape[-1]),x[:,1:].reshape(-1)))
                diff=0 if loss is None else abs(loss-sample_rows[i]['nll']);assert diff<5e-5;checks.append(dict(sample=i,top1_equal=True,nll_difference=diff))
            probes[name]=checks
    runner.save(out/'audit_validation.json',dict(passed=True,baseline='fresh erf GELU',conditions=results,independent_integrated_cells=len(cells),max_relative_integral_difference=max(errors),independent_model_probes=probes,total_independent_probes=sum(map(len,probes.values()))))
    print('FRESH SESSION AUDIT PASSED',flush=True)
if __name__=='__main__':main()
