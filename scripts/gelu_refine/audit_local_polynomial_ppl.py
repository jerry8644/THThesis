"""Independent direct-power model probes and full-score audit of the local PPL table."""
import argparse
import json
import math
from pathlib import Path
import shutil
import torch
import local_polynomial_ppl as experiment

class Direct(torch.nn.Module):
    def __init__(self,c,horner=False):
        super().__init__();self.width=c['width'];self.c=torch.tensor(c['array'],dtype=torch.float64);self.horner=horner
    def forward(self,x):
        y=torch.nn.functional.gelu(x,approximate='none')
        mask=(x>=-4)&(x<=2);z=x[mask].double()
        j=torch.floor((z+4)/self.width).long().clamp(max=len(self.c)-1)
        t=(z-(-4+j*self.width))/self.width
        if self.horner:
            value=self.c[j,-1]
            for k in range(self.c.shape[1]-2,-1,-1):value=value*t+self.c[j,k]
        else:value=sum(self.c[j,k]*t.pow(k) for k in range(self.c.shape[1]))
        y[mask]=value.float()
        return y

@torch.inference_mode()
def main(out):
    experiment.init(str(out))
    plan=experiment.PLAN;checks=[]
    for case in plan['cases']:
        exp=out/case['id'];result=experiment.read(exp/'refined.json')
        assert experiment.runner.sha(exp/'coefficients.json')==case['coefficients_sha256']
        samples=result['samples']
        assert [s['scored_tokens'] for s in samples]==[e['input_ids'].numel()-1 for e in experiment.ENCODED]
        ppl=math.exp(math.fsum(s['scored_tokens']*s['nll'] for s in samples if s['scored_tokens'])/113711)
        row=experiment.read(exp/'result.json')
        assert ppl==row['ppl']
        assert 100*(ppl/experiment.BASELINE['ppl']-1)==row['relative_ppl_pct']
        c=experiment.coefficients(exp);probes=[]
        for i in [0,100,1000]:
            encoded=experiment.ENCODED[i]
            for block in experiment.MODEL.transformer.h:block.mlp.act=experiment.Approx(c,experiment.LIB)
            actual=experiment.MODEL(**encoded,use_cache=False).logits
            def nll(logits):
                return float(torch.nn.functional.cross_entropy(logits[:,:-1].contiguous().view(-1,logits.shape[-1]),encoded['input_ids'][:,1:].reshape(-1)))
            assert nll(actual)==samples[i]['nll']
            for block in experiment.MODEL.transformer.h:block.mlp.act=Direct(c)
            direct=experiment.MODEL(**encoded,use_cache=False).logits
            delta=abs(nll(direct)-samples[i]['nll'])
            logit_delta=float((actual-direct).abs().max())
            assert delta<=2e-6,(case['id'],i,delta)
            for block in experiment.MODEL.transformer.h:block.mlp.act=Direct(c,horner=True)
            independent_horner=experiment.MODEL(**encoded,use_cache=False).logits
            assert torch.equal(actual,independent_horner),(case['id'],i,'Independent Horner differs')
            probes.append(dict(sample=i,native_saved_score_bitwise_equal=True,independent_torch_horner_logits_bitwise_equal=True,
                               direct_power_nll_difference=delta,max_logit_difference=logit_delta,
                               direct_power_exceeds_initial_logit_diagnostic=logit_delta>1e-4))
        check=dict(id=case['id'],all_passed=True,full_ppl_recalculated=True,independent_model_probes=probes)
        experiment.runner.save(exp/'independent_audit.json',check);checks.append(check)
        print(case['id'],'independent audit passed',flush=True)
    experiment.runner.save(out/'independent_audit.json',dict(all_passed=True,cases=checks))
    shutil.copy2(Path(__file__),out/Path(__file__).name)
    log=Path('/tmp/gelu-local-polynomial-ppl-2026-11-02.log')
    if log.exists():shutil.copy2(log,out/'execution.log')
    experiment.runner.save(out/'artifact_hashes.json',{str(p.relative_to(out)):experiment.runner.sha(p) for p in out.rglob('*') if p.is_file() and p.name!='artifact_hashes.json'})

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('output',type=Path)
    main(p.parse_args().output.resolve())
