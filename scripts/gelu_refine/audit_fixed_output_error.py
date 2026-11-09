"""Check raw full-data metrics and independently rerun one paragraph per fixed offset."""
import argparse
import math
from pathlib import Path

import torch
from transformers import GPT2LMHeadModel
import run as runner
from fixed_output_error import read


class DirectFormula(torch.nn.Module):
    def __init__(self, delta):
        super().__init__()
        self.delta = torch.tensor(delta, dtype=torch.float64)

    def forward(self, x):
        return torch.add(torch.nn.functional.gelu(x, approximate='none').to(torch.float64), self.delta).to(x.dtype)


@torch.inference_mode()
def audit(out):
    plan=read(out/'plan.json')
    assert runner.sha(out/'plan.json')==(out/'plan.sha256').read_text().strip()
    assert runner.sha(out/'fixed_output_error.py')==plan['source_sha256']
    base=read(out/'baseline_control/baseline_erf.json')
    reference=read(out/'reference_baseline_erf.json')
    assert base['samples']==reference['samples'] and base['ppl']==reference['ppl']
    ids=read(out/'reference_token_ids.json')
    positions=sum(len(x)-1 for x in ids)
    expected_elements=sum(len(x) for x in ids)*3072
    assert positions==113711 and len(ids)==2185
    torch.set_num_threads(4);torch.set_num_interop_threads(1)
    torch.manual_seed(0);torch.use_deterministic_algorithms(True)
    model=GPT2LMHeadModel.from_pretrained(runner.verified_model_path(read(out/'reference_manifest.json')),
             local_files_only=True,attn_implementation='eager').eval()
    model.requires_grad_(False)
    checks=[]
    for case in plan['cases']:
        folder=out/case['id'];raw=read(folder/'refined.json');summary=read(folder/'result.json')
        assert read(folder/'audit_validation.json')['passed']
        assert [r['sample'] for r in raw['samples']]==list(range(2185))
        assert [r['scored_tokens'] for r in raw['samples']]==[len(x)-1 for x in ids]
        loss=math.fsum(r['nll']*r['scored_tokens'] for r in raw['samples'] if r['scored_tokens'])/positions
        assert math.exp(loss)==raw['ppl']==summary['ppl']
        matches=sum(a['last_top1']==b['last_top1'] for a,b in zip(raw['samples'],base['samples']))
        assert matches==raw['matching_paragraphs']==summary['matching_paragraphs']
        assert summary['delta_ppl_pct']==100*(raw['ppl']/base['ppl']-1)
        assert summary['last_token_top1_match_pct']==100*matches/2185
        assert len(raw['layer_audit'])==12
        assert all(a['calls']==2185 and a['elements']==expected_elements for a in raw['layer_audit'])
        for block in model.transformer.h:block.mlp.act=DirectFormula(case['delta'])
        tokens=torch.tensor([ids[0]])
        logits=model(input_ids=tokens,attention_mask=torch.ones_like(tokens),use_cache=False).logits
        actual_loss=torch.nn.functional.cross_entropy(logits[:,:-1,:].contiguous().view(-1,logits.shape[-1]),tokens[:,1:].contiguous().view(-1)).item()
        actual_top=int(logits[0,-1,:].argmax())
        assert actual_loss==raw['samples'][0]['nll'] and actual_top==raw['samples'][0]['last_top1']
        checks.append(dict(id=case['id'],delta=case['delta'],ppl=raw['ppl'],matches=matches,
                           all_raw_metrics_checked=True,one_paragraph_direct_formula_bitwise_match=True))
    runner.save(out/'additional_validation.json',dict(passed=True,checks=checks,
                baseline_all_samples_reproduced=True,all_12_layers_full_element_counts=True,
                direct_formula_samples_per_case=1,audit_source_sha256=runner.sha(Path(__file__))))
    print('PASS: six full-data metrics, all layer counts, and six direct-formula paragraph checks')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('output',type=Path)
    audit(p.parse_args().output.resolve())
