"""Supplement the accepted experiment with thesis-defined last-position Top1."""
import argparse, json, math, time, csv
from pathlib import Path
import numpy as np
import torch
from transformers import GPT2LMHeadModel
from huggingface_hub import snapshot_download
from run import CachedIntegerGELU, save, sha

@torch.inference_mode()
def main():
    p=argparse.ArgumentParser();p.add_argument('source',type=Path);args=p.parse_args()
    source=args.source.resolve();out=source/'top1';out.mkdir(exist_ok=False)
    manifest=json.loads((source/'manifest.json').read_text())
    assert torch.__version__==manifest['torch']
    assert __import__('transformers').__version__==manifest['transformers']
    hashes=json.loads((source/'artifact_hashes.json').read_text())
    for name in ['token_ids.json','baseline_erf.json','h1.json','h0.5.json','h0.25.json']+[f'h{h}/integer_outputs.npy' for h in ['1','0.5','0.25']]:
        assert sha(source/name)==hashes[name]
    torch.set_num_threads(4);torch.manual_seed(0);torch.use_deterministic_algorithms(True)
    modelpath=Path(snapshot_download('gpt2',local_files_only=True));assert modelpath.name==manifest['model_revision']
    for name,digest in manifest['model_files'].items():assert sha(modelpath/name)==digest
    model=GPT2LMHeadModel.from_pretrained(modelpath,local_files_only=True,attn_implementation='eager').eval();model.requires_grad_(False)
    ids=json.loads((source/'token_ids.json').read_text())
    encoded=[dict(input_ids=torch.tensor([row]),attention_mask=torch.ones((1,len(row)),dtype=torch.long)) for row in ids]
    assert len(ids)==2185 and sum(len(row)-1 for row in ids)==113711
    result_rows=[];reference=None
    for label in ['baseline_erf','h1','h0.5','h0.25']:
        previous=json.loads((source/(label+'.json')).read_text())
        values=None if label=='baseline_erf' else np.load(source/label/'integer_outputs.npy')
        for b in model.transformer.h:b.mlp.act=torch.nn.GELU(approximate='none') if values is None else CachedIntegerGELU(values)
        tops=[];losses=[];start=time.monotonic()
        for i,e in enumerate(encoded):
            logits=model(**e,use_cache=False).logits
            tops.append(logits[0,-1].argmax().item())
            n=e['input_ids'].numel()-1
            loss=None if not n else torch.nn.functional.cross_entropy(logits[:,:-1,:].contiguous().view(-1,logits.shape[-1]),e['input_ids'][:,1:].contiguous().view(-1),reduction='mean').item()
            assert loss==previous['samples'][i]['nll'],(label,i,loss,previous['samples'][i]['nll'])
            if n:losses.append(loss*n)
            if i%400==0 or i==len(ids)-1:print(f'{label}: {i+1}/{len(ids)}; {time.monotonic()-start:.1f}s',flush=True)
        assert math.exp(sum(losses)/113711)==previous['ppl']
        if values is not None:
            assert all(b.mlp.act.calls==2185 for b in model.transformer.h)
            assert all(b.mlp.act.elements==sum(map(len,ids))*3072 for b in model.transformer.h)
        tops=np.array(tops,dtype=np.int64);np.save(out/(label+'_last_top1.npy'),tops)
        if reference is None:reference=tops.copy()
        matched=int(np.count_nonzero(tops==reference))
        row=dict(condition=label,ppl=previous['ppl'],matching_paragraphs=matched,paragraphs=len(ids),last_token_top1_match_rate=matched/len(ids),last_token_top1_match_pct=100*matched/len(ids),differing_paragraphs=len(ids)-matched,all_saved_sample_nll_identical=True)
        result_rows.append(row);save(out/(label+'.json'),dict(**row,mismatch_sample_indices=np.flatnonzero(tops!=reference).tolist()))
        print(json.dumps(row),flush=True)
    save(out/'results.json',result_rows)
    with (out/'results.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(result_rows[0]));w.writeheader();w.writerows(result_rows)
    save(out/'validation.json',dict(all_passed=True,definition='last-position argmax match against same-run exact-erf baseline; one prediction per paragraph, including one-token paragraphs',source_manifest_sha256=sha(source/'manifest.json'),program_sha256=sha(Path(__file__)),all_8740_per_sample_nll_values_identical=True,model_files_verified=True,input_tokens_verified=True,all_layers_verified=True))
if __name__=='__main__':main()
