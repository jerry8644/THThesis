"""Sealed controls and a frozen candidate on unused WikiText validation paragraphs."""
import argparse,contextlib,ctypes,json,math,shutil,subprocess
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from transformers import GPT2LMHeadModel,GPT2Tokenizer
import run as runner
from audit import Direct
p=argparse.ArgumentParser();p.add_argument('output',type=Path);p.add_argument('--candidate',type=Path);a=p.parse_args();out=a.output.resolve();held=out/'heldout';held.mkdir(exist_ok=True)
rm=json.loads((runner.DEFAULT_REFERENCE/'manifest.json').read_text());modelpath=runner.verified_model_path(rm);torch.set_num_threads(4);torch.manual_seed(0);torch.use_deterministic_algorithms(True)
assert torch.__version__==rm['torch'] and __import__('transformers').__version__==rm['transformers']
if not (held/'data_manifest.json').exists():
    provenance=json.loads((out/'data/provenance.json').read_text());raw=Path(provenance['local_file']);assert runner.sha(raw)==provenance['sha256']
    tokenizer=GPT2Tokenizer.from_pretrained(modelpath,local_files_only=True)
    original_texts={s.strip() for s in Path(rm['dataset_path']).read_text().splitlines() if s.strip() and not(s.strip().startswith('=') and s.strip().endswith('='))}
    original_ids={tuple(x) for x in json.loads((runner.DEFAULT_REFERENCE/'token_ids.json').read_text())}
    rows=pd.read_parquet(raw)['text'].tolist();texts=[s.strip() for s in rows if s.strip() and not(s.strip().startswith('=') and s.strip().endswith('='))];ids=[];kept=[];removed=0
    for text in texts:
        tokens=tokenizer(text,truncation=True,max_length=64)['input_ids']
        if text in original_texts or tuple(tokens) in original_ids:removed+=1;continue
        assert tokens;ids.append(tokens);kept.append(text)
    assert len(ids)>500 and not (set(map(tuple,ids)) & original_ids)
    runner.save(held/'token_ids.json',ids);runner.save(held/'texts.json',kept)
    runner.save(held/'data_manifest.json',dict(dataset='WikiText-2 raw validation',repository=provenance['repository'],revision=provenance['revision'],raw_sha256=runner.sha(raw),paragraphs=len(ids),scored_tokens=sum(len(x)-1 for x in ids),removed_test_text_or_token_overlap=removed,maximum_tokens_per_paragraph=64,token_ids_sha256=runner.sha(held/'token_ids.json'),texts_sha256=runner.sha(held/'texts.json'),no_overlap_with_search_tokens=True,model_files=rm['model_files']))
dm=json.loads((held/'data_manifest.json').read_text());assert runner.sha(held/'token_ids.json')==dm['token_ids_sha256'];ids=json.loads((held/'token_ids.json').read_text());encoded=[dict(input_ids=torch.tensor([x]),attention_mask=torch.ones((1,len(x)),dtype=torch.long)) for x in ids]
if a.candidate:
    freeze=json.loads((out/'candidate_freeze.json').read_text());assert runner.sha(out/'candidate_freeze.json')==(out/'candidate_freeze.sha256').read_text().split()[0];candidate=a.candidate.resolve();assert freeze['directory']==str(candidate);assert freeze['coefficients_sha256']==runner.sha(candidate/'coefficients.npz');cases=[('candidate',candidate)]
else:
    assert not (held/'controls_complete.json').exists();cases=[('baseline_erf',None)]+[(v,runner.ROOT/'output/gelu-b0-uniform-fine-2026-10-06'/v) for v in ['U2','U3','U4']]
shutil.copy2(runner.HERE/'native.cpp',held/'native.cpp');subprocess.run(['clang++','-std=c++17','-O3','-fno-fast-math','-ffp-contract=off','-dynamiclib',str(held/'native.cpp'),'-o',str(held/'hermite.dylib')],check=True)
lib=ctypes.CDLL(str(held/'hermite.dylib'));lib.hermite.argtypes=[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_size_t,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_int,ctypes.c_void_p];lib.hermite.restype=ctypes.c_int
helper=runner.load_module(runner.DEFAULT_REFERENCE/'run_model.py','heldout_original_evaluator');model=GPT2LMHeadModel.from_pretrained(modelpath,local_files_only=True,attn_implementation='eager').eval();model.requires_grad_(False)
for name,directory in cases:
    dest=held/name;assert not dest.exists();dest.mkdir();helper.HERE=dest;baseline=None if name=='baseline_erf' else json.loads((held/'baseline_erf/result.json').read_text());tops=None if baseline is None else [x['last_top1'] for x in baseline['samples']]
    runner.save(held/'progress.json',dict(status='running',current_case=name,completed=[v for v,_ in cases if (held/v/'validation.json').exists()],scores_sealed_until_candidate_freeze=True))
    print(name,'started (scores sealed)',flush=True)
    if directory:
        hashes=json.loads((directory/'artifact_hashes.json').read_text());assert runner.sha(directory/'coefficients.npz')==hashes['coefficients.npz'];c=np.load(directory/'coefficients.npz');nodes=c['nodes'];coeff=(c['values'],c['cell_slopes']);h=1.;helper.Hermite=lambda *unused:runner.Hermite(nodes,*coeff,lib)
        runner.save(dest/'kernel_validation.json',runner.validate(nodes,coeff,lib,helper))
    else:h=None;coeff=None
    with (dest/'inference.log').open('w') as log,contextlib.redirect_stdout(log):result,_=helper.evaluate(model,encoded,h,coeff,lib,tops)
    produced=dest/('baseline_erf.json' if h is None else 'h1.json');produced.rename(dest/'result.json')
    assert result['paragraphs']==dm['paragraphs'] and result['scored_tokens']==dm['scored_tokens']
    recomputed=math.exp(math.fsum(x['nll']*x['scored_tokens'] for x in result['samples'] if x['scored_tokens'])/dm['scored_tokens']);assert recomputed==result['ppl']
    probes=[]
    if directory:
        for block in model.transformer.h:block.mlp.act=Direct(nodes)
        with torch.inference_mode():
            for i in sorted(set([0,1,100,500,len(ids)//2,len(ids)-1])):
                e=encoded[i];logits=model(**e,use_cache=False).logits;assert int(logits[0,-1].argmax())==result['samples'][i]['last_top1']
                loss=None if len(ids[i])<2 else float(torch.nn.functional.cross_entropy(logits[:,:-1].reshape(-1,logits.shape[-1]),e['input_ids'][:,1:].reshape(-1)))
                diff=0 if loss is None else abs(loss-result['samples'][i]['nll']);assert diff<5e-5;probes.append(dict(sample=i,loss_difference=diff))
    runner.save(dest/'configuration.json',dict(id=name,coefficient_directory=str(directory) if directory else None,evaluator_h_field_is_label_only=True,actual_uniform_width=float(np.diff(nodes)[0]) if directory and np.all(np.diff(nodes)==np.diff(nodes)[0]) else None,node_count=len(nodes) if directory else None,exact_erf_baseline=directory is None))
    runner.save(dest/'validation.json',dict(passed=True,full_saved_losses_recomputed=True,independent_direct_model_probes=probes,all_layer_call_and_element_counts_checked=bool(directory),coefficients_source=str(directory) if directory else 'exact torch GELU',coefficients_sha256=runner.sha(directory/'coefficients.npz') if directory else None,token_ids_sha256=dm['token_ids_sha256'],result_sha256=runner.sha(dest/'result.json')))
    print(name,'complete (scores sealed)',flush=True)
if a.candidate:
    baseline=json.loads((held/'baseline_erf/result.json').read_text());metrics={}
    for name in ['candidate','U2','U3','U4']:
        r=json.loads((held/name/'result.json').read_text());assert json.loads((held/name/'validation.json').read_text())['passed'];metrics[name]=dict(ppl=r['ppl'],delta_ppl_pct=100*(r['ppl']/baseline['ppl']-1),matching_paragraphs=r['matching_paragraphs'],paragraphs=r['paragraphs'])
    winners=[v for v,n in [('U2',12),('U3',24),('U4',48)] if freeze['local_cells']<n and abs(metrics['candidate']['delta_ppl_pct'])<abs(metrics[v]['delta_ppl_pct'])]
    runner.save(held/'comparison.json',dict(baseline_ppl=baseline['ppl'],metrics=metrics,local_cells=freeze['local_cells'],winners=winners,candidate_frozen_before_heldout=True,no_retuning_after_heldout=True,all_three_targets_met=len(winners)==3))
else:runner.save(held/'controls_complete.json',dict(complete=True,cases=['baseline_erf','U2','U3','U4'],metrics_not_used_for_node_selection=True))
runner.save(held/'progress.json',dict(status='complete',mode='candidate' if a.candidate else 'controls',scores_sealed_until_candidate_freeze=not bool(a.candidate)))
print('Heldout evaluation complete.',flush=True)
