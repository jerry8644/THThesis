"""Frozen B-only channel selection; shared train-fitted lines; full test/validation."""
import argparse
import ctypes
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import time
import urllib.request

import numpy as np
import pandas as pd
import torch
from transformers import GPT2LMHeadModel, GPT2Tokenizer
import run as runner

ROOT=runner.ROOT
REF=runner.DEFAULT_REFERENCE
HELD=ROOT/'output/gelu-u1-strategy-replication-2026-10-27/heldout'
SEED=20261104
NCHANNEL=3072
WIDTH=.5

def read(p): return json.loads(Path(p).read_text())
def save(p,v): runner.save(Path(p),v)

def load_model():
    manifest=read(REF/'manifest.json')
    assert torch.__version__==manifest['torch']
    assert __import__('transformers').__version__==manifest['transformers']
    torch.set_num_threads(4)
    torch.manual_seed(0)
    torch.use_deterministic_algorithms(True)
    model=GPT2LMHeadModel.from_pretrained(runner.verified_model_path(manifest),local_files_only=True,attn_implementation='eager').eval()
    model.requires_grad_(False)
    for block in model.transformer.h: block.mlp.act=torch.nn.GELU(approximate='none')
    return model

def encoding(tokens):
    return dict(input_ids=torch.tensor([tokens]),attention_mask=torch.ones((1,len(tokens)),dtype=torch.long))

def prepare(out):
    out.mkdir(parents=True,exist_ok=False)
    (out/'data').mkdir()
    for name in ['b_weight_linearization.py','b_weight_linearization_native.cpp']:
        shutil.copy2(Path(__file__).parent/name,out/name)
    revision='b08601e04326c79dfdd32d625aee71d232d685c3'
    url=f'https://huggingface.co/datasets/Salesforce/wikitext/resolve/{revision}/wikitext-2-raw-v1/train-00000-of-00001.parquet'
    raw=out/'data/train.parquet'
    urllib.request.urlretrieve(url,raw)
    save(out/'data/provenance.json',dict(url=url,revision=revision,sha256=runner.sha(raw)))
    test=read(REF/'token_ids.json');valid=read(HELD/'token_ids.json')
    dm=read(HELD/'data_manifest.json')
    assert runner.sha(HELD/'token_ids.json')==dm['token_ids_sha256']
    assert len(test)==2185 and len(valid)==1841
    forbidden=set(map(tuple,test))|set(map(tuple,valid))
    tokenizer=GPT2Tokenizer.from_pretrained(runner.verified_model_path(read(REF/'manifest.json')),local_files_only=True)
    rows=[s.strip() for s in pd.read_parquet(raw)['text'].tolist() if s.strip() and not(s.strip().startswith('=') and s.strip().endswith('='))]
    rng=np.random.default_rng(SEED);indices=rng.permutation(len(rows))
    calibration=[];source_rows=[];seen=set()
    for index in indices:
        ids=tokenizer(rows[int(index)],truncation=True,max_length=64)['input_ids']
        key=tuple(ids)
        if len(ids)<2 or key in forbidden or key in seen: continue
        calibration.append(ids);source_rows.append(int(index));seen.add(key)
        if len(calibration)==256: break
    assert len(calibration)==256
    for name,ids in [('calibration',calibration),('test',test),('validation',valid)]:save(out/f'data/{name}_tokens.json',ids)
    save(out/'data/calibration_selection.json',dict(seed=SEED,paragraphs=256,filtered_text_indices=source_rows,no_token_sequence_overlap=True,fit_target='exact erf GELU on exact-model activations'))
    cases=[dict(id='exact_erf',mode='exact',count=0),dict(id='all_hermite',mode='hermite',count=0)]
    for count in [48,192,384,768,1536]:cases.append(dict(id=f'lowB_{count}',mode='lowB',count=count))
    for seed in [11,22,33]:cases.append(dict(id=f'random_{seed}_768',mode='random',count=768,seed=seed))
    cases.append(dict(id='highB_768',mode='highB',count=768))
    plan=dict(created_date='2026-11-04',scope=[-64,64],out_of_range='fail; no silent clamping',
        user_scope='complete activation range',importance='sqrt(sum_j c_proj.weight[i,j]^2), computed float64; ascending, ties by channel index',
        selection='same count in each of all 12 layers; independent candidates from original weights',
        affine_fit='per-channel least squares exact GELU = alpha*x+beta, exact model train activations; all candidates share fit',
        calibration_paragraphs=256,hermite_interval=.5,model_dtype='float32',activation_intermediate='float64',quantized=False,
        test_paragraphs=len(test),validation_paragraphs=len(valid),validation_note='not used in this fit; previously used in other studies',
        cases=cases,threads=4,batch_size=1,random_controls_at_fraction=.25,
        primary_comparisons='relative PPL, final-position top1 and same-input projected error; relative to exact erf and full Hermite',
        no_predefined_acceptability_threshold=True,proof_claim='actual Hermite operation counts only; no proof timing inferred',
        reference_hashes={str(p):runner.sha(p) for p in [REF/'manifest.json',REF/'baseline_erf.json',REF/'token_ids.json',HELD/'baseline_erf/result.json',HELD/'token_ids.json']},
        data_hashes={p.name:runner.sha(p) for p in (out/'data').glob('*.json')})
    save(out/'plan.json',plan);(out/'plan.sha256').write_text(runner.sha(out/'plan.json')+'\n')
    print('PREPARED frozen design',flush=True)

def calibrate(out):
    plan=read(out/'plan.json');assert runner.sha(out/'plan.json')==(out/'plan.sha256').read_text().strip()
    assert not (out/'freeze.json').exists()
    model=load_model();stats=np.zeros((12,6,NCHANNEL),dtype=np.float64)
    handles=[]
    def hook(layer):
        def capture(module,args,output):
            x=args[0].detach().reshape(-1,NCHANNEL).double().numpy()
            y=output.detach().reshape(-1,NCHANNEL).double().numpy()
            stats[layer,0]+=x.shape[0]
            stats[layer,1]+=x.sum(0);stats[layer,2]+=y.sum(0)
            stats[layer,3]+=(x*x).sum(0);stats[layer,4]+=(x*y).sum(0);stats[layer,5]+=(y*y).sum(0)
        return capture
    for layer,block in enumerate(model.transformer.h):handles.append(block.mlp.act.register_forward_hook(hook(layer)))
    ids=read(out/'data/calibration_tokens.json')
    with torch.inference_mode():
        for i,tokens in enumerate(ids):
            model(**encoding(tokens),use_cache=False)
            if i%64==0:print(f'CALIBRATION {i+1}/{len(ids)}',flush=True)
    for h in handles:h.remove()
    n,sx,sy,sxx,sxy,syy=[stats[:,i] for i in range(6)]
    variance=sxx-sx*sx/n
    assert (variance>1e-12).all()
    alpha=(sxy-sx*sy/n)/variance;beta=(sy-alpha*sx)/n
    weights=np.stack([b.mlp.c_proj.weight.detach().double().numpy() for b in model.transformer.h])
    assert weights.shape==(12,3072,768)
    importance=np.sqrt((weights*weights).sum(2))
    np.savez(out/'affine_and_importance.npz',alpha=alpha,beta=beta,importance=importance,calibration_sufficient_statistics=stats)
    masks={}
    for case in plan['cases']:
        keep=np.ones((12,NCHANNEL),dtype=np.uint8)
        for layer in range(12):
            if case['mode']=='lowB':order=np.lexsort((np.arange(NCHANNEL),importance[layer]))
            elif case['mode']=='highB':order=np.lexsort((np.arange(NCHANNEL),-importance[layer]))
            elif case['mode']=='random':order=np.random.default_rng(np.random.SeedSequence([SEED,case['seed'],layer])).permutation(NCHANNEL)
            else:order=np.arange(NCHANNEL)
            keep[layer,order[:case['count']]]=0
        masks[case['id']]=keep
        assert np.all((keep==0).sum(1)==case['count'])
    np.savez(out/'masks.npz',**masks)
    helper=runner.load_module(REF/'run_model.py','b_weight_reference')
    values,slopes=helper.coefficients(.5)
    np.savez(out/'hermite.npz',values=values,slopes=slopes)
    flags=['-std=c++17','-O3','-fno-fast-math','-ffp-contract=off','-dynamiclib']
    subprocess.run(['clang++',*flags,str(out/'b_weight_linearization_native.cpp'),'-o',str(out/'channel.dylib')],check=True)
    freeze=dict(plan_sha256=runner.sha(out/'plan.json'),files={name:runner.sha(out/name) for name in ['affine_and_importance.npz','masks.npz','hermite.npz','b_weight_linearization.py','b_weight_linearization_native.cpp','channel.dylib']},fit_not_selected_on_test_or_validation=True)
    save(out/'freeze.json',freeze);(out/'freeze.sha256').write_text(runner.sha(out/'freeze.json')+'\n')
    print('FROZEN shared lines, weights, masks, and source',flush=True)

class ChannelGELU(torch.nn.Module):
    def __init__(self,keep,alpha,beta,values,slopes,lib):
        super().__init__()
        self.keep=np.ascontiguousarray(keep,dtype=np.uint8)
        self.alpha=np.ascontiguousarray(alpha);self.beta=np.ascontiguousarray(beta)
        self.values=values;self.slopes=slopes;self.lib=lib
        self.calls=self.elements=self.hermite_elements=self.affine_elements=0
        self.low=math.inf;self.high=-math.inf
    def forward(self,x):
        assert x.dtype==torch.float32 and x.device.type=='cpu' and x.shape[-1]==NCHANNEL
        x=x.contiguous();y=torch.empty_like(x);bounds=np.empty(2)
        status=self.lib.channel_gelu(x.data_ptr(),y.data_ptr(),x.numel(),NCHANNEL,self.keep.ctypes.data,self.alpha.ctypes.data,self.beta.ctypes.data,self.values.ctypes.data,self.slopes.ctypes.data,bounds.ctypes.data)
        assert status==0,'Nonfinite input or activation outside [-64,64]'
        self.calls+=1;self.elements+=x.numel()
        self.hermite_elements+=x.numel()//NCHANNEL*int(self.keep.sum())
        self.affine_elements+=x.numel()//NCHANNEL*int((self.keep==0).sum())
        self.low=min(self.low,float(bounds[0]));self.high=max(self.high,float(bounds[1]))
        return y

def assets(out):
    freeze=read(out/'freeze.json');assert runner.sha(out/'freeze.json')==(out/'freeze.sha256').read_text().strip()
    for name,digest in freeze['files'].items():assert runner.sha(out/name)==digest,name
    assert runner.sha(out/'plan.json')==freeze['plan_sha256']
    plan=read(out/'plan.json')
    for path,digest in plan['reference_hashes'].items():assert runner.sha(Path(path))==digest
    for name,digest in plan['data_hashes'].items():assert runner.sha(out/'data'/name)==digest
    lib=ctypes.CDLL(str(out/'channel.dylib'))
    lib.channel_gelu.argtypes=[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_size_t,ctypes.c_int]+[ctypes.c_void_p]*6
    lib.channel_gelu.restype=ctypes.c_int
    fit=np.load(out/'affine_and_importance.npz');h=np.load(out/'hermite.npz');masks=np.load(out/'masks.npz')
    return plan,fit,h,masks,lib

def modules(case,fit,h,masks,lib):
    if case['mode']=='exact':return [torch.nn.GELU(approximate='none') for _ in range(12)]
    return [ChannelGELU(masks[case['id']][i],fit['alpha'][i],fit['beta'][i],h['values'],h['slopes'],lib) for i in range(12)]

def set_acts(model,acts):
    for block,act in zip(model.transformer.h,acts):block.mlp.act=act

def evaluate(out,caseid,split):
    plan,fit,h,masks,lib=assets(out);case=next(c for c in plan['cases'] if c['id']==caseid)
    dest=out/split/caseid;dest.mkdir(parents=True,exist_ok=False)
    model=load_model();acts=modules(case,fit,h,masks,lib);set_acts(model,acts)
    ids=read(out/f'data/{split}_tokens.json')
    ref=read(REF/'baseline_erf.json' if split=='test' else HELD/'baseline_erf/result.json')
    rows=[];start=time.monotonic()
    with torch.inference_mode():
        for i,tokens in enumerate(ids):
            e=encoding(tokens);logits=model(**e,use_cache=False).logits
            assert torch.isfinite(logits).all()
            count=len(tokens)-1
            loss=None if count==0 else torch.nn.functional.cross_entropy(logits[:,:-1,:].contiguous().view(-1,logits.shape[-1]),e['input_ids'][:,1:].contiguous().view(-1)).item()
            row=dict(sample=i,scored_tokens=count,nll=loss,last_top1=logits[0,-1].argmax().item())
            if case['mode']=='exact':assert row==ref['samples'][i],(split,i,row,ref['samples'][i])
            rows.append(row)
            if i%400==0 or i==len(ids)-1:print(f'{split}/{caseid} {i+1}/{len(ids)} {time.monotonic()-start:.1f}s',flush=True)
    scored=sum(r['scored_tokens'] for r in rows)
    mean=math.fsum(r['nll']*r['scored_tokens'] for r in rows if r['scored_tokens'])/scored
    ppl=math.exp(mean);match=sum(a['last_top1']==b['last_top1'] for a,b in zip(rows,ref['samples']))
    audits=[]
    if case['mode']!='exact':
        expected=sum(map(len,ids))*NCHANNEL
        for i,act in enumerate(acts):
            assert act.calls==len(ids) and act.elements==expected
            assert act.affine_elements==sum(map(len,ids))*case['count']
            assert act.affine_elements+act.hermite_elements==expected
            audits.append(dict(layer=i,calls=act.calls,elements=act.elements,hermite_elements=act.hermite_elements,affine_elements=act.affine_elements,input_min=act.low,input_max=act.high))
    result=dict(case=case,split=split,ppl=ppl,mean_nll=mean,relative_ppl_pct=100*(ppl/ref['ppl']-1),matching_paragraphs=match,paragraphs=len(ids),scored_tokens=scored,seconds=time.monotonic()-start,affine_fraction=case['count']/NCHANNEL,layer_audit=audits,samples=rows)
    save(dest/'result.json',result)
    assert math.exp(math.fsum(r['nll']*r['scored_tokens'] for r in rows if r['scored_tokens'])/scored)==ppl
    save(dest/'validation.json',dict(passed=True,all_saved_losses_recomputed=True,all_layer_operation_counts_checked=case['mode']!='exact',full_baseline_exact_reproduction=case['mode']=='exact',result_sha256=runner.sha(dest/'result.json'),freeze_sha256=runner.sha(out/'freeze.json')))
    print('DONE '+json.dumps({k:result[k] for k in ['split','ppl','relative_ppl_pct','matching_paragraphs','affine_fraction']}),flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','calibrate','evaluate']);p.add_argument('output',type=Path);p.add_argument('--case');p.add_argument('--split',choices=['test','validation']);a=p.parse_args();out=a.output.resolve()
    if a.action=='prepare':prepare(out)
    elif a.action=='calibrate':calibrate(out)
    else:evaluate(out,a.case,a.split)

if __name__=='__main__': main()
