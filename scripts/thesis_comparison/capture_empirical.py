"""Exact full-data empirical absolute errors on shared baseline activations.

All candidates consume the very same per-layer arrays in one baseline replay.
No approximation feeds back into the model; this measures function error,
not approximate-model PPL. Every scalar is counted, without subsampling or
histogram approximation. Frozen output arrays use exact integer arithmetic.
"""
import argparse,ctypes,hashlib,json,math,shutil,sys,time
from pathlib import Path
import mpmath as mp
import numpy as np
from scipy.special import ndtr
import torch
import transformers.models.gpt2.modeling_gpt2 as gpt
from transformers import GPT2LMHeadModel

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'scripts/gelu_refine'))
import run as reference
from numerics import save

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())

def main(out):
    out=out.resolve();dest=out/'empirical';dest.mkdir(exist_ok=False)
    prep=read(out/'preparation.json');original=Path(prep['original'])
    ref=reference.DEFAULT_REFERENCE;manifest=read(ref/'manifest.json');hashes=read(ref/'artifact_hashes.json')
    for name in ['token_ids.json','baseline_erf.json']:assert sha(ref/name)==hashes[name]
    path=reference.verified_model_path(manifest);ids=read(ref/'token_ids.json');old=read(ref/'baseline_erf.json')['samples']
    oldranges=read(original/'ranges/ranges.json');assert len(ids)==oldranges['paragraphs']==2185
    chosen=read(original/'ranges/plan.json')['proof_sample']
    save(dest/'plan.json',dict(preparation_sha256=sha(out/'preparation.json'),tokens_sha256=sha(ref/'token_ids.json'),
        baseline_sha256=sha(ref/'baseline_erf.json'),model_files=manifest['model_files'],paragraphs=len(ids),layers=12,
        threads=4,source_sha256=sha(Path(__file__)),native_sha256=sha(out/'empirical_native.dylib'),
        metric=prep['metric'],exp_quantization=prep['exp_quantization'],all_candidates_same_arrays=True,
        scores_are_function_errors_not_approximate_model_PPL=True,prior_exp_heads_kept_as_diagnostics=True))
    (dest/'plan.sha256').write_text(sha(dest/'plan.json')+'\n')
    lib=ctypes.CDLL(str(out/'empirical_native.dylib'))
    lib.summarize.argtypes=[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_size_t,ctypes.c_void_p,
        ctypes.c_size_t,ctypes.c_size_t,ctypes.c_int64,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_void_p]
    lib.summarize.restype=ctypes.c_int
    groups={};states={}
    for kind in ['gelu','exp']:
        entries=[];tables=[];first=None
        for entry in prep['entries']:
            if entry['kind']!=kind:continue
            name=entry['id'];file=out/'cases'/(name+'.json');output=out/'cases'/(name+'_outputs.npy')
            assert sha(file)==entry['case_sha256'] and sha(output)==entry['outputs_sha256']
            current=read(file)['cells'][0]['left']
            if first is None:first=current
            else:assert first==current
            entries.append(dict(**entry,diagnostic_old_head=False));tables.append(np.load(output))
        if kind=='exp':
            for entry in prep['entries']:
                if not entry['fixed_head']:continue
                entries.append({**entry,'id':entry['id']+'__old_head','diagnostic_old_head':True})
                tables.append(np.load(original/(entry['id']+'_outputs.npy')))
        table=np.ascontiguousarray(np.stack(tables),dtype=np.int64)
        groups[kind]=dict(entries=entries,tables=table,first=first,width=table.shape[1])
        states[kind]=dict(count=0,central_count=0,min=float('inf'),max=-float('inf'),
            sums=np.zeros(len(entries),dtype=np.longdouble),maxima=np.full(len(entries),-1.),
            witnesses=[None]*len(entries),layers=[dict(count=0,central_count=0,min=float('inf'),max=-float('inf')) for _ in range(12)])
    torch.set_num_threads(4);torch.manual_seed(0);torch.use_deterministic_algorithms(True)
    model=GPT2LMHeadModel.from_pretrained(path,local_files_only=True,attn_implementation='eager').eval();model.requires_grad_(False)
    current=0;checks=[];para=None
    input_log=(dest/'input_chunks.jsonl').open('w');sample_log=(dest/'paragraph_metrics.jsonl').open('w')
    def collect(kind,layer,values,q=None):
        x=np.ascontiguousarray(values,dtype=np.float64).reshape(-1)
        q=np.ascontiguousarray(np.rint(x*2048),dtype=np.int64) if q is None else np.ascontiguousarray(q,dtype=np.int64).reshape(-1)
        assert len(x)==len(q)>0
        truth=x*ndtr(x) if kind=='gelu' else np.exp(x)
        truth=np.ascontiguousarray(truth);g=groups[kind];s=states[kind];n=len(x);m=len(g['entries'])
        sums=np.empty(m);maxima=np.empty(m);args=np.empty(m,dtype=np.int64)
        assert lib.summarize(q.ctypes.data,truth.ctypes.data,n,g['tables'].ctypes.data,m,g['width'],g['first'],
            sums.ctypes.data,maxima.ctypes.data,args.ctypes.data)==0,(kind,current,layer,'outside frozen table')
        # Independent vectorized reducer on complete chosen chunks, not samples.
        if current==chosen or (current%200==0 and layer in [0,11]):
            for j in range(m):
                errors=np.abs(g['tables'][j,q-g['first']]/2048-truth)
                expected=float(np.sum(errors,dtype=np.longdouble))
                assert abs(sums[j]-expected)<=max(1e-12,expected*2e-11),(kind,current,layer,j,sums[j],expected)
                assert maxima[j]==float(errors.max())
            checks.append(dict(sample=current,layer=layer,kind=kind,values=n,methods=m,passed=True))
        center=(x>=-4)&(x<=4) if kind=='gelu' else x>=-8
        nc=int(center.sum());low=float(x.min());high=float(x.max())
        s['count']+=n;s['central_count']+=nc;s['min']=min(s['min'],low);s['max']=max(s['max'],high);s['sums']+=sums
        ls=s['layers'][layer];ls['count']+=n;ls['central_count']+=nc;ls['min']=min(ls['min'],low);ls['max']=max(ls['max'],high)
        para[kind]['count']+=n;para[kind]['sums']+=sums;para[kind]['maxima']=np.maximum(para[kind]['maxima'],maxima)
        for j in np.flatnonzero(maxima>s['maxima']):
            i=int(args[j]);s['maxima'][j]=maxima[j]
            s['witnesses'][j]=dict(sample=current,layer=layer,flat_index=i,input=float(x[i]),quantized_input=int(q[i]),
                integer_output=int(g['tables'][j,q[i]-g['first']]),exact_output=float(truth[i]),absolute_error=float(maxima[j]))
        input_log.write(json.dumps(dict(sample=current,layer=layer,kind=kind,count=n,central_count=nc,min=low,max=high,
            raw_f64_sha256=hashlib.sha256(x.tobytes()).hexdigest(),quantized_i64_sha256=hashlib.sha256(q.tobytes()).hexdigest()))+'\n')
    handles=[]
    for layer,block in enumerate(model.transformer.h):
        block.mlp.act=torch.nn.GELU(approximate='none')
        def hook(module,args,result,layer=layer):collect('gelu',layer,args[0].numpy())
        handles.append(block.mlp.act.register_forward_hook(hook))
    original_attention=gpt.eager_attention_forward
    def attention(module,query,key,value,attention_mask,scaling=None,dropout=0.,**kwargs):
        if scaling is None:scaling=query.size(-1)**-0.5
        scores=torch.matmul(query,key.transpose(-1,-2))*scaling
        if attention_mask is not None:
            scores=scores+attention_mask;valid=(attention_mask==0).expand_as(scores)
        else:valid=torch.ones_like(scores,dtype=torch.bool)
        assert valid.any(-1).all()
        maximum=scores.masked_fill(~valid,-torch.inf).max(-1,keepdim=True).values
        shifted=scores.double()-maximum.double()
        # Exactly the preprocessing of the original frozen proof workloads.
        raw=scores.numpy().astype(np.float64);mask=valid.numpy()
        qs=np.rint(np.where(mask,raw,0)*2048).astype(np.int64)
        qm=np.max(np.where(mask,qs,np.iinfo(np.int64).min),axis=-1,keepdims=True)
        collect('exp',module.layer_idx,shifted[valid].numpy(),(qs-qm)[mask])
        weights=torch.nn.functional.softmax(scores,dim=-1).type(value.dtype)
        weights=torch.nn.functional.dropout(weights,p=dropout,training=module.training)
        return torch.matmul(weights,value).transpose(1,2),weights
    gpt.eager_attention_forward=attention
    replay=[];started=time.monotonic()
    try:
        with torch.inference_mode():
            for current,tokens in enumerate(ids):
                para={k:dict(count=0,sums=np.zeros(len(g['entries']),dtype=np.longdouble),maxima=np.zeros(len(g['entries']))) for k,g in groups.items()}
                x=torch.tensor([tokens]);logits=model(input_ids=x,attention_mask=torch.ones_like(x),use_cache=False).logits[0]
                loss=float(torch.nn.functional.cross_entropy(logits[:-1],x[0,1:])) if len(tokens)>1 else 0.
                previous=old[current]
                if len(tokens)>1:assert loss==previous['nll'],(current,loss,previous['nll'])
                last=int(logits[-1].argmax());assert last==previous['last_top1'],current
                replay.append(dict(sample=current,tokens=len(tokens),loss=loss,last_top1=last,matched=True))
                sample_log.write(json.dumps(dict(sample=current,functions={k:dict(count=v['count'],
                    absolute_error_sums=list(map(float,v['sums'])),maximum_absolute_errors=v['maxima'].tolist()) for k,v in para.items()}))+'\n')
                if (current+1)%25==0:
                    input_log.flush();sample_log.flush()
                    save(dest/'progress.json',dict(paragraphs=current+1,total=len(ids),elapsed_seconds=time.monotonic()-started,
                        counts={k:s['count'] for k,s in states.items()}))
                    print(f'Empirical inputs {current+1}/{len(ids)}; elapsed {time.monotonic()-started:.1f}s',flush=True)
    finally:
        gpt.eager_attention_forward=original_attention
        for h in handles:h.remove()
        input_log.close();sample_log.close()
    mp.mp.dps=80;results=[];distributions={}
    for kind,g in groups.items():
        s=states[kind];expected=oldranges['global_ranges'][kind]
        for key in ['count','min','max']:assert s[key]==expected[key],(kind,key,s[key],expected[key])
        distributions[kind]={k:s[k] for k in ['count','central_count','min','max','layers']}
        distributions[kind]['central_fraction']=s['central_count']/s['count']
        for j,entry in enumerate(g['entries']):
            w=s['witnesses'][j];xx=mp.mpf(w['input']);yy=mp.mpf(w['integer_output'])/2048
            exact=mp.exp(xx) if kind=='exp' else xx*(1+mp.erf(xx/mp.sqrt(2)))/2
            hp=float(abs(yy-exact));assert abs(hp-s['maxima'][j])<2e-13
            results.append(dict(**entry,input_count=s['count'],absolute_error_sum=float(s['sums'][j]),
                mean_absolute_error=float(s['sums'][j]/s['count']),maximum_absolute_error=float(s['maxima'][j]),
                maximum_witness=w,maximum_high_precision_check=hp))
    save(dest/'replay.json',replay);save(dest/'distributions.json',distributions)
    save(dest/'independent_reducer_checks.json',dict(all_passed=True,checks=checks,high_precision_maxima_checked=len(results)))
    save(dest/'results.json',dict(all_passed=True,paragraphs=len(replay),measurements=results,
        main_configurations=sum(not r['diagnostic_old_head'] for r in results),diagnostic_configurations=sum(r['diagnostic_old_head'] for r in results),
        all_reference_losses_and_top1_matched=True,full_counts_and_ranges_matched=True,
        input_chunks_sha256=sha(dest/'input_chunks.jsonl'),paragraph_metrics_sha256=sha(dest/'paragraph_metrics.jsonl'),
        plan_sha256=sha(dest/'plan.json'),elapsed_seconds=time.monotonic()-started))
    print('Full empirical comparison complete; all 2185 baseline samples and input counts matched.',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('output',type=Path);main(p.parse_args().output)
