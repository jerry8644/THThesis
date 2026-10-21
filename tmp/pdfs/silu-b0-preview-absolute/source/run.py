"""Fresh Llama-3.2-1B / SiLU experiment; no GELU artifacts are modified."""
import argparse, csv, ctypes, hashlib, importlib.util, json, math, subprocess, time
from pathlib import Path
import mpmath as mp
import numpy as np
import torch
from huggingface_hub import snapshot_download
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
DEFAULT_REFERENCE=HERE
WIDTHS=[2.,1.,.5,.25,.125]
def save(path,obj):path.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def load_module(path,name):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

def exact(x):return x*mp.sigmoid(x)
def derivative(x):
    s=mp.sigmoid(x);return s+x*s*(1-s)

class Hermite(torch.nn.Module):
    def __init__(self,nodes,values,slopes,lib):
        super().__init__();self.nodes,self.values,self.slopes,self.lib=nodes,values,slopes,lib
        self.calls=self.elements=0;self.low=math.inf;self.high=-math.inf
    def forward(self,x):
        assert x.device.type=='cpu' and x.dtype==torch.float32
        a=x.contiguous().numpy();out=np.empty_like(a);bounds=np.empty(2,dtype=np.float64)
        status=self.lib.hermite(a.ctypes.data,out.ctypes.data,a.size,self.nodes.ctypes.data,self.values.ctypes.data,self.slopes.ctypes.data,len(self.nodes)-1,bounds.ctypes.data)
        if status:raise ValueError('Nonfinite SiLU input or input outside [-64,64]')
        self.calls+=1;self.elements+=a.size;self.low=min(self.low,float(bounds[0]));self.high=max(self.high,float(bounds[1]))
        return torch.from_numpy(out)

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--threads',type=int,default=4);p.add_argument('--resume',action='store_true');args=p.parse_args()
    out=args.output.resolve()
    if out.exists():assert args.resume,'Existing output requires --resume'
    out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(args.threads);torch.manual_seed(0);torch.use_deterministic_algorithms(True)
    modelpath=Path(snapshot_download('meta-llama/Llama-3.2-1B',local_files_only=True))
    data=ROOT/'YCThesisRepo-macos/reference/zk-gelu-research-hermiteLUT-main/dataset/wikitext-2-raw-v1/wikitext-2-raw/wiki.test.raw'
    texts=[s.strip() for s in data.read_text().splitlines() if s.strip() and not(s.strip().startswith('=') and s.strip().endswith('='))]
    tokenizer=AutoTokenizer.from_pretrained(modelpath,local_files_only=True)
    encoded=[tokenizer(t,return_tensors='pt',truncation=True,max_length=64) for t in texts]
    ids=[e['input_ids'][0].tolist() for e in encoded];assert len(ids)==2185
    if (out/'token_ids.json').exists():assert json.loads((out/'token_ids.json').read_text())==ids
    else:save(out/'token_ids.json',ids)
    identity=dict(model='meta-llama/Llama-3.2-1B',model_revision=modelpath.name,model_files={f.name:sha(f) for f in modelpath.iterdir() if f.is_file()},dataset_path=str(data),dataset_sha256=sha(data),source_sha256={f.name:sha(f) for f in [HERE/'run.py',HERE/'native.cpp']},token_ids_sha256=sha(out/'token_ids.json'),torch=torch.__version__,transformers=__import__('transformers').__version__,threads=args.threads)
    if (out/'manifest.json').exists():
        prior=json.loads((out/'manifest.json').read_text());assert prior['identity']==identity,'Resume inputs or program changed'
    manifest=dict(status='running',identity=identity,widths=WIDTHS,baseline='torch.nn.SiLU; exact functional form x * sigmoid(x)',baseline_dtype='float32',approximation='unquantized cubic endpoint Hermite',table_domain=[-64,64],plot_domain=[-8,8],paragraphs=len(ids),scored_tokens=sum(len(x)-1 for x in ids),maximum_tokens_per_paragraph=64,add_special_tokens=True,tokenizer_note='Llama tokenizer, default BOS retained; never reuse GPT-2 token IDs',all_layers_replaced=16,input_dtype='float32',output_dtype='float32',coefficient_dtype='float64',arithmetic_dtype='float64',coefficient_decimal_digits=90,quantization=False,outside_domain='raise; no clamp or fallback',ppl_definition='exp(sum(sample mean NLL * scored tokens) / total scored tokens)',match_definition='last-position argmax vs same-run SiLU baseline, one per paragraph',relative_ppl_definition='100 * (variant PPL / baseline PPL - 1)',parent_relationship='h2 from exact SiLU; all finer widths independently from h2')
    save(out/'manifest.json',manifest)
    subprocess.run(['clang++','-std=c++17','-O3','-fno-fast-math','-ffp-contract=off','-dynamiclib',str(HERE/'native.cpp'),'-o',str(out/'hermite.dylib')],check=True)
    lib=ctypes.CDLL(str(out/'hermite.dylib'));lib.hermite.argtypes=[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_size_t,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_int,ctypes.c_void_p];lib.hermite.restype=ctypes.c_int
    shared=load_module(ROOT/'scripts/gelu_refine/run.py','gelu_numeric_helpers')
    coeffs={};validation=[]
    for h in WIDTHS:
        nodes=np.arange(-64,64+h,h,dtype=np.float64);values,slopes=shared.coefficients(nodes,__import__(__name__))
        check=shared.validate(nodes,(values,slopes),lib,__import__(__name__));validation.append(dict(h=h,**check));coeffs[h]=(nodes,values,slopes)
        np.savez(out/f'coefficients_h{h:g}.npz',nodes=nodes,values=values,slopes=slopes)
    save(out/'kernel_validation.json',validation)
    model=AutoModelForCausalLM.from_pretrained(modelpath,local_files_only=True,dtype=torch.float32,attn_implementation='eager').eval()
    assert len(model.model.layers)==16 and model.config.hidden_act=='silu';assert all(p.dtype==torch.float32 for p in model.parameters())
    metrics=[];baseline=None
    for h in [None]+WIDTHS:
        label='baseline_silu' if h is None else f'h{h:g}';file=out/f'{label}.json';start=time.monotonic()
        if file.exists():result=json.loads(file.read_text());assert len(result['samples'])==len(ids)
        else:
            for layer in model.model.layers:layer.mlp.act_fn=torch.nn.SiLU() if h is None else Hermite(*coeffs[h],lib)
            rows=[]
            # Checkpoint data are retained for inspection. Incomplete conditions rerun fully.
            with torch.inference_mode():
                for i,e in enumerate(encoded):
                    logits=model(**e,use_cache=False).logits;assert bool(torch.isfinite(logits).all()),(label,i)
                    count=e['input_ids'].numel()-1
                    loss=None if count==0 else torch.nn.functional.cross_entropy(logits[:,:-1,:].contiguous().view(-1,logits.shape[-1]),e['input_ids'][:,1:].contiguous().view(-1),reduction='mean').item()
                    rows.append(dict(sample=i,scored_tokens=count,nll=loss,last_top1=logits[0,-1,:].argmax().item()))
                    if (i+1)%100==0 or i==len(encoded)-1:
                        save(out/f'{label}_checkpoint.json',dict(completed=len(rows),total=len(ids),samples=rows,seconds=time.monotonic()-start))
                        print(f'{label}: {i+1}/{len(ids)}; {time.monotonic()-start:.1f}s',flush=True)
            n=sum(r['scored_tokens'] for r in rows);nll=math.fsum(r['nll']*r['scored_tokens'] for r in rows if r['scored_tokens'])/n
            audit=[]
            if h is not None:
                for index,layer in enumerate(model.model.layers):
                    act=layer.mlp.act_fn;assert act.calls==len(ids) and act.elements==sum(map(len,ids))*model.config.intermediate_size
                    audit.append(dict(layer=index,calls=act.calls,elements=act.elements,input_min=act.low,input_max=act.high))
            result=dict(label=label,h=h,ppl=math.exp(nll),mean_nll=nll,scored_tokens=n,paragraphs=len(rows),samples=rows,layer_audit=audit,seconds=time.monotonic()-start)
            save(file,result)
        if h is None:baseline=result
        matches=sum(a['last_top1']==b['last_top1'] for a,b in zip(result['samples'],baseline['samples']))
        metrics.append(dict(condition=label,ppl=result['ppl'],delta_ppl_pct=100*(result['ppl']/baseline['ppl']-1),last_token_top1_match_pct=100*matches/len(ids),matching_paragraphs=matches,paragraphs=len(ids)))
        save(out/'results.json',metrics)
        print('COMPLETE',label,metrics[-1],flush=True)
    with (out/'results.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(metrics[0]));w.writeheader();w.writerows(metrics)
    manifest['status']='complete';save(out/'manifest.json',manifest)
    save(out/'artifact_hashes.json',{f.name:sha(f) for f in out.iterdir() if f.is_file() and f.name!='artifact_hashes.json'})
if __name__=='__main__':main()
