"""Thesis-aligned integer Hermite PPL; gate h=.25 before other widths."""
import argparse, hashlib, json, math, sys, time, csv
from pathlib import Path
import numpy as np
import torch
from transformers import GPT2LMHeadModel, GPT2Tokenizer
from huggingface_hub import snapshot_download
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
REF=ROOT/'reference/zk-gelu-research-hermiteLUT-main'
sys.path.insert(0,str(REF/'python_pipeline/formal'))
import gen_gelu_params as gen
from zk_simulated_gelu import ZkSimulatedGELU, ZkGeluQuantParams
from evaluate_gpt2_zk_gelu import next_token_nll
A=2048

def save(p,x): p.write_text(json.dumps(x,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()

class CachedIntegerGELU(torch.nn.Module):
    def __init__(self, values):
        super().__init__();self.register_buffer('values',torch.tensor(values));self.calls=0;self.elements=0
    def forward(self,x):
        if not bool(torch.isfinite(x).all()): raise ValueError('nonfinite input')
        q=torch.round(x*A).long()
        if bool(((q < -64*A)|(q >= 64*A)).any()): raise ValueError('input outside LUT domain')
        self.calls+=1;self.elements+=x.numel()
        return self.values[q+64*A]

def table(out,h):
    s=int(A*h);c=s*s
    config=dict(scale_in=A,scale_step=s,scale_coeff=c,bias=64*A,input_range=[-64,64],target_activation='erf')
    folder=out/f'h{h:g}';folder.mkdir(exist_ok=True)
    gen.apply_config(config);lut=gen.generate_lut('erf');save(folder/'lut.json',lut);save(folder/'config.json',config)
    simulator=ZkSimulatedGELU(folder/'lut.json',ZkGeluQuantParams(h,A,c,s,64*A),remainder_bits=None)
    q=np.arange(-64*A,64*A,dtype=np.int64)
    # Independently evaluate every integer input with exact Python integers.
    ys=[]
    for v in q:
        j,d=divmod(int(v)+64*A,s);r=lut[j];t=d/s
        b0=2*d**3-3*d*d*s+s**3;b1=-2*d**3+3*d*d*s
        b2=d**3-2*d*d*s+d*s*s;b3=d**3-d*d*s
        n=r['fixed_val_l']*s*b0+r['fixed_val_r']*s*b1+r['fixed_slope_l']*b2+r['fixed_slope_r']*b3
        ys.append(np.float32((n//s**4)/A))
    values=np.array(ys,dtype=np.float32)
    direct=simulator(torch.tensor(q/A,dtype=torch.float32)).numpy()
    np.testing.assert_array_equal(values,direct)
    module=CachedIntegerGELU(values)
    # Include rounding ties and adjacent float32 values, plus interior random inputs.
    rng=np.random.default_rng(7);ties=((rng.integers(-63*A,63*A,2000)+.5)/A).astype(np.float32)
    points=np.concatenate([ties,np.nextafter(ties,np.float32(-np.inf)),np.nextafter(ties,np.float32(np.inf)),rng.uniform(-63,63,3000).astype(np.float32)])
    np.testing.assert_array_equal(module(torch.tensor(points)).numpy(),simulator(torch.tensor(points)).numpy())
    np.save(folder/'integer_outputs.npy',values)
    save(folder/'validation.json',dict(all_passed=True,exhaustive_integer_inputs=len(q),rounding_and_random_inputs=len(points),scale_relation='C=S^2',config=config))
    return values

@torch.inference_mode()
def evaluate(model,encoded,activation,out,label):
    for b in model.transformer.h:
        b.mlp.act=torch.nn.GELU(approximate='none') if activation is None else CachedIntegerGELU(activation)
    rows=[];start=time.monotonic()
    for i,e in enumerate(encoded):
        logits=model(**e,use_cache=False).logits
        n=e['input_ids'].shape[1]-1
        loss=next_token_nll(logits,e['input_ids']) if n else None
        rows.append(dict(sample=i,count=n,nll=loss))
        if i%200==0 or i==len(encoded)-1: print(f'{label}: {i+1}/{len(encoded)}; {time.monotonic()-start:.1f}s',flush=True)
    count=sum(r['count'] for r in rows);nll=sum(r['nll']*r['count'] for r in rows if r['count'])/count
    if activation is not None:
        assert all(b.mlp.act.calls==len(encoded) for b in model.transformer.h)
        assert all(b.mlp.act.elements==sum(e['input_ids'].numel() for e in encoded)*3072 for b in model.transformer.h)
    result=dict(label=label,ppl=math.exp(nll),mean_nll=nll,count=count,samples=rows,seconds=time.monotonic()-start)
    save(out/(label+'.json'),result);return result

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--alignment-tolerance',type=float,default=0.0001);args=p.parse_args();out=args.output.resolve();out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(4);torch.manual_seed(0);torch.use_deterministic_algorithms(True)
    oldpath=REF/'results/gpt2_eval/gpt2_wikitext2_erf_baseline_full_eval.json';old=json.loads(oldpath.read_text())
    data=REF/'dataset/wikitext-2-raw-v1/wikitext-2-raw/wiki.test.raw'
    texts=[line.strip() for line in data.read_text().splitlines() if line.strip() and not(line.strip().startswith('=') and line.strip().endswith('='))]
    assert texts==[s['text'] for s in old['samples']]
    modelpath=Path(snapshot_download('gpt2',local_files_only=True))
    tok=GPT2Tokenizer.from_pretrained(modelpath,local_files_only=True)
    encoded=[tok(t,return_tensors='pt',truncation=True,max_length=64) for t in texts]
    assert [e['input_ids'].numel() for e in encoded]==[s['token_count'] for s in old['samples']]
    assert sum(e['input_ids'].numel()-1 for e in encoded)==113711
    model=GPT2LMHeadModel.from_pretrained(modelpath,local_files_only=True,attn_implementation='eager').eval();model.requires_grad_(False)
    save(out/'manifest.json',dict(dataset_sha256=sha(data),old_result_sha256=sha(oldpath),source_sha256=sha(Path(__file__)),model_revision=modelpath.name,model_files={f.name:sha(f) for f in modelpath.iterdir() if f.is_file()},torch=torch.__version__,transformers=__import__('transformers').__version__,device='cpu',dtype='float32',attention='eager',sample_count=len(texts),scored_tokens=113711,max_length=64,baseline='erf',all_layers=True,gate_absolute_ppl_tolerance=args.alignment_tolerance,gate_reason='user-selected numerical reproduction tolerance; residual cause unresolved',scale_in=A,scale_coeff_rule='(2048*h)^2'))
    save(out/'token_ids.json',[e['input_ids'][0].tolist() for e in encoded])
    values=table(out,.25)
    baseline=evaluate(model,encoded,None,out,'baseline_erf')
    aligned=evaluate(model,encoded,values,out,'h0.25')
    bp=old['aggregate']['token_weighted_baseline_ppl'];hp=old['aggregate']['token_weighted_patched_ppl']
    gate=dict(baseline_original=bp,baseline_new=baseline['ppl'],baseline_difference=baseline['ppl']-bp,h025_original=hp,h025_new=aligned['ppl'],h025_difference=aligned['ppl']-hp,tolerance=args.alignment_tolerance)
    gate['passed']=abs(gate['baseline_difference'])<gate['tolerance'] and abs(gate['h025_difference'])<gate['tolerance'];save(out/'alignment_gate.json',gate)
    print('ALIGNMENT '+json.dumps(gate),flush=True)
    if not gate['passed']: raise RuntimeError('Thesis alignment gate failed; do not run other widths')
    results=[aligned]
    for h in (1.,.5):results.append(evaluate(model,encoded,table(out,h),out,f'h{h:g}'))
    rows=[dict(condition='baseline_erf',ppl=baseline['ppl'],delta_ppl=0.,delta_pct=0.)]
    rows += [dict(condition=r['label'],ppl=r['ppl'],delta_ppl=r['ppl']-baseline['ppl'],delta_pct=100*(r['ppl']/baseline['ppl']-1)) for r in results]
    save(out/'results.json',rows)
    with (out/'results.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print('COMPLETE '+json.dumps(rows),flush=True)
if __name__=='__main__':main()
