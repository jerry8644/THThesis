"""Recount current GPT-2 activation cells, halve the most frequent, then repeat."""
import argparse,ctypes,json,math,shutil,subprocess,csv
from pathlib import Path
import numpy as np
import torch
from huggingface_hub import snapshot_download
from transformers import GPT2LMHeadModel
import run as runner
from audit import Direct

def main():
 p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--steps',type=int,default=10);p.add_argument('--parent-run',type=Path);p.add_argument('--initial',type=Path);p.add_argument('--domain',type=float,nargs=2,default=[-6,4]);a=p.parse_args();out=a.output.resolve();out.mkdir(exist_ok=True,parents=True);assert not (out/'manifest.json').exists()
 assert not (a.parent_run and a.initial);assert -64<=a.domain[0]<a.domain[1]<=64
 ref=runner.DEFAULT_REFERENCE;rm=json.loads((ref/'manifest.json').read_text());rh=json.loads((ref/'artifact_hashes.json').read_text())
 for n in ['token_ids.json','baseline_erf.json','h2.json','run_model.py']:assert runner.sha(ref/n)==rh[n]
 modelpath=runner.ROOT/'YCThesisRepo-macos/src/models/gpt2' # Full file hashes below verify identical archived model.
 for n,h in rm['model_files'].items():assert runner.sha(modelpath/n)==h
 assert runner.sha(Path(rm['dataset_path']))==rm['dataset_sha256']
 assert torch.__version__==rm['torch'] and __import__('transformers').__version__==rm['transformers']
 ids=json.loads((ref/'token_ids.json').read_text());baseline=json.loads((ref/'baseline_erf.json').read_text());b0=json.loads((ref/'h2.json').read_text());assert len(ids)==2185 and sum(len(x)-1 for x in ids)==113711
 code=(runner.HERE/'native.cpp').read_text();counted=code.replace('int hermite(', 'int hermite_counted(').replace('int cells, double* bounds)', 'int cells, double* bounds, unsigned long long* counts)').replace('if(j==cells) --j;','if(j==cells) --j;\n  ++counts[j];')
 (out/'native_counted.cpp').write_text(code+'\n'+counted)
 subprocess.run(['clang++','-std=c++17','-O3','-fno-fast-math','-ffp-contract=off','-dynamiclib',str(out/'native_counted.cpp'),'-o',str(out/'hermite.dylib')],check=True)
 lib=ctypes.CDLL(str(out/'hermite.dylib'));args=[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_size_t,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_int,ctypes.c_void_p];lib.hermite.argtypes=args;lib.hermite.restype=ctypes.c_int;lib.hermite_counted.argtypes=args+[ctypes.c_void_p];lib.hermite_counted.restype=ctypes.c_int
 shutil.copy2(__file__,out/'adaptive_frequency.py');shutil.copy2(ref/'baseline_erf.json',out/'baseline_erf.json')
 manifest=dict(status='running',model='GPT-2',selection_domain=a.domain,steps=a.steps,reference=str(ref),baseline_ppl=baseline['ppl'],model_directory=str(modelpath),model_revision=rm['model_revision'],model_files=rm['model_files'],selection='largest raw count across all 12 layers in current native cells; recount after each split',tie_break='leftmost',dataset='WikiText-2',paragraphs=len(ids),scored_tokens=113711,table_domain=[-64,64],quantization=False,reference_hashes={n:rh[n] for n in ['token_ids.json','baseline_erf.json','h2.json','run_model.py']})
 runner.save(out/'manifest.json',manifest)
 source=runner.load_module(ref/'run_model.py','reference_eval');nodes=runner.grid(2,[]);torch.set_num_threads(4);torch.manual_seed(0);torch.use_deterministic_algorithms(True)
 model=GPT2LMHeadModel.from_pretrained(modelpath,local_files_only=True,attn_implementation='eager').eval();model.requires_grad_(False)
 encoded=[dict(input_ids=torch.tensor([x]),attention_mask=torch.ones((1,len(x)),dtype=torch.long)) for x in ids];expected=sum(map(len,ids))*3072;rows=[];selection=None
 initial_result=b0;initial_name='B0'
 if a.initial:
  initial=a.initial.resolve();im=json.loads((initial/'manifest.json').read_text());ih=json.loads((initial/'artifact_hashes.json').read_text());assert im['status']=='complete' and Path(im['reference_directory']).resolve()==ref.resolve()
  for name in ['manifest.json','refined.json','coefficients.npz']:assert runner.sha(initial/name)==ih[name]
  nodes=np.load(initial/'coefficients.npz')['nodes'];assert nodes.tolist()==im['table_nodes'];initial_result=json.loads((initial/'refined.json').read_text());initial_name=str(initial)
  manifest.update(initial_directory=str(initial),initial_files={n:ih[n] for n in ['manifest.json','refined.json','coefficients.npz']});runner.save(out/'manifest.json',manifest)
 assert all(x in nodes for x in a.domain)
 start=0;end=a.steps
 if a.parent_run:
  parent=a.parent_run.resolve();pm=json.loads((parent/'manifest.json').read_text());assert pm['status']=='complete' and pm['baseline_ppl']==baseline['ppl'] and pm['selection_domain']==a.domain
  hashes=json.loads((parent/'artifact_hashes.json').read_text())
  for name,digest in hashes.items():assert runner.sha(parent/name)==digest,name
  previous=json.loads((parent/'results.json').read_text())[-1]['step'];pd=parent/f'step_{previous:02}';assert json.loads((pd/'validation.json').read_text())['passed']
  nodes=np.load(pd/'coefficients.npz')['nodes'];c=np.load(pd/'counts.npz');assert np.array_equal(nodes,c['nodes']) and np.all(c['counts'].sum(axis=1)==expected)
  pooled=c['counts'].sum(axis=0);candidates=[j for j,(l,r) in enumerate(zip(nodes,nodes[1:])) if a.domain[0]<=l<r<=a.domain[1]];j=max(candidates,key=lambda j:(int(pooled[j]),-nodes[j]))
  selection=dict(from_step=previous,left=float(nodes[j]),right=float(nodes[j+1]),width=float(nodes[j+1]-nodes[j]),count=int(pooled[j]))
  runner.save(out/'initial_selection.json',selection);nodes=np.sort(np.append(nodes,(nodes[j]+nodes[j+1])/2));start=previous+1;end=previous+a.steps
  manifest.update(parent_run=str(parent),parent_manifest_sha256=runner.sha(parent/'manifest.json'),first_step=start,last_step=end);runner.save(out/'manifest.json',manifest)
  print('SELECT',json.dumps(selection),flush=True)
 for step in range(start,end+1):
  d=out/f'step_{step:02}';d.mkdir();source.HERE=d;coeff=runner.coefficients(nodes,source);np.savez(d/'coefficients.npz',nodes=nodes,values=coeff[0],cell_slopes=coeff[1]);numeric=runner.validate(nodes,coeff,lib,source)
  class Count(runner.Hermite):
   def __init__(self):super().__init__(nodes,*coeff,lib);self.counts=np.zeros(len(nodes)-1,dtype=np.uint64)
   def forward(self,x):
    inp=x.contiguous().numpy();output=np.empty_like(inp);bounds=np.empty(2,dtype=np.float64);before=self.counts.copy() if self.calls in [0,len(ids)-1] else None
    status=lib.hermite_counted(inp.ctypes.data,output.ctypes.data,inp.size,nodes.ctypes.data,self.values.ctypes.data,self.slopes.ctypes.data,len(nodes)-1,bounds.ctypes.data,self.counts.ctypes.data);assert status==0
    if before is not None:
     assert np.array_equal(self.counts-before,np.histogram(inp.reshape(-1),nodes)[0])
     plain=runner.Hermite(nodes,*coeff,lib)(x);assert np.array_equal(output,plain.numpy())
    self.calls+=1;self.elements+=inp.size;self.low=min(self.low,float(bounds[0]));self.high=max(self.high,float(bounds[1]));return torch.from_numpy(output)
  source.Hermite=lambda *unused:Count()
  print('EVALUATE STEP',step,flush=True)
  with torch.inference_mode():result,_=source.evaluate(model,encoded,2,coeff,lib,[s['last_top1'] for s in baseline['samples']])
  (d/'h2.json').rename(d/'refined.json');counts=np.stack([b.mlp.act.counts for b in model.transformer.h]);assert np.all(counts.sum(axis=1)==expected);pooled=counts.sum(axis=0);np.savez(d/'counts.npz',nodes=nodes,counts=counts)
  runner.save(d/'counts.json',[dict(left=float(l),right=float(r),count=int(c)) for l,r,c in zip(nodes,nodes[1:],pooled)])
  # Direct independent Hermite model probes, plus full saved-loss recomputation.
  nll=math.fsum(r['nll']*r['scored_tokens'] for r in result['samples'] if r['scored_tokens'])/113711;assert math.exp(nll)==result['ppl']
  if step==0:assert result['samples']==initial_result['samples'] and result['ppl']==initial_result['ppl']
  for block in model.transformer.h:block.mlp.act=Direct(nodes)
  probes=[]
  with torch.inference_mode():
   for i in [0,1,100,500,967,1000,2184]:
    x=encoded[i];logits=model(**x,use_cache=False).logits;assert int(logits[0,-1].argmax())==result['samples'][i]['last_top1']
    loss=None if len(ids[i])==1 else float(torch.nn.functional.cross_entropy(logits[:,:-1].reshape(-1,logits.shape[-1]),x['input_ids'][:,1:].reshape(-1)))
    diff=0 if loss is None else abs(loss-result['samples'][i]['nll']);assert diff<5e-5;probes.append(dict(sample=i,nll_difference=diff))
  runner.save(d/'validation.json',dict(passed=True,numeric=numeric,all_layer_counts_verified=True,independent_first_last_histograms=True,counted_and_original_kernel_outputs_identical=True,independent_model_probes=probes,ppl_recomputed=True,b0_reproduced=step==0 and not a.initial,initial_state_reproduced=step==0,initial_state=initial_name))
  if step:
   row=dict(step=step,left=selection['left'],right=selection['right'],interval_before=selection['width'],interval_after=selection['width']/2,selection_count=selection['count'],ppl=result['ppl'],delta_ppl_pct=100*(result['ppl']/baseline['ppl']-1));rows.append(row);runner.save(out/'results.json',rows)
   with (out/'results.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
   print('DONE',json.dumps(row),flush=True)
  if step<end:
   candidates=[j for j,(l,r) in enumerate(zip(nodes,nodes[1:])) if a.domain[0]<=l<r<=a.domain[1]];j=max(candidates,key=lambda j:(int(pooled[j]),-nodes[j]));selection=dict(from_step=step,left=float(nodes[j]),right=float(nodes[j+1]),width=float(nodes[j+1]-nodes[j]),count=int(pooled[j]))
   runner.save(d/'next_selection.json',selection);print('SELECT',json.dumps(selection),flush=True)
   old=nodes.copy();nodes=np.sort(np.append(nodes,(nodes[j]+nodes[j+1])/2));assert len(nodes)==len(old)+1 and all(x in nodes for x in old)
 manifest.update(status='complete',all_steps_validated=True);runner.save(out/'manifest.json',manifest)
 runner.save(out/'artifact_hashes.json',{str(p.relative_to(out)):runner.sha(p) for p in out.rglob('*') if p.is_file() and p.name!='artifact_hashes.json'})
 print('ALL COMPLETE',flush=True)
if __name__=='__main__':main()
