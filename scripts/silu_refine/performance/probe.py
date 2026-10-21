"""Short performance/accuracy feedback loop; full-run timing is still required."""
import argparse,ctypes,json,sys,time
from pathlib import Path
import numpy as np
import torch
from transformers import AutoModelForCausalLM
from huggingface_hub import snapshot_download
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import run as base
OUT=base.ROOT/'output/silu-llama32-1b-u2-central-2026-10-13'
def main():
 p=argparse.ArgumentParser();p.add_argument('--samples',type=int,default=12);p.add_argument('--threads',type=int,default=4);p.add_argument('--report',type=Path,required=True);p.add_argument('--assert-budget',action='store_true');p.add_argument('--library',type=Path);p.add_argument('--workers',type=int,default=1);a=p.parse_args()
 torch.set_num_threads(a.threads);torch.manual_seed(0);torch.use_deterministic_algorithms(True)
 ids=json.loads((OUT/'token_ids.json').read_text());indices=np.linspace(0,len(ids)-1,a.samples,dtype=int).tolist()
 lib=ctypes.CDLL(str(a.library or OUT/'hermite.dylib'));lib.hermite.argtypes=[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_size_t,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_int,ctypes.c_void_p];lib.hermite.restype=ctypes.c_int
 if a.library:lib.set_workers(a.workers)
 coeff=np.load(OUT/'U2_center05_coefficients.npz');co=[coeff[k] for k in ['nodes','values','slopes']]
 model=AutoModelForCausalLM.from_pretrained(snapshot_download('meta-llama/Llama-3.2-1B',local_files_only=True),local_files_only=True,dtype=torch.float32,attn_implementation='eager').eval()
 timings=[]
 class Timed(base.Hermite):
  def forward(self,x):
   start=time.perf_counter();y=super().forward(x);timings.append(time.perf_counter()-start);return y
 for l in model.model.layers:l.mlp.act_fn=Timed(*co,lib)
 def one(i):
  x=torch.tensor([ids[i]]);logits=model(input_ids=x,attention_mask=torch.ones_like(x),use_cache=False).logits
  loss=torch.nn.functional.cross_entropy(logits[:,:-1,:].contiguous().view(-1,logits.shape[-1]),x[:,1:].contiguous().view(-1)).item()
  return dict(sample=i,nll=loss,last_top1=logits[0,-1].argmax().item())
 with torch.inference_mode():
  one(indices[0]);timings.clear();start=time.perf_counter();rows=[one(i) for i in indices];elapsed=time.perf_counter()-start
 report=dict(samples=a.samples,indices=indices,elapsed_seconds=elapsed,activation_seconds=sum(timings),projected_full_seconds=elapsed/a.samples*len(ids),threads=a.threads,workers=a.workers,library=str(a.library),rows=rows)
 a.report.parent.mkdir(parents=True,exist_ok=True);base.save(a.report,report)
 print(json.dumps({k:v for k,v in report.items() if k not in ['rows','indices']},indent=2),flush=True)
 if a.assert_budget:assert report['projected_full_seconds']<60,'Projected full evaluation exceeds 60 seconds'
if __name__=='__main__':main()
