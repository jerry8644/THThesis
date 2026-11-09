"""Per-edge |B| threshold, endpoint linear vs cubic Hermite, frozen before scoring."""
import argparse,ctypes,hashlib,json,math,shutil,subprocess,time
from pathlib import Path
import numpy as np
import torch
import b_weight_linearization as base
import run as runner
HERE=Path(__file__).resolve().parent
OUT=runner.ROOT/'output/gelu-edge-weight-threshold01-2026-11-04'
read=base.read
save=base.save
sha=runner.sha

def prepare(out):
 out.mkdir(parents=True,exist_ok=False)
 for n in ['edge_weight_t01_interpolation.py','edge_weight_t01_interpolation_native.cpp']:
  shutil.copy2(HERE/n,out/n)
 m=base.load_model();rows=[];masks=[];whashes=[]
 for i,b in enumerate(m.transformer.h):
  w=b.mlp.c_proj.weight.detach().numpy();large=np.abs(w.astype(np.float64))>=0.1
  masks.append(large.any(1));whashes.append(hashlib.sha256(w.tobytes()).hexdigest())
  rows.append(dict(layer=i,total_weights=int(w.size),linear_weights=int((~large).sum()),hermite_weights=int(large.sum()),equal_threshold=int((np.abs(w.astype(np.float64))==0.1).sum()),linear_channels=int((~large).any(1).sum()),hermite_channels=int(large.any(1).sum()),both_channels=int((large.any(1)&(~large).any(1)).sum())))
 assert all(r['linear_channels']==3072 for r in rows)
 np.save(out/'hermite_channels.npy',np.stack(masks))
 helper=runner.load_module(base.REF/'run_model.py','edge_reference')
 values,slopes=helper.coefficients(.5);np.savez(out/'table.npz',values=values,slopes=slopes)
 save(out/'weight_statistics.json',dict(layers=rows,weight_hashes=whashes,totals={k:sum(r[k] for r in rows) for k in rows[0] if k!='layer'}))
 # Same common pool across both cost cases, exact model, first test paragraph last position.
 captures={};handles=[]
 for i,b in enumerate(m.transformer.h):
  def capture(mod,args,result,i=i):captures[i]=args[0][0,-1].numpy().copy()
  handles.append(b.mlp.act.register_forward_hook(capture))
 tokens=read(base.REF/'token_ids.json')[0]
 with torch.inference_mode():m(**base.encoding(tokens),use_cache=False)
 for h in handles:h.remove()
 np.save(out/'proof_inputs_float32.npy',np.stack([captures[i] for i in range(12)]))
 flags=['-std=c++17','-O3','-fno-fast-math','-ffp-contract=off','-dynamiclib']
 subprocess.run(['clang++',*flags,str(out/'edge_weight_t01_interpolation_native.cpp'),'-o',str(out/'interpolation.dylib')],check=True)
 plan=dict(date='2026-11-04',threshold=0.1,rule='for each edge abs(c_proj.weight[i,j])<0.1 linear, >=0.1 Hermite',
  formula='y_j=sum_i linear(x_i)*W_small[i,j] + sum_i Hermite(x_i)*W_large[i,j] + bias_j',
  scope=[-64,64],interval=.5,cells=256,out_of_range='reject, never clamp',linear='direct GELU endpoint secant per cell; not fitted whole-channel affine, not interpolated Phi',
  arithmetic='float32 model/projections; float64 interpolation then float32 output; no fixed point in PPL',
  cases=['exact_erf','all_hermite','all_hermite_split_control','edge_mixed'],
  projection='all_hermite uses original addmm; split control and mixed use identical small-weight addmm then large-channel matmul/add',
  test_paragraphs=2185,scored_tokens=113711,top1='last position per paragraph vs exact erf',relative_ppl='100*(PPL/exact_erf_PPL-1)',
  proof_scope='isolated activation operations on 36864 shared exact-model inputs; includes repeated linear/Hermite operations where both needed; excludes matrix multiplication and full GPT-2 proof',
  proof_input_tokens=tokens,proof_position=len(tokens)-1,threads=4,batch=1,
  source_hashes={str(p):sha(p) for p in [base.REF/'manifest.json',base.REF/'baseline_erf.json',base.REF/'token_ids.json',HERE/'b_weight_linearization.py',HERE/'run.py']},
  files={p.name:sha(p) for p in out.iterdir() if p.is_file()})
 save(out/'plan.json',plan);(out/'plan.sha256').write_text(sha(out/'plan.json')+'\n')
 print(json.dumps(rows,indent=2),flush=True)

def assets(out):
 plan=read(out/'plan.json');assert sha(out/'plan.json')==(out/'plan.sha256').read_text().strip()
 for p,h in plan['source_hashes'].items():assert sha(Path(p))==h,p
 for n,h in plan['files'].items():assert sha(out/n)==h,n
 lib=ctypes.CDLL(str(out/'interpolation.dylib'));lib.interpolate.argtypes=[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_size_t,ctypes.c_int,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_void_p];lib.interpolate.restype=ctypes.c_int
 table=np.load(out/'table.npz');return plan,table,lib

class Interpolator(torch.nn.Module):
 def __init__(self,table,lib,linear):
  super().__init__();self.v=np.ascontiguousarray(table['values']);self.d=np.ascontiguousarray(table['slopes']);self.lib=lib;self.linear=int(linear);self.elements=0;self.lo=math.inf;self.hi=-math.inf
 def forward(self,x):
  x=x.contiguous();y=torch.empty_like(x);bounds=np.empty(2)
  assert x.dtype==torch.float32 and x.device.type=='cpu'
  assert self.lib.interpolate(x.data_ptr(),y.data_ptr(),x.numel(),self.linear,self.v.ctypes.data,self.d.ctypes.data,bounds.ctypes.data)==0
  self.elements+=x.numel();self.lo=min(self.lo,float(bounds[0]));self.hi=max(self.hi,float(bounds[1]));return y

class EdgeMLP(torch.nn.Module):
 def __init__(self,mlp,table,lib,mixed):
  super().__init__();self.c_fc=mlp.c_fc;self.dropout=mlp.dropout
  w=mlp.c_proj.weight.detach();mask=w.double().abs()>=0.1
  self.register_buffer('indices',mask.any(1).nonzero().flatten())
  self.register_buffer('small',torch.where(mask,0.,w))
  self.register_buffer('large',torch.where(mask,w,0.).index_select(0,self.indices))
  self.register_buffer('bias',mlp.c_proj.bias.detach())
  assert torch.equal(self.small.index_select(0,self.indices)+self.large,w.index_select(0,self.indices))
  self.first=Interpolator(table,lib,mixed);self.second=Interpolator(table,lib,False)
 def project(self,x):
  a=self.first(x);h=self.second(x.index_select(-1,self.indices))
  size=x.shape[:-1]+(self.small.shape[1],)
  y=torch.addmm(self.bias,a.reshape(-1,a.shape[-1]),self.small)
  y=y+torch.mm(h.reshape(-1,h.shape[-1]),self.large)
  return y.reshape(size)
 def forward(self,x):return self.dropout(self.project(self.c_fc(x)))

def install(m,case,table,lib):
 for b in m.transformer.h:
  if case=='all_hermite':b.mlp.act=Interpolator(table,lib,False)
  elif case!='exact_erf':b.mlp=EdgeMLP(b.mlp,table,lib,case=='edge_mixed')

def evaluate(out,case):
 plan,table,lib=assets(out);assert case in plan['cases']
 dest=out/'model'/case;dest.mkdir(parents=True,exist_ok=False)
 m=base.load_model();install(m,case,table,lib);ids=read(base.REF/'token_ids.json');ref=read(base.REF/'baseline_erf.json')
 rows=[];start=time.monotonic()
 with torch.inference_mode():
  for i,tokens in enumerate(ids):
   e=base.encoding(tokens);logits=m(**e,use_cache=False).logits;assert torch.isfinite(logits).all();count=len(tokens)-1
   loss=None if not count else torch.nn.functional.cross_entropy(logits[:,:-1].contiguous().view(-1,logits.shape[-1]),e['input_ids'][:,1:].contiguous().view(-1)).item()
   row=dict(sample=i,scored_tokens=count,nll=loss,last_top1=logits[0,-1].argmax().item());rows.append(row)
   if case=='exact_erf':assert row==ref['samples'][i]
   if i%400==0:print(case,i+1,round(time.monotonic()-start,1),flush=True)
 count=sum(r['scored_tokens'] for r in rows);loss=math.fsum(r['nll']*r['scored_tokens'] for r in rows if r['scored_tokens'])/count;ppl=math.exp(loss)
 acts=[]
 for b in m.transformer.h:
  if isinstance(b.mlp,EdgeMLP):acts.extend([b.mlp.first,b.mlp.second])
  elif case=='all_hermite':acts.append(b.mlp.act)
 operations=dict(linear=sum(a.elements for a in acts if a.linear),hermite=sum(a.elements for a in acts if not a.linear),input_min=min((a.lo for a in acts),default=None),input_max=max((a.hi for a in acts),default=None))
 result=dict(case=case,ppl=ppl,relative_ppl_pct=100*(ppl/ref['ppl']-1),matching_paragraphs=sum(r['last_top1']==rr['last_top1'] for r,rr in zip(rows,ref['samples'])),paragraphs=len(rows),scored_tokens=count,seconds=time.monotonic()-start,operations=operations,samples=rows)
 save(dest/'result.json',result);print('DONE',case,{k:result[k] for k in ['ppl','relative_ppl_pct','matching_paragraphs','seconds']},flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','evaluate']);p.add_argument('output',type=Path);p.add_argument('--case');a=p.parse_args()
 if a.action=='prepare':prepare(a.output)
 else:evaluate(a.output,a.case)
