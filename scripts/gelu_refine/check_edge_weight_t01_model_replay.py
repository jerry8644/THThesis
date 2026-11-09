"""Replay selected complete model samples with separate NumPy interpolation."""
import argparse,math
from pathlib import Path
import numpy as np
import torch
import edge_weight_t01_interpolation as ex

class Reference(torch.nn.Module):
 def __init__(self,act):
  super().__init__();self.values=act.v.copy();self.slopes=act.d.copy();self.linear=act.linear
 def forward(self,x):
  a=x.detach().numpy().astype(np.float64);assert np.isfinite(a).all() and a.min()>=-64 and a.max()<=64
  z=-np.abs(a);index=np.minimum(np.floor((z+64)*2).astype(np.int64),127)
  t=(z-(-64+index*.5))/.5;u=1-t
  if self.linear:y=u*self.values[index]+t*self.values[index+1]
  else:y=u*u*(1+2*t)*self.values[index]+t*u*u*.5*self.slopes[index]+t*t*(3-2*t)*self.values[index+1]-t*t*u*.5*self.slopes[index+1]
  return torch.from_numpy(np.where(a>0,a+y,y).astype(np.float32))

def replay(out):
 plan,table,lib=ex.assets(out);ids=ex.read(ex.base.REF/'token_ids.json');checks=[]
 m=ex.base.load_model();captured={};handles=[]
 for layer,block in enumerate(m.transformer.h):
  def hook(mod,args,result,layer=layer):captured[layer]=args[0][0,-1].numpy().copy()
  handles.append(block.mlp.act.register_forward_hook(hook))
 with torch.inference_mode():m(**ex.base.encoding(ids[0]),use_cache=False)
 for h in handles:h.remove()
 raw=np.stack([captured[i] for i in range(12)])
 assert np.array_equal(raw,np.load(out/'proof_inputs_float32.npy'))
 assert np.array_equal(np.rint(raw.astype(np.float64)*2**24).astype(np.int64),np.load(out/'proof/inputs.npy'))
 del m
 for case in ['all_hermite','all_hermite_split_control','edge_mixed']:
  m=ex.base.load_model();ex.install(m,case,table,lib);result=ex.read(out/'model'/case/'result.json')
  samples=[0,1000,2184];original={}
  with torch.inference_mode():
   for i in samples:
    inp=ex.base.encoding(ids[i]);logits=m(**inp,use_cache=False).logits
    nll=torch.nn.functional.cross_entropy(logits[:,:-1].contiguous().view(-1,logits.shape[-1]),inp['input_ids'][:,1:].contiguous().view(-1)).item()
    assert nll==result['samples'][i]['nll'];assert logits[0,-1].argmax().item()==result['samples'][i]['last_top1'];original[i]=logits.clone()
  for b in m.transformer.h:
   if isinstance(b.mlp,ex.EdgeMLP):b.mlp.first=Reference(b.mlp.first);b.mlp.second=Reference(b.mlp.second)
   else:b.mlp.act=Reference(b.mlp.act)
  with torch.inference_mode():
   for i in samples:
    logits=m(**ex.base.encoding(ids[i]),use_cache=False).logits
    assert torch.equal(logits,original[i]),(case,i,float((logits-original[i]).abs().max()))
    checks.append(dict(case=case,sample=i,saved_nll_and_top1_reproduced=True,numpy_reference_all_logits_bitwise_equal=True))
 ex.save(out/'model_replay_audit.json',dict(passed=True,proof_inputs_recaptured_bitwise=True,quantization_recomputed=True,checks=checks,source_sha256=ex.sha(Path(__file__)),frozen_model_plan_sha256=ex.sha(out/'plan.json')))
 print('All 9 saved full-model samples and separate NumPy logits reproduced bitwise',flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('output',type=Path);a=p.parse_args();replay(a.output.resolve())
