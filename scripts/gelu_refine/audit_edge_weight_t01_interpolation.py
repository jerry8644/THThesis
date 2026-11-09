"""Separate direct endpoint/edge/Fraction audit of frozen experiment inputs."""
import argparse,hashlib,math
from fractions import Fraction
from pathlib import Path
import mpmath as mp
import numpy as np
import torch
import edge_weight_t01_interpolation as ex
import edge_weight_t01_proof as proof

def audit(out):
 plan,table,lib=ex.assets(out);p=proof.validate(out)
 m=ex.base.load_model();stats=ex.read(out/'weight_statistics.json');masks=np.load(out/'hermite_channels.npy');raw=np.load(out/'proof_inputs_float32.npy')
 mp.mp.dps=90
 # Independent endpoint Vandermonde solve for Hermite; secant for linear.
 co=ex.read(out/'proof/coefficients.json')['integer'];maximum_coefficient_rounding=mp.mpf(0)
 for j in range(256):
  a=mp.mpf(-64)+mp.mpf(j)/2;h=mp.mpf('.5')
  f=lambda x:x*(1+mp.erf(x/mp.sqrt(2)))/2
  df=lambda x:(1+mp.erf(x/mp.sqrt(2)))/2+x*mp.exp(-x*x/2)/mp.sqrt(2*mp.pi)
  # erf cancellation in deep negative tails cannot affect coefficient rounding (all zero).
  y0,y1,d0,d1=f(a),f(a+h),df(a),df(a+h)
  mat=mp.matrix([[1,0,0,0],[1,h,h*h,h**3],[0,1,0,0],[0,1,2*h,3*h*h]])
  hs=list(mp.lu_solve(mat,mp.matrix([y0,y1,d0,d1])))
  expected={'linear':[y0,(y1-y0)/h],'hermite':hs}
  for mode,cc in expected.items():
   for value,q in zip(cc,co[mode][j]):
    error=abs(value*proof.C-q);maximum_coefficient_rounding=max(maximum_coefficient_rounding,error)
    assert error<=mp.mpf('.50000000000000000000000000001'),(j,mode,str(error))
 # Independent Fraction calculation for every saved proof result and all edge points.
 count=0
 for case in p['cases'].values():
  c=ex.read(out/'proof'/case['file'])
  for g in c['groups']:
   for x,y in zip(g['inputs'],g['expected_outputs']):
    j=min((x+64*proof.S)*2//proof.S,255);t=Fraction(x,proof.S)-Fraction(-128+j,2)
    val=sum(Fraction(v)*t**k for k,v in enumerate(co[g['mode']][j]));assert val.numerator//val.denominator==y;count+=1
 # Native outputs checked against independent non-reflected, high precision endpoint polynomials.
 grids=np.arange(-64,64.0001,.5,dtype=np.float32)
 test=np.unique(np.concatenate([grids,np.nextafter(grids[1:],np.float32(-np.inf)),np.nextafter(grids[:-1],np.float32(np.inf)),raw.reshape(-1)[::7],np.array([-.3,-.1,0,.1,.3],dtype=np.float32)]))
 errors={};points=np.linspace(-8,8,129,dtype=np.float32)
 for mode in ['linear','hermite']:
  act=ex.Interpolator(table,lib,mode=='linear');x=torch.from_numpy(test);got=act(x).numpy()
  z=-np.abs(test.astype(np.float64));j=np.minimum(np.floor((z+64)*2).astype(int),127);t=(z+64-j*.5)*2;u=1-t;v=table['values'];d=table['slopes']
  if mode=='linear':expected=u*v[j]+t*v[j+1]
  else:expected=u*u*(1+2*t)*v[j]+t*u*u*.5*d[j]+t*t*(3-2*t)*v[j+1]-t*t*u*.5*d[j+1]
  expected=np.where(test>0,test.astype(np.float64)+expected,expected).astype(np.float32)
  assert np.array_equal(got,expected),mode
  selected=act(torch.from_numpy(points)).numpy();maximum=0.
  for xx,yy in zip(points,selected):
   xx=mp.mpf(float(xx));a=mp.floor(xx*2)/2;h=mp.mpf('.5');tt=(xx-a)/h
   f=lambda x:x*mp.erfc(-x/mp.sqrt(2))/2
   df=lambda x:mp.erfc(-x/mp.sqrt(2))/2+x*mp.exp(-x*x/2)/mp.sqrt(2*mp.pi)
   if mode=='linear':v=(1-tt)*f(a)+tt*f(a+h)
   else:v=(1-tt)**2*(1+2*tt)*f(a)+tt*(1-tt)**2*h*df(a)+tt**2*(3-2*tt)*f(a+h)-tt**2*(1-tt)*h*df(a+h)
   rounded=np.float32(float(v));gap=abs(float(yy)-float(rounded));ulp=abs(float(np.spacing(rounded)))
   assert gap<=max(ulp,1e-44),(mode,str(xx),gap,ulp)
   maximum=max(maximum,gap)
  errors[mode]=dict(native_numpy_bitwise_points=len(test),high_precision_points=len(points),max_abs_difference_from_ideal_float32=maximum)
 # Verify per-edge decisions, independent explicit edge sums, and rounded projection error bound.
 edge_checks=[];eps=2**-24;gamma=3072*eps/(1-3072*eps)
 for i,b in enumerate(m.transformer.h):
  w=b.mlp.c_proj.weight.detach();wn=w.numpy();assert hashlib.sha256(wn.tobytes()).hexdigest()==stats['weight_hashes'][i]
  mask=w.double().abs()>=0.1;assert np.array_equal(mask.any(1).numpy(),masks[i]);part=ex.EdgeMLP(b.mlp,table,lib,True)
  x=torch.from_numpy(np.stack([raw[i],np.linspace(-5,4,3072,dtype=np.float32)]))
  l=part.first(x).double();h=ex.Interpolator(table,lib,False)(x).double()
  # Explicit per-edge tensor and sum, independent from the two matrix multiplication implementation.
  terms=torch.where(mask.unsqueeze(0),h.unsqueeze(-1),l.unsqueeze(-1))*w.double().unsqueeze(0)
  direct=terms.sum(1)+b.mlp.c_proj.bias.detach().double()
  split=l@part.small.double()+h.index_select(1,part.indices)@part.large.double()+part.bias.double()
  assert torch.allclose(direct,split,rtol=0,atol=1e-12)
  actual=part.project(x).double();bound=4*gamma*terms.abs().sum(1)+8*eps*part.bias.double().abs()+1e-12
  assert torch.all((actual-direct).abs()<=bound)
  edge_checks.append(dict(layer=i,edge_rule_verified=True,explicit_sum_max_abs_difference=float((direct-split).abs().max()),float32_projection_max_abs_difference=float((actual-direct).abs().max()),conservative_forward_roundoff_bound_passed=True))
 result=dict(passed=True,weight_hashes_and_thresholds_verified=True,per_edge_checks=edge_checks,interpolation=errors,independent_integer_outputs=count,coefficient_rounding_max=str(maximum_coefficient_rounding),proof_source_sha256=ex.sha(proof.SOURCE),proof_binary_sha256=ex.sha(proof.BINARY),plan_sha256=ex.sha(out/'plan.json'),proof_plan_sha256=ex.sha(out/'proof/plan.json'),scope='formula, all integer outputs, thresholds, explicit edge sums, conservative float32 projection bound; full-model scores audited separately',auditor_source_sha256=ex.sha(Path(__file__)))
 ex.save(out/'audit.json',result);print('Independent endpoint/edge/integer checks passed',flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('output',type=Path);a=p.parse_args();audit(a.output.resolve())
