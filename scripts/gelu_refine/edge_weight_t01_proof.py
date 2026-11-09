"""Frozen common-input per-edge activation benchmark, full duplicate-work accounting."""
import argparse,hashlib,json,math,os,shutil,statistics,subprocess
from fractions import Fraction
from pathlib import Path
import mpmath as mp
import numpy as np
import edge_weight_t01_interpolation as model
from prepare_b_weight_proof import rn,gelu,deriv
S,C=2**24,2**40
ROOT=model.runner.ROOT
SOURCE=ROOT/'scripts/gelu_proof_bench/src/bin/edge_weight_t01_bench.rs'
BINARY=ROOT/'scripts/gelu_proof_bench/target/release/edge_weight_t01_bench'
read=model.read;save=model.save;sha=model.sha

def integer(x,co):
 j=min((x+64*S)//(S//2),255);t=x+64*S-j*(S//2);degree=len(co[j])-1
 return sum(a*t**k*S**(degree-k) for k,a in enumerate(co[j]))//S**degree

def prepare(parent):
 model.assets(parent)
 out=parent/'proof';out.mkdir();(out/'cases').mkdir();(out/'source').mkdir()
 for p in [SOURCE,Path(__file__).resolve()]:shutil.copy2(p,out/'source'/p.name)
 xs=np.load(parent/'proof_inputs_float32.npy');assert xs.shape==(12,3072)
 quant=np.rint(xs.astype(np.float64)*S).astype(np.int64);np.save(out/'inputs.npy',quant)
 hi=np.flatnonzero(np.load(parent/'hermite_channels.npy').reshape(-1)).tolist();assert len(hi)==36864
 mp.mp.dps=110;tables={k:[] for k in ['linear','hermite']};ideal={k:[] for k in tables}
 for j in range(256):
  a=mp.mpf(-64)+mp.mpf(j)/2;h=mp.mpf('.5');f0,f1=gelu(a),gelu(a+h);d0,d1=deriv(a),deriv(a+h)
  coeffs=dict(linear=[f0,(f1-f0)/h],hermite=[f0,d0,3*(f1-f0)/h**2-(2*d0+d1)/h,2*(f0-f1)/h**3+(d0+d1)/h**2])
  for mode,co in coeffs.items():
   tables[mode].append([rn(v*C) for v in co]);ideal[mode].append([mp.nstr(v,110) for v in co])
 save(out/'coefficients.json',dict(integer=tables,ideal=ideal))
 flat=quant.reshape(-1).tolist();cases={}
 for name in ['all_hermite','edge_mixed']:
  groups=[]
  assignments=[('hermite',list(range(36864)))] if name=='all_hermite' else [('hermite',hi),('linear',list(range(36864)))]
  for mode,indices in assignments:
   inputs=[flat[i] for i in indices];co=tables[mode];ys=[integer(x,co) for x in inputs]
   # Independent rational arithmetic checks every saved output.
   for x,y in zip(inputs,ys):
    j=min((x+64*S)//(S//2),255);t=Fraction(x+64*S-j*(S//2),S)
    assert math.floor(sum(Fraction(v)*t**k for k,v in enumerate(co[j])))==y
   groups.append(dict(mode=mode,indices=indices,inputs=inputs,expected_outputs=ys,coefficients=co))
  path=out/'cases'/f'{name}.json';save(path,dict(id=name,input_scale=S,output_scale=C,input_count=36864,scope=[-64,64],groups=groups))
  cases[name]=dict(file=str(path.relative_to(out)),sha256=sha(path),hermite_operations=len(assignments[0][1]),linear_operations=0 if name=='all_hermite' else 36864)
 plan=dict(cases=cases,rounds=[dict(round=i+1,order=['all_hermite','edge_mixed'] if i%2==0 else ['edge_mixed','all_hermite']) for i in range(6)],
  scope=[-64,64],interval=.5,input_count=36864,input_scale=S,output_scale=C,rounding='nearest-even coefficients, last floor once',threads=4,
  sample='first test paragraph final token in each of 12 exact-model layers; all 3072 channels',
  statement='all_H proves 36864 H; mixed proves 36864 linear and 36864 H on overlapping fixed coordinates. Public coordinate order and threshold policy authenticated by Python manifest validator. No matrix multiplication, upstream model, or edge-policy enforcement inside circuit.',
  time='sum create_proof+finalize of both groups; excludes keygen/setup/verification',memory='whole process sampled RSS while proving, both groups resident; not table size or full GPT model memory',
  parent_plan_sha256=sha(parent/'plan.json'),source_sha256=sha(SOURCE),binary_sha256=sha(BINARY),driver_sha256=sha(Path(__file__)),inputs_sha256=sha(out/'inputs.npy'),coefficients_sha256=sha(out/'coefficients.json'))
 save(out/'plan.json',plan);(out/'plan.sha256').write_text(sha(out/'plan.json')+'\n')
 print('Proof data prepared; 36864 linear + 36864 H vs 36864 H',flush=True)

def validate(parent):
 model.assets(parent);out=parent/'proof';p=read(out/'plan.json');assert sha(out/'plan.json')==(out/'plan.sha256').read_text().strip()
 for field,path in [('parent_plan_sha256',parent/'plan.json'),('source_sha256',SOURCE),('binary_sha256',BINARY),('driver_sha256',Path(__file__)),('inputs_sha256',out/'inputs.npy'),('coefficients_sha256',out/'coefficients.json')]:assert p[field]==sha(path),field
 flat=np.load(out/'inputs.npy').reshape(-1).tolist();hi=np.flatnonzero(np.load(parent/'hermite_channels.npy').reshape(-1)).tolist();co=read(out/'coefficients.json')['integer']
 for name,meta in p['cases'].items():
  path=out/meta['file'];assert sha(path)==meta['sha256'];case=read(path)
  assert len(case['groups'])==(1 if name=='all_hermite' else 2)
  for g in case['groups']:
   indices=hi if g['mode']=='hermite' and name=='edge_mixed' else list(range(36864))
   assert g['indices']==indices and g['inputs']==[flat[i] for i in indices]
   assert g['coefficients']==co[g['mode']]
   assert g['expected_outputs']==[integer(x,co[g['mode']]) for x in g['inputs']]
 return p

def command(args,log,env):
 with log.open('x') as f:subprocess.run(list(map(str,args)),stdout=f,stderr=subprocess.STDOUT,env=env,check=True)

def check(parent):
 p=validate(parent);out=parent/'proof';dest=out/'checks';dest.mkdir()
 env={**os.environ,'RAYON_NUM_THREADS':'4','EDGE_WEIGHT_CHECKS_ONLY':'1'}
 for name,meta in p['cases'].items():
  print('CHECK',name,flush=True);command([BINARY,out/meta['file'],dest/name,out/'params',0],dest/f'{name}.log',env)
  assert read(dest/name/'checks.json')['passed']
 save(out/'preflight.json',dict(passed=True,plan_sha256=sha(out/'plan.json'),checks={n:sha(dest/n/'checks.json') for n in p['cases']}))

def run(parent):
 p=validate(parent);out=parent/'proof';pre=read(out/'preflight.json');assert pre['passed'] and pre['plan_sha256']==sha(out/'plan.json')
 # Numerical audit is completed in a separate program before timing.
 audit=read(parent/'audit.json');assert audit['passed']
 assert audit['proof_source_sha256']==sha(SOURCE) and audit['proof_binary_sha256']==sha(BINARY)
 for n,h in pre['checks'].items():assert sha(out/'checks'/n/'checks.json')==h
 dest=out/'runs';dest.mkdir();env={**os.environ,'RAYON_NUM_THREADS':'4'};env.pop('EDGE_WEIGHT_CHECKS_ONLY',None)
 command([BINARY,'params',out/'params'],dest/'params.log',env)
 save(out/'execution_freeze.json',dict(plan_sha256=sha(out/'plan.json'),audit_sha256=sha(parent/'audit.json'),params={p.name:sha(p) for p in (out/'params').glob('*.bin')}))
 for rd in p['rounds']:
  for case in rd['order']:
   name=f"round_{rd['round']}_{case}";print('PROVE',name,flush=True)
   command([BINARY,out/p['cases'][case]['file'],dest/name,out/'params',1],dest/f'{name}.log',env)
 report(parent)

def report(parent):
 p=validate(parent);out=parent/'proof';rows={};maximum_gap=0
 for case in p['cases']:
  raw=[]
  for rd in p['rounds']:
   d=out/'runs'/f"round_{rd['round']}_{case}";result=read(d/'results.json');assert result['proof_and_wrong_public_output_tamper_rejected'];assert len(result['trials'])==2
   for r in result['trials']:
    trace=read(d/f"trial_{r['trial']}_memory.json");assert r['verified'];assert r['peak_proving_resident_bytes']==max(t['resident_bytes'] for t in trace)
    maximum_gap=max(maximum_gap,r['max_sampling_gap_seconds'])
    assert math.isclose(r['proving_seconds'],r['hermite_proving_seconds']+r['linear_proving_seconds'],rel_tol=1e-15)
    for mode in (['hermite'] if case=='all_hermite' else ['hermite','linear']):assert (d/f"trial_{r['trial']}_{mode}.proof").stat().st_size>0
    if not r['warmup']:raw.append(r)
  rows[case]=dict(proving_seconds_median=statistics.median(r['proving_seconds'] for r in raw),peak_rss_mib=max(r['peak_proving_resident_bytes'] for r in raw)/2**20,median_peak_rss_mib=statistics.median(r['peak_proving_resident_bytes'] for r in raw)/2**20,rounds=raw,
   coefficient_bytes=(256*4*8 if case=='all_hermite' else 256*6*8),formal_proofs=sum(r['proof_count'] for r in raw))
 a,b=rows['all_hermite'],rows['edge_mixed'];summary=dict(passed=True,cases=rows,proving_pct_change=100*(b['proving_seconds_median']/a['proving_seconds_median']-1),memory_pct_change=100*(b['peak_rss_mib']/a['peak_rss_mib']-1),paired_faster_rounds=sum(y['proving_seconds']<x['proving_seconds'] for x,y in zip(a['rounds'],b['rounds'])),paired_less_memory_rounds=sum(y['peak_proving_resident_bytes']<x['peak_proving_resident_bytes'] for x,y in zip(a['rounds'],b['rounds'])),max_sampling_gap_seconds=maximum_gap)
 save(out/'summary.json',summary);print(json.dumps({k:v for k,v in summary.items() if k!='cases'},indent=2),flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','check','run','report']);p.add_argument('parent',type=Path);a=p.parse_args();globals()[a.action](a.parent.resolve())
