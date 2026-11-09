"""Prepare fixed-channel local proofs; never run a timed proof here.

All three cases cover the same exact-model, final-token activations in all
12 layers. Each public coordinate is (layer, channel), not a free witness.
The affine / Hermite subsets and their order are fixed in each proving key.
"""
import argparse
from fractions import Fraction
import hashlib
import itertools
import json
from pathlib import Path
import shutil

import mpmath as mp
import numpy as np
import torch

import b_weight_linearization as model_run

S, C, BIAS = 1 << 24, 1 << 40, 1 << 47
ROOT = Path(__file__).resolve().parents[2]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def save(p, x):
    Path(p).write_text(json.dumps(x, indent=2, ensure_ascii=False) + '\n')


def read(p):
    return json.loads(Path(p).read_text())


def rn(x):
    low = mp.floor(x)
    delta = x - low
    return int(low + (delta > mp.mpf('.5') or (delta == mp.mpf('.5') and int(low) % 2)))


def gelu(x):
    return x * mp.erfc(-x / mp.sqrt(2)) / 2


def deriv(x):
    return mp.erfc(-x / mp.sqrt(2)) / 2 + x * mp.exp(-x*x/2)/mp.sqrt(2*mp.pi)


def h_eval(x, coefficients):
    assert -64*S <= x <= 64*S
    j = min((x+64*S)//(S//2), 255)
    t = x + 64*S - j*(S//2)
    num = sum(a*t**k*S**(3-k) for k,a in enumerate(coefficients[j]))
    y,r = divmod(num,S**3)
    assert -BIAS <= y < BIAS and 0 <= r < S**3
    return y


def a_eval(x, co):
    assert -64*S <= x <= 64*S
    y,r = divmod(co[0]*x+co[1]*S,S)
    assert -BIAS <= y < BIAS and 0 <= r < S
    return y


def main(parent, out):
    parent=parent.resolve();out=out.resolve()
    assert not out.exists(), 'new proof directory required'
    plan,fit,h,masks,_ = model_run.assets(parent)
    assert plan['hermite_interval'] == .5 and plan['scope'] == [-64,64]
    out.mkdir();(out/'source').mkdir();(out/'cases').mkdir()
    for name in ['freeze.json','freeze.sha256','plan.json','plan.sha256','affine_and_importance.npz','masks.npz','hermite.npz']:
        shutil.copy2(parent/name,out/'source'/name)
    source_hashes={name:sha(parent/name) for name in ['freeze.json','plan.json','affine_and_importance.npz','masks.npz','hermite.npz','data/calibration_tokens.json']}
    model=model_run.load_model();captures={};handles=[]
    for layer,block in enumerate(model.transformer.h):
        def capture(module,args,output,layer=layer):
            captures[layer]=args[0][0,-1,:].detach().numpy().copy()
        handles.append(block.mlp.act.register_forward_hook(capture))
    tokens=read(parent/'data/calibration_tokens.json')[0]
    with torch.inference_mode():model(**model_run.encoding(tokens),use_cache=False)
    for hook in handles:hook.remove()
    assert sorted(captures)==list(range(12))
    raw=np.stack([captures[i] for i in range(12)])
    assert raw.shape==(12,3072) and raw.dtype==np.float32 and np.isfinite(raw).all()
    assert raw.min()>=-64 and raw.max()<=64
    weight_hashes=[]
    for i,block in enumerate(model.transformer.h):
        b=block.mlp.c_proj.weight.detach().numpy()
        importance=np.sqrt((b.astype(np.float64)**2).sum(1))
        assert np.array_equal(importance,fit['importance'][i])
        weight_hashes.append(hashlib.sha256(b.tobytes()).hexdigest())
    quant=np.rint(raw.astype(np.float64)*S).astype(np.int64)
    np.savez(out/'inputs.npz',raw=raw,quantized=quant)
    save(out/'input_manifest.json',dict(model='same exact-erf model; one common input pool for all methods',
        paragraphs=1,calibration_paragraph_index=0,token_position=len(tokens)-1,tokens=tokens,
        order='flat index=layer*3072+channel; 12 layers, all 3072 channels',input_count=int(raw.size),
        source_hashes=source_hashes,c_proj_float32_c_order_sha256_by_layer=weight_hashes,
        input_min=float(raw.min()),input_max=float(raw.max()),inputs_sha256=sha(out/'inputs.npz'),
        caveat='Common exact-model inputs isolate local activation cost; not each mixed model\'s propagated inputs.'))
    del model
    mp.mp.dps=110
    hc=[];ideal=[]
    for j in range(256):
        left=mp.mpf(-64)+mp.mpf(j)/2;w=mp.mpf('.5')
        f0,f1=gelu(left),gelu(left+w);d0,d1=deriv(left),deriv(left+w)
        co=[f0,d0,3*(f1-f0)/w**2-(2*d0+d1)/w,2*(f0-f1)/w**3+(d0+d1)/w**2]
        ideal.append([mp.nstr(v,110) for v in co]);hc.append([rn(v*C) for v in co])
    # Float64 fitted values are the frozen model data; convert those exact binary values.
    af=np.stack([fit['alpha'],fit['beta']],axis=2).reshape(-1,2)
    ac=[[rn(mp.mpf(float(a))*C),rn(mp.mpf(float(b))*C)] for a,b in af]
    save(out/'coefficient_reference.json',dict(hermite_ideal=ideal,hermite_integer=hc,affine_integer=ac,
        formula='H(t)=sum(c[k]/C*(t/S)^k); affine=(A/C)*(X/S)+B/C',
        hermite_source='110 digit exact erf endpoint values and derivatives at half-unit nodes',
        affine_source='exact binary float64 alpha/beta from frozen fit; nearest-even coefficient rounding'))
    xs=quant.reshape(-1).tolist();hy=[h_eval(x,hc) for x in xs]
    scenarios={};audits=[]
    for case_id in ['all_hermite','lowB_768','lowB_1536']:
        keep=masks[case_id].reshape(-1).astype(bool)
        hi=np.flatnonzero(keep).tolist();ai=np.flatnonzero(~keep).tolist()
        assert sorted(hi+ai)==list(range(36864)) and not set(hi)&set(ai)
        assert np.all((~keep.reshape(12,3072)).sum(1)=={'all_hermite':0,'lowB_768':768,'lowB_1536':1536}[case_id])
        groups=[]
        for mode,indices in [('hermite',hi),('affine',ai)]:
            if not indices:continue
            gx=[xs[i] for i in indices]
            coeff=[ac[i] for i in indices] if mode=='affine' else hc
            gy=[a_eval(x,co) for x,co in zip(gx,coeff)] if mode=='affine' else [hy[i] for i in indices]
            # Independent rational implementation for every input, not a sample.
            for x,y,i in zip(gx,gy,indices):
                if mode=='affine':
                    value=Fraction(ac[i][0],C)*Fraction(x,S)+Fraction(ac[i][1],C)
                else:
                    j=min((x+64*S)//(S//2),255);t=Fraction(x+64*S-j*(S//2),S)
                    value=sum(Fraction(co,C)*t**k for k,co in enumerate(hc[j]))
                assert (value*C).__floor__()==y
            group=dict(mode=mode,indices=indices,inputs=gx,expected_outputs=gy,coefficients=coeff)
            groups.append(group)
        merged=[None]*36864
        for group in groups:
            for i,x,y in zip(group['indices'],group['inputs'],group['expected_outputs']):
                assert merged[i] is None and xs[i]==x
                merged[i]=y
        assert all(y is not None for y in merged)
        expected=np.where(keep,np.array(hy,dtype=np.int64),np.array([a_eval(x,co) for x,co in zip(xs,ac)],dtype=np.int64)).tolist()
        assert merged==expected
        data=dict(id=case_id,input_scale=S,output_scale=C,input_count=36864,scope=[-64,64],groups=groups)
        save(out/'cases'/f'{case_id}.json',data)
        scenarios[case_id]=dict(file=f'cases/{case_id}.json',sha256=sha(out/'cases'/f'{case_id}.json'),hermite_count=len(hi),affine_count=len(ai),proofs_per_trial=len(groups))
        float_y=raw.astype(np.float64).reshape(-1)*fit['alpha'].reshape(-1)+fit['beta'].reshape(-1)
        # Frozen Hermite float64 evaluation, matching the intended polynomial algebra.
        xx=raw.astype(np.float64).reshape(-1);z=-np.abs(xx)
        j=np.minimum(np.floor((z+64)/.5).astype(int),127)
        t=(z-(-64+j*.5))/.5;u=1-t
        yy=u*u*(1+2*t)*h['values'][j]+t*u*u*.5*h['slopes'][j]+t*t*(3-2*t)*h['values'][j+1]-t*t*u*.5*h['slopes'][j+1]
        yy=np.where(xx>0,xx+yy,yy)
        float_y=np.where(keep,yy,float_y)
        difference=np.asarray(merged,dtype=np.float64)/C-float_y
        audits.append(dict(case=case_id,all_36864_coordinates_once=True,split_merge_exact=True,
            all_inputs_match_common_pool=True,all_integer_outputs_match_independent_fraction=True,
            fixedpoint_minus_float64_formula_mean_abs=float(np.abs(difference).mean()),
            fixedpoint_minus_float64_formula_max_abs=float(np.abs(difference).max())))
    rounds=[dict(round=i+1,order=list(p)) for i,p in enumerate(itertools.permutations(scenarios))]
    proof_plan=dict(scope=[-64,64],input_count=36864,source_model_freeze_sha256=source_hashes['freeze.json'],
        cases=scenarios,rounds=rounds,warmups_per_process=1,formal_per_process=1,threads=4,
        input_scale=S,coefficient_and_output_scale=C,rounding='nearest-even input and coefficients; one final floor',
        hermite_interval=.5,hermite_cells=256,affine_fit='frozen per-layer, per-channel',
        hermite_fixedpoint_note='Direct full 256-cell table represents same ideal Hermite as parent symmetric half-table; fixedpoint rounding differs from float64 model and is audited separately',
        binding='fixed coordinate partition, public X/Y, affine coefficients fixed in verification key',
        metrics='sum of create_proof+finalize for all groups; sum of verification and proof bytes; process RSS throughout sequential group proving',
        memory='both group keys, parameters, witnesses and retained allocations resident; excludes key-generation time; sampled, not guaranteed peak',
        new_params='shared k16 generated only as benchmark SRS, lower k obtained by downsizing; no production trusted-setup claim',
        caveat='Local activation cost only; fixed-point quality is separate from parent float32-model PPL; no inferred full-model speedup',
        source_files={str(Path(__file__).resolve()):sha(__file__)})
    save(out/'plan.json',proof_plan);(out/'plan.sha256').write_text(sha(out/'plan.json')+'\n')
    save(out/'preparation_validation.json',dict(passed=True,cases=audits,source_hashes=source_hashes))
    shutil.copy2(__file__,out/'source'/Path(__file__).name)
    print('PREPARED; no timed proofs run',out,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('parent',type=Path);p.add_argument('output',type=Path)
    a=p.parse_args();main(a.parent,a.output)
