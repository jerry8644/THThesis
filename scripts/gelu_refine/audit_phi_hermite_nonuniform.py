"""Audit frozen nonuniform cubic Phi-Hermite candidates, then multiply by x.

CLI: python audit_phi_hermite_nonuniform.py OUTPUT_FOLDER
candidate_freeze.json: candidates [{id,nodes_file,nodes_sha256}], selected_id.
Local coordinate is u=x-left (not M*u). No proof or model experiment is run.
"""
import argparse
from bisect import bisect_right
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import shutil

import mpmath as mp
import numpy as np
from scipy.integrate import quad
from scipy.special import ndtr
import equal_mae_accuracy as core

ROOT=Path(__file__).resolve().parents[2]
S,C=1<<24,1<<40
REFERENCE=ROOT/'output/gelu-phi-hermite-small-proof-2026-11-03/accuracy.json'
INPUTS=ROOT/'output/gelu-phi-hermite-small-proof-2026-11-03/H05.json'

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def save(path,value):
    path=Path(path);assert not path.exists(),f'Refuse overwrite: {path}'
    path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value,indent=2)+'\n')

def nstr(x):return mp.nstr(x,70)

def read_nodes(path):
    raw=json.loads(Path(path).read_text())
    if isinstance(raw,dict):raw=raw['nodes']
    nodes=[mp.mpf(v) if isinstance(v,float) else mp.mpf(str(v)) for v in raw]
    assert len(nodes)>=2 and nodes[0]==-4 and nodes[-1]==2
    assert all(a<b for a,b in zip(nodes[:-1],nodes[1:]))
    assert all(v*S==mp.floor(v*S) for v in nodes),'Nodes must be exact multiples of 2^-24'
    return nodes

def coefficients(nodes):
    result=[]
    for a,b in zip(nodes[:-1],nodes[1:]):
        h=b-a;f0,f1=core.phi(a),core.phi(b);d0,d1=core.density(a),core.density(b)
        result.append([f0,d0,3*(f1-f0)/h**2-(2*d0+d1)/h,2*(f0-f1)/h**3+(d0+d1)/h**2])
    return result

def summarize(nodes,ideal,quantized):
    areas=[];maximum=mp.mpf(0);max_at=None;roots_total=0;cells=[]
    fifth_roots=[mp.mpf(-3),-mp.sqrt(2),mp.mpf(0),mp.sqrt(2),mp.mpf(3)]
    integer_coefficients=[[int(mp.nint(v*C)) for v in co] for co in ideal]
    co_rows=[[mp.mpf(v)/C for v in co] for co in integer_coefficients] if quantized else ideal
    for a,b,co in zip(nodes[:-1],nodes[1:],co_rows):
        h=b-a;pc=[mp.mpf(0)]*5
        for k,v in enumerate(co):pc[k]+=a*v;pc[k+1]+=v
        def error_d(x,d):
            u=x-a
            return core.derivative(x,d)-mp.fsum(pc[k]*mp.factorial(k)/mp.factorial(k-d)*u**(k-d) for k in range(d,len(pc)))
        critical=[x for x in fifth_roots if a<x<b];all_roots={}
        for d in [4,3,2,1,0]:
            critical=core.roots_monotonic(lambda x:error_d(x,d),[a]+[x for x in critical if a<x<b]+[b]);all_roots[d]=critical
        error=lambda x:core.gelu(x)-mp.fsum(v*(x-a)**k for k,v in enumerate(pc))
        primitive_error=lambda x:core.primitive(x)-mp.fsum(v*(x-a)**(k+1)/(k+1) for k,v in enumerate(pc))
        points=sorted(set([a,b]+[x for x in all_roots[0] if a<x<b]));roots_total+=len(points)-2
        area=mp.fsum(abs(primitive_error(r)-primitive_error(l)) for l,r in zip(points[:-1],points[1:]));areas.append(area)
        local_max=mp.mpf(0);local_at=a
        for x in [a,b]+all_roots[1]:
            e=abs(error(x))
            if e>local_max:local_max=e;local_at=x
        if local_max>maximum:maximum=local_max;max_at=local_at
        bound=max(abs(a),abs(b))*mp.fsum(h**k for k in range(4))/(2*C)
        cells.append(dict(left=nstr(a),right=nstr(b),width=nstr(h),area_abs=nstr(area),max_abs=nstr(local_max),max_at=nstr(local_at),
            interior_error_zeroes=[nstr(x) for x in points[1:-1]],coefficient_pointwise_bound=nstr(bound)))
    weighted_bound=mp.fsum((b-a)*mp.mpf(row['coefficient_pointwise_bound']) for a,b,row in zip(nodes[:-1],nodes[1:],cells))/6
    return dict(mean_abs=nstr(mp.fsum(areas)/6),max_abs=nstr(maximum),max_at=nstr(max_at),
        coefficient_rounding=quantized,interior_error_zeroes=roots_total,cells=cells,
        coefficient_pointwise_bound=max(float(row['coefficient_pointwise_bound']) for row in cells),
        coefficient_mean_abs_perturbation_bound=nstr(weighted_bound)),integer_coefficients

def independent(nodes,coefficients_int):
    # Independent endpoint Hermite basis, avoiding the primary coefficient equations.
    mp.mp.dps=100;expected=[]
    for a,b in zip(nodes[:-1],nodes[1:]):
        h=b-a;p,q=core.phi(a),core.phi(b);v,z=h*core.density(a),h*core.density(b)
        cs=[p,v/h,(-3*p+3*q-2*v-z)/h**2,(2*p-2*q+v+z)/h**3]
        expected.append([int(mp.nint(v*C)) for v in cs])
    assert expected==coefficients_int
    ideals=[];fixed=[];errors=[];warnings=[]
    for a,b,cs in zip(nodes[:-1],nodes[1:],coefficients_int):
        a,b=float(a),float(b);h=b-a
        p,q=ndtr(a),ndtr(b);v,z=h*np.exp(-a*a/2)/np.sqrt(2*np.pi),h*np.exp(-b*b/2)/np.sqrt(2*np.pi)
        def endpoint(x):
            t=(x-a)/h
            value=(2*t**3-3*t*t+1)*p+(t**3-2*t*t+t)*v+(-2*t**3+3*t*t)*q+(t**3-t*t)*z
            return abs(x*ndtr(x)-x*value)
        cc=[v/C for v in cs]
        def rounded(x):
            u=x-a;value=((cc[3]*u+cc[2])*u+cc[1])*u+cc[0]
            return abs(x*ndtr(x)-x*value)
        # A whole-cell adaptive call can miss a narrow sign lobe around x=0.
        # These deterministic splits are independent of the primary error roots.
        split=sorted(set(np.linspace(a,b,65)[1:-1].tolist()+([0.] if a<0<b else [])))
        ri=quad(endpoint,a,b,points=split,epsabs=1e-13,epsrel=1e-10,limit=500,full_output=1)
        rf=quad(rounded,a,b,points=split,epsabs=1e-13,epsrel=1e-10,limit=500,full_output=1)
        ideals.append(ri[0]);fixed.append(rf[0]);errors.extend([ri[1],rf[1]])
        if len(ri)>3:warnings.append(ri[3])
        if len(rf)>3:warnings.append(rf[3])
    return dict(coefficient_digits=100,all_coefficients_match=True,independent_ideal_mean=sum(ideals)/6,
        independent_fixed_mean=sum(fixed)/6,method='scipy.integrate.quad of independent endpoint-Hermite basis, multiplied by x; separate rounded local polynomial; deterministic splits at zero and 64 equal subintervals per cell',
        max_reported_quadrature_absolute_error=max(errors),quadrature_warnings=warnings)

def actual_inputs(nodes,co,source):
    mp.mp.dps=70
    source_case=json.loads(source.read_text());xs=source_case['inputs'];assert len(xs)==16384
    node_int=[int(x*S) for x in nodes];ys=[];errs=[];signed=[]
    for X in xs:
        assert node_int[0]<=X<=node_int[-1]
        j=min(bisect_right(node_int,X)-1,len(co)-1);T=X-node_int[j]
        assert 0<=T<=node_int[j+1]-node_int[j]
        N=X*sum(v*T**k*S**(3-k) for k,v in enumerate(co[j]));D=S**4;Y=N//D;R=N-Y*D
        assert 0<=R<D
        # Independent rational evaluation, including selection and final multiplication.
        xr=Fraction(X,S);a=Fraction(node_int[j],S);b=Fraction(node_int[j+1],S)
        assert a<=xr and (xr<b or xr==b==2)
        rational=xr*sum(Fraction(v)*(xr-a)**k for k,v in enumerate(co[j]));assert Y==rational.numerator//rational.denominator
        error=mp.mpf(Y)/C-core.gelu(mp.mpf(X)/S)
        ys.append(Y);errs.append(abs(error));signed.append(error)
    return dict(passed=True,count=len(xs),input_source=str(source),input_source_sha256=sha(source),
        mean_abs=nstr(mp.fsum(errs)/len(errs)),max_abs=nstr(max(errs)),signed_mean=nstr(mp.fsum(signed)/len(signed)),
        criterion=False,note='Activation-distribution error on the archived 16,384 quantized inputs; not the uniform curve-MAE search criterion',
        no_intermediate_phi_rounding=True,all_integer_and_fraction_outputs_match=True,
        outputs_sha256=hashlib.sha256(json.dumps(ys,separators=(',',':')).encode()).hexdigest()),ys

def main(out):
    out=out.resolve();freeze_path=out/'candidate_freeze.json';freeze=json.loads(freeze_path.read_text());freeze_sha=sha(freeze_path)
    assert not (out/'audit_results.json').exists()
    mp.mp.dps=80;ref=json.loads(REFERENCE.read_text());assert ref['passed']
    reference=ref['cases']['H05'];target_ideal=mp.mpf(reference['ideal']['mean_abs']);target_fixed=mp.mpf(reference['fixed_coefficients']['mean_abs']);floor=mp.mpf(1)/C
    records=freeze['candidates'];assert records and len({r['id'] for r in records})==len(records)
    selected=freeze['selected_id'];assert selected in [r['id'] for r in records]
    source=Path(freeze.get('input_source',str(INPUTS)))
    if not source.is_absolute():source=(out/source).resolve()
    if freeze.get('input_source_sha256'):assert sha(source)==freeze['input_source_sha256']
    result=dict(passed=False,scope=[-4,2],input_scale=S,coefficient_output_scale=C,coordinate='local u=x-left; Phi cubic coefficients, multiply x before one final floor',
        method='80-digit root isolation from GELU fifth derivative roots; analytic signed antiderivative integrals; independent 100-digit endpoint coefficients and adaptive quadrature',
        reference_file=str(REFERENCE),reference_sha256=sha(REFERENCE),reference_H05=reference,
        final_floor_pointwise_bound=nstr(floor),candidate_freeze_sha256=freeze_sha,cases={},selected_id=selected,
        limitations=['Numerical verification, not interval-arithmetic certification','Found candidates are not a proof of globally minimum cell count','Uniform curve MAE and activation-distribution MAE are separate metrics','No proving time, circuit soundness, memory or model PPL is measured'])
    selected_payload=None
    for record in records:
        ident=record['id'];path=Path(record['nodes_file']);path=path if path.is_absolute() else out/path
        assert record['nodes_sha256']==sha(path),(ident,'node fingerprint')
        mp.mp.dps=80;nodes=read_nodes(path);assert 1<=len(nodes)-1<=9
        ideal_co=coefficients(nodes);ideal,co=summarize(nodes,ideal_co,False);fixed,co2=summarize(nodes,ideal_co,True);assert co==co2
        check=independent(nodes,co)
        for key,value in [('independent_ideal_mean',ideal),('independent_fixed_mean',fixed)]:
            assert abs(check[key]-float(value['mean_abs']))<max(5e-13,1e-8*float(value['mean_abs'])),(ident,key)
        assert abs(mp.mpf(ideal['mean_abs'])-mp.mpf(fixed['mean_abs']))<=mp.mpf(fixed['coefficient_mean_abs_perturbation_bound'])
        passed_ideal=mp.mpf(ideal['mean_abs'])<=target_ideal
        passed_floor=mp.mpf(fixed['mean_abs'])+floor<=target_fixed-floor
        row=dict(passed=True,id=ident,cells=len(nodes)-1,nodes=[nstr(x) for x in nodes],nodes_file=str(path),nodes_sha256=sha(path),
            ideal=ideal,fixed_coefficients=fixed,independent_check=check,meets_ideal_mean_target=passed_ideal,
            meets_fixed_mean_target_with_floor_bound=passed_floor,
            ideal_vs_H05_percent=nstr((mp.mpf(ideal['mean_abs'])/target_ideal-1)*100),
            fixed_vs_H05_percent=nstr((mp.mpf(fixed['mean_abs'])/target_fixed-1)*100),
            coefficients_sha256=hashlib.sha256(json.dumps(co,separators=(',',':')).encode()).hexdigest())
        result['cases'][ident]=row
        save(out/'audit'/f'{ident}_coefficients.json',dict(coordinate='u=x-left',integer_coefficients=co,
            ideal_coefficients=[[nstr(v) for v in cs] for cs in ideal_co],input_scale=S,coefficient_output_scale=C,nodes=row['nodes']))
        print(ident,'cells',len(nodes)-1,'MAE',ideal['mean_abs'],'target',passed_ideal,passed_floor,flush=True)
        if ident==selected:selected_payload=(nodes,co)
    nodes,co=selected_payload
    samples,ys=actual_inputs(nodes,co,source);save(out/'audit/selected_outputs.json',dict(id=selected,outputs=ys))
    result['selected_input_error']=samples
    result['selected_meets_target']=result['cases'][selected]['meets_ideal_mean_target'] and result['cases'][selected]['meets_fixed_mean_target_with_floor_bound']
    result['minimum_passing_cells_among_frozen_candidates']=min((r['cells'] for r in result['cases'].values() if r['meets_ideal_mean_target'] and r['meets_fixed_mean_target_with_floor_bound']),default=None)
    assert freeze_sha==sha(freeze_path)
    for record in records:
        path=Path(record['nodes_file']);path=path if path.is_absolute() else out/path;assert record['nodes_sha256']==sha(path)
    result['passed']=True;result['script_sha256']=sha(__file__);result['helper_sha256']=sha(core.__file__)
    save(out/'audit_results.json',result)
    snapshot=out/'audit_source';snapshot.mkdir(exist_ok=True)
    for path in [Path(__file__),Path(core.__file__)]:assert not (snapshot/path.name).exists();shutil.copy2(path,snapshot/path.name)
    print('PASS numerical audit; selected target:',result['selected_meets_target'],'selected activation MAE:',samples['mean_abs'],flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('output',type=Path);main(parser.parse_args().output)
