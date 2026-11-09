"""Frozen-budget numerical search for nonuniform cubic Phi-Hermite times x.

Keep all restarts and rejected candidates. No proof or model inference.
"""
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import shutil
from zoneinfo import ZoneInfo

import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.optimize import minimize
from scipy.special import ndtr

ROOT=Path(__file__).resolve().parents[2]
REFERENCE=ROOT/'output/gelu-phi-hermite-small-proof-2026-11-03/accuracy.json'
S=1<<24
SEED=20261103
STARTS=24
QUADRATURE={n:np.polynomial.legendre.leggauss(n) for n in [64,256,512]}

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')

def mae(nodes,order):
    nodes=np.asarray(nodes)
    if np.any(np.diff(nodes)<=0):return 1000.+float(np.sum(np.maximum(-np.diff(nodes),0)))
    z,w=QUADRATURE[order];u=(z+1)/2
    a=nodes[:-1,None];b=nodes[1:,None];h=b-a;x=a+h*u
    phi=lambda x:np.exp(-x*x/2)/np.sqrt(2*np.pi)
    hp=(2*u**3-3*u*u+1)*ndtr(a)+(u**3-2*u*u+u)*h*phi(a)+(-2*u**3+3*u*u)*ndtr(b)+(u**3-u*u)*h*phi(b)
    return float(np.sum(abs(x*(ndtr(x)-hp))*w*h/2)/6)

def starts(n,rng):
    if n==1:return [np.array([-4.,2.])]
    uniform=np.linspace(-4,2,n+1)
    x=np.linspace(-4,2,120001)
    density=(np.abs(x*x*(3-x*x))*np.exp(-x*x/2)/np.sqrt(2*np.pi))**.2
    c=cumulative_trapezoid(density,x,initial=0)
    weighted=np.interp(np.linspace(0,c[-1],n+1),c,x)
    answer=[uniform,weighted]
    for j in range(STARTS-2):
        if j%3==0:
            nodes=uniform.copy();nodes[1:-1]+=rng.uniform(-.42,.42,n-1)*(6/n)
        else:
            widths=rng.dirichlet(np.full(n,1.5 if j%3==1 else 4.))
            nodes=np.r_[-4,-4+6*np.cumsum(widths)];nodes[-1]=2.
        answer.append(nodes)
    return answer

def solve(nodes,order,maxiter):
    if len(nodes)==2:return dict(success=True,message='No free nodes',nit=0,nfev=1,nodes=nodes.tolist(),mean_abs=mae(nodes,order))
    def full(v):return np.r_[-4.,v,2.]
    opt=minimize(lambda v:1e6*mae(full(v),order),nodes[1:-1],method='SLSQP',
        bounds=[(-4+1/S,2-1/S)]*(len(nodes)-2),
        constraints=[{'type':'ineq','fun':lambda v:np.diff(full(v))-1/S}],
        options=dict(maxiter=maxiter,ftol=1e-10,eps=1e-6))
    result=full(opt.x)
    return dict(success=bool(opt.success),message=str(opt.message),nit=int(opt.nit),nfev=int(opt.nfev),
        nodes=result.tolist(),mean_abs=mae(result,order),quadrature_order=order)

def main(out):
    assert not out.exists();out.mkdir(parents=True)
    for n in ['nodes','search_raw','source']:(out/n).mkdir()
    source=json.loads(REFERENCE.read_text());target=float(source['cases']['H05']['ideal']['mean_abs'])
    rng=np.random.default_rng(SEED)
    initial={n:starts(n,rng) for n in range(1,10)}
    plan=dict(created_at=datetime.now(ZoneInfo('Asia/Taipei')).isoformat(),scope=[-4,2],
        counts=list(range(1,10)),target_ideal_mae=target,target_fixed_mae=source['cases']['H05']['fixed_coefficients']['mean_abs'],
        baseline='direct cubic Hermite GELU12, uniform h0.5',reference=str(REFERENCE),reference_sha256=sha(REFERENCE),
        formula='Endpoint-exact cubic Hermite Phi with analytic density derivatives, multiplied by x; endpoints/slopes not optimized.',
        metric='integral[-4,2] abs(x*H_Phi(x)-x*Phi(x)) dx / 6',
        seed=SEED,starts_per_count=STARTS,stage1=dict(method='SLSQP',quadrature=64,maxiter=350,ftol=1e-10,eps=1e-6),
        stage2=dict(select_top=4,method='SLSQP',quadrature=256,maxiter=500,ftol=1e-10,eps=1e-6),
        final_rank_quadrature=512,node_quantum=1/S,minimum_width=1/S,
        initial_nodes={str(n):[v.tolist() for v in values] for n,values in initial.items()},
        selection='Best snapped GL512 candidate per count; select smallest passing count, then freeze all9 before independent audit. No tuning after audit.',
        no_model_or_proof=True,limits='Local numerical search, failed counts do not establish impossibility or global minimum.',script_sha256=sha(__file__))
    save(out/'search_plan.json',plan);(out/'search_plan.sha256').write_text(sha(out/'search_plan.json')+'\n')
    shutil.copy2(__file__,out/'source'/Path(__file__).name)
    shutil.copy2(REFERENCE,out/'source/reference_accuracy.json')
    summary=[]
    for n in plan['counts']:
        raw=[]
        for i,nodes in enumerate(initial[n]):
            r=solve(nodes,64,350);r.update(stage=1,start=i,initial_nodes=nodes.tolist());raw.append(r)
        best=sorted([r for r in raw if np.min(np.diff(r['nodes']))>=1/S*.99],key=lambda r:r['mean_abs'])[:4]
        for i,r in enumerate(best):
            fine=solve(np.array(r['nodes']),256,500);fine.update(stage=2,start=i,initial_nodes=r['nodes']);raw.append(fine)
        ranked=[]
        for i,r in enumerate(raw):
            q=np.rint(np.array(r['nodes'])*S).astype(np.int64)
            valid=bool(q[0]==-4*S and q[-1]==2*S and np.all(np.diff(q)>0))
            r['snapped_valid']=valid
            if valid:
                nodes=q/S;score=mae(nodes,512)
                r.update(snapped_nodes=nodes.tolist(),snapped_GL512_mae=score)
                ranked.append((score,i))
        assert ranked
        score,index=min(ranked);winner=raw[index];name=f'N{n:02}'
        save(out/'search_raw'/f'{name}.json',raw)
        save(out/'nodes'/f'{name}.json',winner['snapped_nodes'])
        row=dict(id=name,cells=n,nodes_file=f'nodes/{name}.json',nodes_sha256=sha(out/'nodes'/f'{name}.json'),
            search_mean_abs=score,search_meets_target=score<=target,winning_raw_index=index,
            winning_optimizer_success=winner['success'],raw_attempts=len(raw),
            min_width=float(min(np.diff(winner['snapped_nodes']))),max_width=float(max(np.diff(winner['snapped_nodes']))))
        summary.append(row);save(out/'search_progress.json',dict(completed=summary))
        print(name,'MAE',score,'pass',score<=target,'solver',winner['success'],flush=True)
    passing=[r for r in summary if r['search_meets_target']]
    selected=(passing[0] if passing else summary[-1])['id']
    freeze=dict(created_at=datetime.now(ZoneInfo('Asia/Taipei')).isoformat(),candidates=summary,selected_id=selected,
        search_plan_sha256=sha(out/'search_plan.json'),selection_basis='smallest count passing frozen search GL512 criterion; independently audited next',
        source_script_sha256=sha(__file__),all_raw_hashes={str(p.relative_to(out)):sha(p) for p in sorted((out/'search_raw').glob('*.json'))})
    save(out/'candidate_freeze.json',freeze);(out/'candidate_freeze.sha256').write_text(sha(out/'candidate_freeze.json')+'\n')
    print('FROZEN',selected,'before independent high precision audit',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('output',type=Path);a=p.parse_args();main(a.output)
