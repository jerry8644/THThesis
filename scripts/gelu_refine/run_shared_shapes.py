"""Fixed U1 six-cell shared-shape ranks 1..4 versus degree-eight Remez."""
import argparse,csv,ctypes,json,math,shutil,subprocess,time
from pathlib import Path
import mpmath as mp
import numpy as np
from scipy.special import ndtr
import torch
from transformers import GPT2LMHeadModel
import run as runner
import remez_cubic as cubic
import polynomial_gelu as pg
from run_u1_remez import PARENT,PAPER

IDS=['SS01','SS02','SS03','SS04','RM08']
SOURCES=['run_shared_shapes.py','polynomial_gelu.py','remez_cubic.py','shared_shapes_native.cpp']


def baseline_np(parent,j,t):
    u=1-t;v=parent['values'];s=parent['cell_slopes'].reshape(-1,2)
    return u*u*(1+2*t)*v[j]+t*u*u*s[j,0]+t*t*(3-2*t)*v[j+1]-t*t*u*s[j,1]


def stats_row(left,coeff,endpoint=False,condition='refined',kind='shared_degree8'):
    a=left if left>=0 else -left-1
    result=pg.analyze(a,coeff,endpoint,quadrature=True);pieces=[]
    for p in (result['pieces'] if left>=0 else reversed(result['pieces'])):
        item=dict(p)
        if left<0:item.update(left=mp.nstr(-mp.mpf(p['right']),80),right=mp.nstr(-mp.mpf(p['left']),80))
        item.update(cell_left=left,cell_right=left+1);pieces.append(item)
    # A second precision pass verifies extrema and integration stability.
    saved=[mp.nstr(v,110) for v in coeff]
    with mp.workdps(140):
        check=pg.analyze(a,list(map(mp.mpf,saved)),endpoint)
        for key in ['max_absolute_error','uniform_interval_mae']:
            assert abs(mp.mpf(result[key])/mp.mpf(check[key])-1)<mp.mpf('1e-65')
    return dict(condition=condition,left=left,right=left+1,h=1,
                approximation_kind=kind,coefficient_origin=a,positive_residual_coefficients=saved,
                endpoint_hermite=endpoint,uniform_interval_mae=result['uniform_interval_mae'],
                max_absolute_error=result['max_absolute_error'],signed_pieces=pieces,
                extrema=result['extrema'],checks=dict(all_passed=True,high=dict(residual_roots=[p['right'] for p in pieces[:-1]])),
                maximum_independent_relative_difference=float(result['quadrature_relative_difference']),
                precision_recheck_passed=True)


def build(out):
    assert not out.exists(),'Use a new directory';out.mkdir(parents=True)
    experiments=[dict(id=ID,parent_id='U1',rank=r if r<5 else None,sections=[],title=f'U1 → {ID}｜'+(f'{r} 個共用形狀' if r<5 else '逐格八次 Remez')+'；固定 [-2,4] 六格') for r,ID in enumerate(IDS,1)]
    plan=dict(experiments=experiments,parent=str(PARENT),modification_domain=[-2,4],display_domain=[-2,4],
              nodes_unchanged=True,outside='Original U1 operations and data',training_nodes_per_cell=1001,
              method='SVD of six original Hermite residual curves; fit first four right singular vectors to t^2(1-t)^2 P4 using least squares',
              ranks=[1,2,3,4],degree=8,remez_degree=8,remez_endpoint_constraints=False,
              shared_endpoint_constraints='Original exact endpoint values and slopes preserved in ideal arithmetic',
              relative_remez_gap_target='1e-35',precision=110,verification_precision=140,
              paper=PAPER,svd_paper='https://doi.org/10.1007/BF02288367',
              model_tuning=False,fixed_point_or_zkp_benchmark=False,minimum_ymax=0,
              group_title='V 組｜U1 固定六格：共用形狀與八次 Remez')
    runner.save(out/'search_plan.json',plan);(out/'search_plan.sha256').write_text(runner.sha(out/'search_plan.json')+'\n')
    parent=np.load(PARENT/'coefficients.npz');assert np.array_equal(parent['nodes'],np.arange(-64,65))
    hashes=json.loads((PARENT/'artifact_hashes.json').read_text())
    for name in ['coefficients.npz','manifest.json','refined.json']:assert runner.sha(PARENT/name)==hashes[name]
    t=np.linspace(0,1,1001)
    E=np.array([-abs(left+t)*ndtr(-abs(left+t))-baseline_np(parent,left+64,t) for left in range(-2,4)])
    U,S,V=np.linalg.svd(E,full_matrices=False)
    D=(t*t*(1-t)**2)[:,None]*np.polynomial.chebyshev.chebvander(2*t-1,4)
    cheb=np.linalg.lstsq(D,V[:4].T,rcond=None)[0]
    shapes=np.stack([np.polynomial.Chebyshev(cheb[:,k],domain=[0,1]).convert(kind=np.polynomial.Polynomial).coef for k in range(4)])
    mixing=U[:,:4]*S[:4]
    np.savez(out/'training.npz',t=t,residual=E,U=U,singular_values=S,V=V,chebyshev_coefficients=cheb,shape_power=shapes,mixing=mixing)
    runner.save(out/'svd_validation.json',dict(singular_values=S.tolist(),reconstruction_max=float(abs((U*S)@V-E).max()),
                basis_orthogonality_max=float(abs(V@V.T-np.eye(6)).max()),
                raw_svd_squared_errors=[float(np.sum((E-(U[:,:r]*S[:r])@V[:r])**2)) for r in range(1,5)],
                polynomial_fitted_squared_errors=[float(np.sum((E-(U[:,:r]*S[:r])@(D@cheb[:,:r]).T)**2)) for r in range(1,5)],
                theorem_scope='SVD optimizes the sampled Frobenius error before polynomial fitting, not continuous L-infinity error'))
    baselines=[];remez={}
    with mp.workdps(110):
        for left in range(-2,4):
            a=left if left>=0 else -left-1
            baselines.append(stats_row(left,cubic.hermite(a),True,'original','endpoint_hermite'))
        for a in range(4):
            remez[a]=pg.fit(a,8)
            print(f'Remez degree 8 cell [{a},{a+1}] converged, gap={remez[a]["history"][-1]["relative_gap"]}',flush=True)
        runner.save(out/'remez_fit.json',remez)
        for r,ID in enumerate(IDS,1):
            exp=out/ID;exp.mkdir();rank=r if r<5 else 8;rows=[];local=[]
            for left in range(-2,4):
                a=left if left>=0 else -left-1
                if rank<8:
                    # Exact Hermite baseline plus the stored binary64 shapes/mixing.
                    h=cubic.hermite(a);hc=pg.reflect(h) if left<0 else h
                    p=[mp.fsum(mp.mpf(float(mixing[left+2,k]))*mp.mpf(float(shapes[k,d])) for k in range(rank)) for d in range(5)]
                    c=hc+[mp.mpf(0)]*5
                    for d,v in enumerate(p):
                        c[d+2]+=v;c[d+3]-=2*v;c[d+4]+=v
                    positive=pg.reflect(c) if left<0 else c
                else:
                    positive=list(map(mp.mpf,remez[a]['merged']));c=pg.reflect(positive) if left<0 else positive
                row=stats_row(left,positive,rank<8,kind='shared_degree8' if rank<8 else 'remez_degree8')
                local.append([float(v) for v in c]);rows.append(row)
                print(f'{ID} [{left},{left+1}]: max={float(row["max_absolute_error"]):.10g}',flush=True)
            coeff=dict(nodes=parent['nodes'],values=parent['values'],cell_slopes=parent['cell_slopes'],
                       shape=np.ascontiguousarray(shapes[:rank]) if rank<8 else np.zeros((1,5)),
                       mixing=np.ascontiguousarray(mixing[:,:rank]) if rank<8 else np.zeros((6,1)),
                       polynomial=np.array(local),mode=np.array(rank))
            np.savez(exp/'coefficients.npz',**coeff)
            runner.save(exp/'integration_validation.json',baselines+rows)
            with (exp/'interval_stats.csv').open('w') as f:
                w=csv.DictWriter(f,fieldnames=['condition','left','right','h','uniform_interval_mae']);w.writeheader()
                w.writerows({k:row[k] for k in w.fieldnames} for row in baselines+rows)
            for name in ['coefficients.npz','refined.json','manifest.json']:shutil.copy2(PARENT/name,exp/('parent_'+name))
            for name in ['baseline_erf.json','token_ids.json','manifest.json','run_model.py','run_intervals.py']:shutil.copy2(runner.DEFAULT_REFERENCE/name,exp/('reference_'+name))
            for name in SOURCES:shutil.copy2(runner.HERE/name,exp/name)
            manifest=dict(status='coefficients_frozen',experiment_id=ID,parent_id='U1',parent_directory=str(PARENT),base_width=2,
                          refinement_mode='fixed_six_cell_polynomial_compensation',sections=[],table_nodes=parent['nodes'].tolist(),table_cells=128,
                          reference_directory=str(runner.DEFAULT_REFERENCE),metric_baseline_directory=None,rank=rank,
                          modification_domain=[-2,4],quantization=False,all_12_layers_replaced=True,
                          input_dtype='float32',evaluation_dtype='float64',output_dtype='float32',threads=4,
                          source_sha256={n:runner.sha(exp/n) for n in SOURCES})
            runner.save(exp/'manifest.json',manifest)
    freeze={str(p.relative_to(out)):runner.sha(p) for p in out.rglob('*') if p.is_file()}
    runner.save(out/'candidate_freeze.json',dict(files=freeze,model_results_not_yet_computed=True))
    print('All five candidates frozen before any model evaluation.',flush=True)


def load_coeff(exp):return {k:np.ascontiguousarray(v) for k,v in np.load(exp/'coefficients.npz').items()}


def library(exp):
    subprocess.run(['clang++','-std=c++17','-O3','-fno-fast-math','-ffp-contract=off','-dynamiclib',str(exp/'shared_shapes_native.cpp'),'-o',str(exp/'shared_shapes.dylib')],check=True)
    lib=ctypes.CDLL(str(exp/'shared_shapes.dylib'))
    lib.shared_shapes.argtypes=[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_size_t]+[ctypes.c_void_p]*6+[ctypes.c_int,ctypes.c_void_p]
    lib.shared_shapes.restype=ctypes.c_int
    return lib


class Approx(torch.nn.Module):
    def __init__(self,c,lib):
        super().__init__();self.c=c;self.lib=lib;self.calls=self.elements=0;self.low=math.inf;self.high=-math.inf
    def forward(self,x):
        assert x.dtype==torch.float32 and x.device.type=='cpu'
        a=x.contiguous().numpy();out=np.empty_like(a);bounds=np.empty(2,dtype=np.float64)
        status=self.lib.shared_shapes(a.ctypes.data,out.ctypes.data,a.size,*[self.c[k].ctypes.data for k in ['nodes','values','cell_slopes','shape','mixing','polynomial']],int(self.c['mode'].item()),bounds.ctypes.data)
        if status:raise ValueError('Nonfinite or out-of-domain GELU input')
        self.calls+=1;self.elements+=a.size;self.low=min(self.low,float(bounds[0]));self.high=max(self.high,float(bounds[1]))
        return torch.from_numpy(out)


class Independent(torch.nn.Module):
    def __init__(self,c):super().__init__();self.c={k:torch.tensor(v,dtype=torch.float64) for k,v in c.items()};self.mode=int(c['mode'].item())
    def forward(self,x):
        z=x.double();j=(z.floor().long()+64).clamp(max=127);t=z-(j-64);u=1-t
        c=self.c;v=c['values'];s=c['cell_slopes'].reshape(-1,2)
        y=u.square()*(1+2*t)*v[j]+t*u.square()*s[j,0]+t.square()*(3-2*t)*v[j+1]-t.square()*u*s[j,1]
        mask=(z>=-2)&(z<4);idx=j[mask]-62;tt=t[mask]
        if self.mode==8:y[mask]=sum(c['polynomial'][idx,k]*tt.pow(k) for k in range(9))
        else:
            correction=sum(c['mixing'][idx,k]*sum(c['shape'][k,d]*tt.pow(d) for d in range(5)) for k in range(self.mode))
            y[mask]+=tt.square()*(1-tt).square()*correction
        return (y+z.clamp(min=0)).float()


def verify_freeze(out,ID):
    frozen=json.loads((out/'candidate_freeze.json').read_text())['files']
    for name,digest in frozen.items():
        if name==f'{ID}/manifest.json':continue # status changes, coefficients do not
        if '/' in name and name.split('/')[0] in IDS and name.split('/')[0]!=ID:continue
        assert runner.sha(out/name)==digest,name


def kernel_check(c,lib):
    nodes=np.arange(-64,65,dtype=np.float32);rng=np.random.default_rng(20261030)
    x=np.concatenate([nodes,np.nextafter(nodes,-np.inf),np.nextafter(nodes,np.inf),rng.uniform(-64,64,3000).astype(np.float32),rng.uniform(-2,4,3000).astype(np.float32)])
    x=x[(x>=-64)&(x<=64)];actual=Approx(c,lib)(torch.from_numpy(x)).numpy();expected=[]
    mode=int(c['mode'].item())
    with mp.workdps(100):
        for raw in x:
            z=mp.mpf(float(raw));j=min(int(mp.floor(z))+64,127);t=z-(j-64);u=1-t
            v=c['values'];s=c['cell_slopes'].reshape(-1,2)
            y=u*u*(1+2*t)*mp.mpf(float(v[j]))+t*u*u*mp.mpf(float(s[j,0]))+t*t*(3-2*t)*mp.mpf(float(v[j+1]))-t*t*u*mp.mpf(float(s[j,1]))
            if -2<=z<4:
                if mode==8:y=mp.fsum(mp.mpf(float(c['polynomial'][j-62,d]))*t**d for d in range(9))
                else:y+=t*t*u*u*mp.fsum(mp.mpf(float(c['mixing'][j-62,k]))*mp.fsum(mp.mpf(float(c['shape'][k,d]))*t**d for d in range(5)) for k in range(mode))
            expected.append(np.float32(float(y+max(z,0))))
    expected=np.array(expected);diff=abs(actual.astype(float)-expected.astype(float));ulp=abs(np.spacing(expected)).astype(float)
    assert np.all(diff<=ulp),(diff.max(),np.max(diff/np.maximum(ulp,1e-300)))
    base=dict(c,mode=np.array(0));outside=(x<-2)|(x>=4)
    assert np.array_equal(actual[outside],Approx(base,lib)(torch.from_numpy(x[outside])).numpy())
    for val in [np.nan,np.inf,-np.inf,-65,65]:
        try:Approx(c,lib)(torch.tensor([val],dtype=torch.float32))
        except ValueError:pass
        else:raise AssertionError('invalid input accepted')
    # Separate dense holdout from the 1001 training coordinates; rounded target.
    xx=np.linspace(-2,4,240007,dtype=np.float64).astype(np.float32)
    actual=Approx(c,lib)(torch.from_numpy(xx)).numpy();exact=(xx.astype(float)*ndtr(xx.astype(float))).astype(np.float32)
    dense=dict(points=len(xx),max_absolute_error=float(abs(actual.astype(float)-exact.astype(float)).max()),
               mean_absolute_error=float(abs(actual.astype(float)-exact.astype(float)).mean()),
               definition='float32 inputs and outputs vs exact erf GELU rounded to float32; sampled, not continuous bound')
    return dict(passed=True,points=len(x),oracle='100-digit independent evaluation of stored binary64 data',
                max_absolute_difference=float(diff.max()),max_ulps=float(np.max(diff/np.maximum(ulp,1e-300))),
                outside_original_kernel_bitwise_equal=True,invalid_inputs_rejected=True,float32_dense=dense)


def infer(out):
    ref=runner.DEFAULT_REFERENCE;refman=json.loads((ref/'manifest.json').read_text());hashes=json.loads((ref/'artifact_hashes.json').read_text())
    for name in ['token_ids.json','baseline_erf.json']:assert runner.sha(ref/name)==hashes[name]
    for name,digest in refman['source_sha256'].items():assert runner.sha(ref/name)==digest
    assert torch.__version__==refman['torch'] and __import__('transformers').__version__==refman['transformers']
    assert runner.sha(Path(refman['dataset_path']))==refman['dataset_sha256']
    torch.set_num_threads(4);torch.manual_seed(0);torch.use_deterministic_algorithms(True)
    model=GPT2LMHeadModel.from_pretrained(runner.verified_model_path(refman),local_files_only=True,attn_implementation='eager').eval();model.requires_grad_(False)
    ids=json.loads((ref/'token_ids.json').read_text());baseline=json.loads((ref/'baseline_erf.json').read_text())
    assert len(ids)==2185 and sum(len(x)-1 for x in ids)==113711
    encoded=[dict(input_ids=torch.tensor([x]),attention_mask=torch.ones((1,len(x)),dtype=torch.long)) for x in ids]
    for ID in IDS:
        exp=out/ID;manifest=json.loads((exp/'manifest.json').read_text())
        if manifest['status'] in ['inferred','complete']:continue
        assert manifest['status']=='coefficients_frozen';verify_freeze(out,ID)
        for name in ['token_ids.json','baseline_erf.json']:assert runner.sha(exp/('reference_'+name))==hashes[name]
        c=load_coeff(exp);lib=library(exp);runner.save(exp/'kernel_validation.json',kernel_check(c,lib))
        source=runner.load_module(ref/'run_model.py','shared_model');source.HERE=exp;source.Hermite=lambda h,c,library:Approx(c,library)
        print(f'Start model {ID}',flush=True)
        with torch.inference_mode():variant,_=source.evaluate(model,encoded,1,(c,),lib,[r['last_top1'] for r in baseline['samples']])
        shutil.move(exp/'h1.json',exp/'refined.json')
        parent=json.loads((exp/'parent_refined.json').read_text())
        results=[runner.summary(baseline,baseline,'baseline_erf'),runner.summary(parent,baseline,'original'),runner.summary(variant,baseline,'refined')]
        runner.save(exp/'results.json',results)
        with (exp/'results.csv').open('w') as f:
            w=csv.DictWriter(f,fieldnames=list(results[0]));w.writeheader();w.writerows(results)
        manifest['status']='inferred';runner.save(exp/'manifest.json',manifest)
        print(ID,results[-1],flush=True)


def audit(out):
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
    model=GPT2LMHeadModel.from_pretrained(runner.verified_model_path(json.loads((runner.DEFAULT_REFERENCE/'manifest.json').read_text())),local_files_only=True,attn_implementation='eager').eval()
    old={r['left']:r for r in json.loads((PARENT/'integration_validation.json').read_text()) if r['condition']=='refined'}
    for ID in IDS:
        verify_freeze(out,ID);exp=out/ID;manifest=json.loads((exp/'manifest.json').read_text());assert manifest['status'] in ['inferred','complete']
        c=load_coeff(exp);parent=np.load(exp/'parent_coefficients.npz')
        for key in ['nodes','values','cell_slopes']:assert np.array_equal(c[key],parent[key])
        variant=json.loads((exp/'refined.json').read_text());samples=variant['samples'];ids=json.loads((exp/'reference_token_ids.json').read_text());baseline=json.loads((exp/'reference_baseline_erf.json').read_text())
        assert [s['sample'] for s in samples]==list(range(2185))
        assert [s['scored_tokens'] for s in samples]==[len(x)-1 for x in ids]
        nll=math.fsum(s['nll']*s['scored_tokens'] for s in samples if s['scored_tokens'])/113711
        assert math.exp(nll)==variant['ppl']
        assert sum(a['last_top1']==b['last_top1'] for a,b in zip(samples,baseline['samples']))==variant['matching_paragraphs']
        for block in model.transformer.h:block.mlp.act=Independent(c)
        probes=[]
        with torch.inference_mode():
            for i in [0,1,100,500,967,1000,2184]:
                x=torch.tensor([ids[i]]);logits=model(input_ids=x,attention_mask=torch.ones_like(x),use_cache=False).logits
                assert int(logits[0,-1].argmax())==samples[i]['last_top1']
                loss=None if len(ids[i])==1 else float(torch.nn.functional.cross_entropy(logits[:,:-1].reshape(-1,logits.shape[-1]),x[:,1:].reshape(-1)))
                diff=0 if loss is None else abs(loss-samples[i]['nll']);assert diff<5e-5
                probes.append(dict(sample=i,top1_equal=True,nll_difference=diff))
        rows=json.loads((exp/'integration_validation.json').read_text())
        with mp.workdps(100):
            for row in rows:
                assert row['checks']['all_passed'] and row['precision_recheck_passed']
                if row['condition']=='original':assert abs(mp.mpf(row['uniform_interval_mae'])/mp.mpf(old[row['left']]['uniform_interval_mae'])-1)<mp.mpf('1e-35')
            if ID=='RM08':
                for a,fit in json.loads((out/'remez_fit.json').read_text()).items():
                    cc=list(map(mp.mpf,fit['merged']));errors=[pg.q(mp.mpf(x))-pg.poly(cc,mp.mpf(x)-int(a)) for x in fit['alternating_x']]
                    assert len(errors)==10 and all(errors[i]*errors[i+1]<0 for i in range(9))
                    upper=mp.mpf(next(row['max_absolute_error'] for row in rows if row['left']==int(a) and row['condition']=='refined'))
                    assert (upper-min(map(abs,errors)))/upper<mp.mpf('1e-34')
        kernel=json.loads((exp/'kernel_validation.json').read_text());assert kernel['passed']
        validation=dict(passed=True,model_metrics_recomputed=True,independent_model_probes=probes,kernel=kernel,
                        original_U1_data_unchanged=True,only_six_cells_modified=True,continuous_errors_precision_rechecked=True,
                        formal_interval_certificate=False,quantization_or_zkp_proof_benchmark=False)
        runner.save(exp/'audit_validation.json',validation);manifest['status']='complete';runner.save(exp/'manifest.json',manifest)
        runner.save(exp/'artifact_hashes.json',{str(p.relative_to(exp)):runner.sha(p) for p in exp.rglob('*') if p.is_file() and p.name!='artifact_hashes.json'})
        print(ID,'AUDIT PASSED',flush=True)
    runner.save(out/'search_complete.json',dict(all_audits_passed=True,experiments=IDS,scope=[-2,4],model_tuning=False))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['build','infer','audit']);p.add_argument('output',type=Path)
    args=p.parse_args();globals()[args.stage](args.output.resolve())
