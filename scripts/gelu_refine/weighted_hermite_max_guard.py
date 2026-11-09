"""Second frozen study: preserve stage 1 and guard maximum errors on training/formula.

Candidate selection never reads validation scores. New validation paragraphs follow freeze.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

import mpmath as mp
import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.optimize import minimize, brentq
from scipy.special import ndtr
import torch
from transformers import GPT2LMHeadModel

import weighted_hermite_table as h


def values(nodes, x):
    co=np.rint(h.hermite_float(nodes)*h.C)/h.C
    j=np.minimum(np.searchsorted(nodes,x,side='right')-1,len(co)-1)
    t=x-nodes[j];c=co[j]
    return (((c[:,3]*t+c[:,2])*t+c[:,1])*t+c[:,0])


def continuous_check(nodes_q,coefficients):
    """Numerically enumerate derivative roots then refine at 90 decimals; not interval proof."""
    rows=[]
    with mp.workdps(90):
        for index,(qa,qb,co) in enumerate(zip(nodes_q[:-1],nodes_q[1:],coefficients)):
            a,b=mp.mpf(int(qa))/h.S,mp.mpf(int(qb))/h.S
            c=[mp.mpf(v)/h.C for v in co]
            def error(x):
                t=x-a
                return sum(c[k]*t**k for k in range(4))-x*(1+mp.erf(x/mp.sqrt(2)))/2
            def deriv(x):
                t=x-a
                return c[1]+2*c[2]*t+3*c[3]*t*t-((1+mp.erf(x/mp.sqrt(2)))/2+x*mp.exp(-x*x/2)/mp.sqrt(2*mp.pi))
            af,bf=float(a),float(b);cf=np.array(co)/h.C
            def df(x):
                t=x-af
                return cf[1]+2*cf[2]*t+3*cf[3]*t*t-ndtr(x)-x*np.exp(-x*x/2)/np.sqrt(2*np.pi)
            grid=np.linspace(af,bf,1025);dv=df(grid);roots=[]
            for i in np.flatnonzero(dv[:-1]*dv[1:]<0):
                lo,hi=mp.mpf(float(grid[i])),mp.mpf(float(grid[i+1]))
                # Bisection in high precision avoids false roots induced by float cancellation.
                dl,dh=deriv(lo),deriv(hi)
                if dl*dh>=0:continue
                for _ in range(240):
                    mid=(lo+hi)/2;dm=deriv(mid)
                    if dl*dm<=0:hi=mid;dh=dm
                    else:lo=mid;dl=dm
                roots.append((lo+hi)/2)
            points=[a,b]+roots
            v=max(abs(error(p)) for p in points)
            rows.append(dict(cell=index,roots=[mp.nstr(r,60) for r in roots],max_abs=mp.nstr(v,70)))
        maximum=max(mp.mpf(r['max_abs']) for r in rows)
        return dict(cells=rows,quantized_polynomial_max_abs=mp.nstr(maximum,70),
                    including_final_floor_upper_bound=mp.nstr(maximum+mp.mpf(1)/h.C,70),
                    method='1024-interval derivative sign scan per cell, high precision bisection, all endpoints; numerical extrema, not interval-certified')


def main(out,stage1):
    assert not out.exists()
    train=np.load(stage1/'datasets/train.npz')
    x=train['quantized']/h.S;truth=train['exact_gelu_at_quantized_input']
    w=train['sumabs'];mx=train['maxabs']
    original_max=float(np.max(mx*abs(train['H05_outputs']/h.C-truth)))
    curve_baseline=.00022068924690812897
    max_target=.95*original_max;curve_target=.95*curve_baseline
    grid=np.linspace(-4,2,24001)
    gd=np.abs((-grid**4+7*grid**2-4)*np.exp(-grid**2/2)/np.sqrt(2*np.pi))**.25
    cd=cumulative_trapezoid(gd,grid,initial=0)
    density=np.interp(np.linspace(0,cd[-1],11),cd,grid)
    old_w=json.loads((stage1/'tables/W10.json').read_text())
    old_u=json.loads((stage1/'tables/U10.json').read_text())
    rng=np.random.default_rng(2026110402)
    starts=[density,np.linspace(-4,2,11),np.array(old_w['nodes']),np.array(old_u['nodes'])]
    for _ in range(8):
        ns=density.copy();ns[1:-1]+=rng.uniform(-.16,.16,9);ns[1:-1]=np.sort(ns[1:-1]);starts.append(ns)
    out.mkdir(parents=True)
    for d in ['source','search_raw','tables','datasets','checks']:(out/d).mkdir()
    plan=dict(created_at=h.stamp(),stage='stage2_max_guard',stage1=str(stage1),
        known_stage1_results_sha256=h.sha(stage1/'results.json'),known_stage1_freeze_sha256=h.sha(stage1/'candidate_freeze.json'),
        known_validation_indices=[0,1,2,3],new_validation_indices=[8,9,10,11],
        source_script_sha256=h.sha(__file__),helper_sha256=h.sha(h.__file__),
        baseline='H05 from unchanged stage1',table_bytes=400,cells=10,shared_header=h.HEADER.format,
        input_scale=h.S,coefficient_scale=h.C,final_floor_once=True,extra_B_quantization=False,
        objective='original training B-weighted activation MAE',
        constraints=dict(training_product_max_baseline=original_max,training_product_max_target=max_target,
                         baseline_ideal_curve_max=curve_baseline,curve_quantized_polynomial_target=curve_target,
                         safety_margin=.95,dense_points_per_cell=65,min_search_width=.05),
        optimization=dict(seed=2026110402,method='SLSQP',starts=12,maxiter=350,eps=1e-5,ftol=1e-9),
        initial_nodes=[n.tolist() for n in starts],
        selection='among candidates satisfying exact-integer training max and high precision numerical curve max+floor bound, lowest original training weighted MAE; no heldout score used',
        fallback='if none satisfies guard, freeze lowest normalized-violation candidate and explicitly mark failed; do not silently relax targets',
        new_validation_rule='fifth through eighth length-64 paragraphs of archived validation tokens, actual indices 8,9,10,11; capture only after freeze',
        data_tokens_sha256=h.sha(h.HELDOUT),limits='No proofs/PPL; no claim of global optimum or certified continuous supremum; stage1 validation is already known')
    h.save(out/'plan.json',plan);(out/'plan.sha256').write_text(h.sha(out/'plan.json')+'\n')
    for p in [Path(__file__),Path(h.__file__)]:shutil.copy2(p,out/'source'/p.name)
    u=np.linspace(0,1,65)
    def full(v):return np.r_[-4.,v,2.]
    def constraints(v):
        nodes=full(v)
        if np.min(np.diff(nodes))<1e-6:return np.r_[np.full(11,-1e3),np.diff(nodes)-.05]
        gx=(nodes[:-1,None]+np.diff(nodes)[:,None]*u).ravel()
        ce=abs(values(nodes,gx)-gx*ndtr(gx)).reshape(10,-1).max(axis=1)
        ye=np.floor(values(nodes,x)*h.C)/h.C-truth
        return np.r_[1-ce/curve_target,1-np.max(mx*abs(ye))/max_target,np.diff(nodes)-.05]
    def objective(v):return 1e5*h.score_float(full(v),x,truth,w)
    raw=[]
    for index,initial in enumerate(starts):
        opt=minimize(objective,initial[1:-1],method='SLSQP',bounds=[(-3.95,1.95)]*9,
                     constraints=[dict(type='ineq',fun=constraints)],
                     options=dict(maxiter=350,ftol=1e-9,eps=1e-5))
        nq=np.rint(full(opt.x)*h.S).astype(np.int64)
        r=dict(id=f'W10C_{index:02}',initial_nodes=initial.tolist(),nodes_q=nq.tolist(),success=bool(opt.success),
               message=str(opt.message),nit=int(opt.nit),nfev=int(opt.nfev),search_score=float(opt.fun/1e5))
        if np.all(np.diff(nq)>0):
            co,ideal=h.hermite_high(nq);y=h.evaluate(train['quantized'],nq,co)
            metric=h.metrics(y,truth,w,mx,train['sumsq'])
            curve=continuous_check(nq,co)
            maximum=float(curve['including_final_floor_upper_bound'])
            r.update(coefficients=co,ideal_coefficients=ideal,metrics=metric,curve_check=curve,
                guard_passed=bool(metric['product_max_abs']<=max_target and maximum<=curve_target),
                normalized_violation=max(metric['product_max_abs']/max_target,maximum/curve_target))
        else:r.update(guard_passed=False,normalized_violation=1e10)
        raw.append(r);h.save(out/'search_raw/results.json',raw)
        print(r['id'],r.get('metrics',{}).get('product_mean_abs'),r.get('normalized_violation'),r['success'],flush=True)
    feasible=[r for r in raw if r['guard_passed']]
    winner=min(feasible,key=lambda r:r['metrics']['weighted_activation_mean_abs']) if feasible else min(raw,key=lambda r:r['normalized_violation'])
    nq=np.array(winner['nodes_q'],dtype=np.int64);co=winner['coefficients']
    data,effective=h.encode(nq,co,1);(out/'tables/W10C.bin').write_bytes(data)
    h.save(out/'tables/W10C.json',dict(id='W10C',nodes_q=nq.tolist(),nodes=(nq/h.S).tolist(),coefficients=co,
        cells=10,allocated_bytes=400,effective_bytes=effective,padding_bytes=400-effective,coefficient_bytes=320,internal_node_bytes=36,
        source_run=winner['id'],guard_passed=winner['guard_passed']))
    h.save(out/'checks/curve_check.json',winner['curve_check'])
    for name in ['H05','W10','U10']:
        for ext in ['bin','json']:shutil.copy2(stage1/'tables'/f'{name}.{ext}',out/'tables'/f'{name}.{ext}')
    frozen={name:dict(table_sha256=h.sha(out/'tables'/f'{name}.bin'),metadata_sha256=h.sha(out/'tables'/f'{name}.json'))
            for name in ['H05','W10','U10','W10C']}
    h.save(out/'candidate_freeze.json',dict(created_at=h.stamp(),tables=frozen,selected_candidate='W10C',guard_passed=winner['guard_passed'],
        plan_sha256=h.sha(out/'plan.json'),raw_search_sha256=h.sha(out/'search_raw/results.json'),
        curve_check_sha256=h.sha(out/'checks/curve_check.json'),no_new_validation_capture_or_scores_before_freeze=True))
    (out/'candidate_freeze.sha256').write_text(h.sha(out/'candidate_freeze.json')+'\n')
    print('STAGE2 FROZEN',winner['id'],winner['guard_passed'],flush=True)
    tables={name:h.decode((out/'tables'/f'{name}.bin').read_bytes()) for name in frozen}
    normsfile=np.load(stage1/'weight_norms.npz');norms={k:normsfile[k] for k in normsfile.files}
    train_data={k:train[k] for k in ['raw','quantized','flattened_indices','layer','channel','token']}
    results=[h.evaluate_dataset(out,'train',train_data,tables,norms)]
    torch.set_num_threads(4);torch.manual_seed(0);torch.use_deterministic_algorithms(True)
    modelpath=json.loads((stage1/'plan.json').read_text())['model_path']
    model=GPT2LMHeadModel.from_pretrained(modelpath,local_files_only=True,attn_implementation='eager').eval()
    model.requires_grad_(False)
    ids_all=json.loads(h.HELDOUT.read_text())
    indices=[i for i,ids in enumerate(ids_all) if len(ids)==64][4:8]
    assert indices==plan['new_validation_indices']
    h.save(out/'heldout_manifest.json',dict(created_at=h.stamp(),paragraph_indices=indices,token_ids=[ids_all[i] for i in indices],
        freeze_sha256=h.sha(out/'candidate_freeze.json'),tokens_source_sha256=h.sha(h.HELDOUT)))
    for paragraph in indices:
        captured={};handles=[]
        for layer,block in enumerate(model.transformer.h):
            block.mlp.act=torch.nn.GELU(approximate='none')
            def capture_fn(module,inp,output,layer=layer):captured[layer]=inp[0].detach().contiguous().numpy().copy()
            handles.append(block.mlp.act.register_forward_hook(capture_fn))
        ids=torch.tensor([ids_all[paragraph]])
        with torch.inference_mode():model(input_ids=ids,attention_mask=torch.ones_like(ids),use_cache=False)
        for handle in handles:handle.remove()
        name=f'validation_{paragraph:04}'
        np.savez_compressed(out/'datasets'/f'{name}_all_layers.npz',**{f'layer_{i}':v for i,v in captured.items()})
        results.append(h.evaluate_dataset(out,name,h.sample_arrays(captured),tables,norms))
        print('STAGE2 EVALUATED',name,flush=True)
    held_results=results[1:]
    aggregate={name:{metric:(max(r['metrics'][name][metric] for r in held_results) if metric.endswith('max_abs')
                    else float(np.mean([r['metrics'][name][metric] for r in held_results])))
                    for metric in held_results[0]['metrics'][name]} for name in tables}
    for name in tables:
        numerator=denominator=0.
        for r in held_results:
            ds=np.load(out/'datasets'/f"{r['name']}.npz")
            numerator+=float(np.sum(ds['sumabs']*abs(ds[name+'_outputs']/h.C-ds['exact_gelu_at_quantized_input'])))
            denominator+=float(np.sum(ds['sumabs']))
        aggregate[name]['weighted_activation_mean_abs']=numerator/denominator
    summary=dict(created_at=h.stamp(),datasets=results,heldout_aggregate=dict(count=65536,pair_count=65536*768,metrics=aggregate),
        candidate_freeze_sha256=h.sha(out/'candidate_freeze.json'),guard_passed=winner['guard_passed'],winning_search_run=winner['id'],
        comparisons={},no_new_proofs=True,no_model_ppl=True,reference='exact erf GELU at quantized x times original B in real arithmetic',
        prior_validation_not_blind=True,new_heldout_indices=indices)
    for name in ['W10C','W10','U10']:
        summary['comparisons'][name]={split:{metric:dict(ratio=met[name][metric]/met['H05'][metric],
              reduction_percent=100*(1-met[name][metric]/met['H05'][metric]))
            for metric in ['product_mean_abs','product_max_abs','product_mean_square']}
            for split,met in [('train',results[0]['metrics']),('heldout',aggregate)]}
    h.save(out/'results.json',summary)
    lines=['# 第二階段：加入最大誤差保護的共享加權Hermite','',
        '第一階段全部資料保留。W10C只依原training與函數公式搜尋；凍結後才跑新的validation段落8、9、10、11。',
        f"訓練與曲線保護條件通過：{winner['guard_passed']}。所有表仍為400 bytes，候選10格。",'',
        '|資料|方法|乘B後平均絕對誤差|乘B後最大絕對誤差|','|---|---|---:|---:|']
    for split,met in [('原training',results[0]['metrics']),('新4段validation',aggregate)]:
        for name in tables:lines.append(f"|{split}|{name}|{met[name]['product_mean_abs']:.12e}|{met[name]['product_max_abs']:.12e}|")
    lines += ['', '限制：未測proof時間或memory；未加入B或乘積輸出的新量化規則；未測整層加總輸出或PPL。',
              '曲線最大值是高精度導數極值數值檢查，非區間算術嚴格上界證明。訓練最大誤差保護不保證新資料最大誤差也改善。',
              'validation使用既有研究資料中的另外四段，只能稱本階段未參與設計，不稱整個研究首次接觸。','']
    (out/'RESULTS.md').write_text('\n'.join(lines))
    h.save(out/'completion.json',dict(completed_at=h.stamp(),numerical_study_complete=True,independent_audit_pending=True,
        fingerprints={str(p.relative_to(out)):h.sha(p) for p in out.rglob('*') if p.is_file()}))
    print(json.dumps(summary['comparisons']['W10C'],indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('output',type=Path);p.add_argument('--stage1',type=Path,required=True)
    a=p.parse_args();main(a.output.resolve(),a.stage1.resolve())
