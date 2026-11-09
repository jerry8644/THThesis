"""Independent review of the second weighted-Hermite study.

Uses independent stage-1 audit helpers, never candidate implementation helpers.
"""
import argparse
from datetime import datetime
import json
from pathlib import Path
from zoneinfo import ZoneInfo

import mpmath as mp
import numpy as np

from audit_weighted_hermite_table import (
    ROOT, S, C, P, digest, save, unpack, integer_value, reconstruct, f,
    metric_values, assert_reported,
)


def unique(points):
    result=[]
    for v in sorted(points):
        if not result or abs(v-result[-1]) > mp.mpf('1e-65'):
            result.append(v)
    return result


def monotone_roots(fn, critical):
    """Root isolation given all stationary points of fn, then numerical bisection."""
    points=unique(critical)
    roots=[x for x in points if abs(fn(x)) < mp.mpf('1e-70')]
    for left,right in zip(points,points[1:]):
        lo,hi=left,right
        fl,fr=fn(lo),fn(hi)
        if fl*fr < 0:
            for _ in range(270):
                mid=(lo+hi)/2;fm=fn(mid)
                if fl*fm <= 0:hi=mid
                else:lo=mid;fl=fm
            roots.append((lo+hi)/2)
    return unique(roots)


def independent_extrema(nodes, rows):
    """Known GELU fourth-derivative roots isolate derivative roots recursively.

    All computations remain numerical high precision, not interval arithmetic.
    """
    records=[]
    with mp.workdps(85):
        g4_roots=sorted([sign*mp.sqrt((7+rad*mp.sqrt(33))/2) for sign in [-1,1] for rad in [-1,1]])
        for index,(qa,qb,row) in enumerate(zip(nodes,nodes[1:],rows)):
            a,b=mp.mpf(qa)/S,mp.mpf(qb)/S
            c=[mp.mpf(v)/C for v in row]
            def density(x):return mp.exp(-x*x/2)/mp.sqrt(2*mp.pi)
            def d3(x):return (x**3-4*x)*density(x)-6*c[3]
            def d2(x):return (2-x*x)*density(x)-2*c[2]-6*c[3]*(x-a)
            def d1(x):return mp.erfc(-x/mp.sqrt(2))/2+x*density(x)-c[1]-2*c[2]*(x-a)-3*c[3]*(x-a)**2
            def error(x):return f(x)-mp.fsum(c[k]*(x-a)**k for k in range(4))
            r3=monotone_roots(d3,[a]+[v for v in g4_roots if a<v<b]+[b])
            r2=monotone_roots(d2,[a]+r3+[b])
            r1=monotone_roots(d1,[a]+r2+[b])
            candidates=[(abs(error(x)),x) for x in [a,b]+r1]
            maximum,where=max(candidates)
            records.append(dict(cell=index,max_abs=mp.nstr(maximum,65),at=mp.nstr(where,65),
                first_derivative_roots=[mp.nstr(v,65) for v in r1],
                second_derivative_roots=len(r2),third_derivative_roots=len(r3)))
        maximum=max(mp.mpf(r['max_abs']) for r in records)
        return dict(cells=records,quantized_polynomial_max_abs=mp.nstr(maximum,65),
            including_final_floor_upper_bound=mp.nstr(maximum+mp.mpf(1)/C,65),
            method='85-digit numerical root isolation by analytic fourth-derivative critical points, descending to first derivative; not interval certified')


def main(out):
    review=out/'independent_audit';review.mkdir(exist_ok=False)
    stage1=out.parent
    stage1_review=json.loads((stage1/'independent_audit/review.json').read_text())
    assert stage1_review['all_passed']
    freeze_path=out/'candidate_freeze.json';freeze_hash=digest(freeze_path)
    freeze=json.loads(freeze_path.read_text())
    assert (out/'candidate_freeze.sha256').read_text().strip()==freeze_hash
    plan=json.loads((out/'plan.json').read_text())
    assert digest(out/'plan.json')==freeze['plan_sha256']==(out/'plan.sha256').read_text().strip()
    assert digest(out/'source/weighted_hermite_max_guard.py')==plan['source_script_sha256']
    assert digest(out/'source/weighted_hermite_table.py')==plan['helper_sha256']
    assert digest(out/'search_raw/results.json')==freeze['raw_search_sha256']
    assert digest(out/'checks/curve_check.json')==freeze['curve_check_sha256']
    assert digest(stage1/'results.json')==plan['known_stage1_results_sha256']
    assert digest(stage1/'candidate_freeze.json')==plan['known_stage1_freeze_sha256']
    results=json.loads((out/'results.json').read_text())
    report=dict(started_at=datetime.now(ZoneInfo('Asia/Taipei')).isoformat(),
        script_sha256=digest(Path(__file__)),helper_sha256=digest(Path(__file__).with_name('audit_weighted_hermite_table.py')),
        candidate_freeze_sha256=freeze_hash,stage1_review_sha256=digest(stage1/'independent_audit/review.json'),
        tables={},datasets={},all_passed=False)
    tables={};frozen_digests={}
    with mp.workdps(85):
        for name,hashes in freeze['tables'].items():
            for suffix,key in [('bin','table_sha256'),('json','metadata_sha256')]:
                path=out/'tables'/f'{name}.{suffix}'
                assert digest(path)==hashes[key]
                frozen_digests[str(path.relative_to(out))]=hashes[key]
                if name!='W10C':assert digest(path)==digest(stage1/'tables'/path.name)
            nodes,coeff,storage=unpack(out/'tables'/f'{name}.bin')
            meta=json.loads((out/'tables'/f'{name}.json').read_text())
            assert nodes==meta['nodes_q'] and coeff==meta['coefficients']
            for key in ['cells','effective_bytes','allocated_bytes','padding_bytes']:assert storage[key]==meta[key]
            if name=='W10C':
                assert storage['effective_bytes']==372 and storage['padding_bytes']==28
                assert reconstruct(nodes)==coeff
                for j,row in enumerate(coeff):
                    h=nodes[j+1]-nodes[j]
                    nbound=sum(abs(row[k])*h**k*S**(3-k) for k in range(4))
                    assert nbound+2**47*S**3+S**3-1 < P
                    assert (nbound+S**3-1)//S**3<2**47
            tables[name]=(nodes,coeff);report['tables'][name]=storage
    raw=json.loads((out/'search_raw/results.json').read_text())
    assert len(raw)==plan['optimization']['starts']==12
    feasible=[r for r in raw if r['guard_passed']]
    chosen=min(feasible,key=lambda r:r['metrics']['weighted_activation_mean_abs']) if feasible else min(raw,key=lambda r:r['normalized_violation'])
    meta=json.loads((out/'tables/W10C.json').read_text())
    assert chosen['id']==meta['source_run']==results['winning_search_run']
    assert chosen['nodes_q']==tables['W10C'][0] and chosen['coefficients']==tables['W10C'][1]
    assert chosen['guard_passed']==meta['guard_passed']==freeze['guard_passed']==results['guard_passed']
    curve=independent_extrema(*tables['W10C'])
    curve_old=json.loads((out/'checks/curve_check.json').read_text())
    with mp.workdps(85):
        assert abs(mp.mpf(curve['quantized_polynomial_max_abs'])-mp.mpf(curve_old['quantized_polynomial_max_abs']))<mp.mpf('1e-25')
    report['independent_curve_check']=curve
    report['baseline_curve_check']=independent_extrema(*tables['H05'])
    normsfile=np.load(stage1/'weight_norms.npz');norms={k:normsfile[k] for k in normsfile.files}
    all_errors={name:[] for name in tables};all_factors={k:[] for k in norms}
    with mp.workdps(70):
        for row in results['datasets']:
            name=row['name'];path=out/'datasets'/f'{name}.npz'
            assert digest(path)==row['data_sha256']
            ds=np.load(path);q=ds['quantized'];idx=ds['flattened_indices']
            assert len(q)==row['count']==16384 and row['pair_count']==16384*768
            assert np.array_equal(ds['layer'],idx//(64*3072))
            assert np.array_equal(ds['channel'],idx%3072)
            assert np.array_equal(ds['token'],idx//3072%64)
            factors={k:v[ds['layer'],ds['channel']] for k,v in norms.items()}
            for k,v in factors.items():assert np.array_equal(v,ds[k])
            truth=[f(mp.mpf(int(v))/S) for v in q]
            assert max(abs(t-mp.mpf(float(v))) for t,v in zip(truth,ds['exact_gelu_at_quantized_input']))<mp.mpf('3e-16')
            metrics={}
            for method,(nodes,coeff) in tables.items():
                expected=[integer_value(int(v),nodes,coeff)[0] for v in q]
                assert expected==ds[method+'_outputs'].tolist()
                errors=[mp.mpf(y)/C-t for y,t in zip(expected,truth)]
                m=metric_values(errors,factors['sumabs'],factors['maxabs'],factors['sumsq'])
                assert_reported(m,row['metrics'][method])
                metrics[method]={k:mp.nstr(v,55) for k,v in m.items()}
                if name!='train':all_errors[method].extend(errors)
            if name!='train':
                for k,v in factors.items():all_factors[k].extend(v.tolist())
            report['datasets'][name]=dict(count=len(q),metrics=metrics,all_integer_outputs_match=True)
            print('Independent stage2 audit passed',name,flush=True)
        aggregate={}
        for name,errors in all_errors.items():
            m=metric_values(errors,all_factors['sumabs'],all_factors['maxabs'],all_factors['sumsq'])
            assert len(errors)==results['heldout_aggregate']['count']==65536
            assert_reported(m,results['heldout_aggregate']['metrics'][name])
            aggregate[name]={k:mp.nstr(v,55) for k,v in m.items()}
        report['heldout_aggregate']=aggregate
        maxima=report['datasets']['train']['metrics']
        train_max=mp.mpf(maxima['W10C']['product_max_abs'])
        target=mp.mpf(plan['constraints']['training_product_max_target'])
        curve_bound=mp.mpf(curve['including_final_floor_upper_bound'])
        curve_target=mp.mpf(plan['constraints']['curve_quantized_polynomial_target'])
        actual_guard=bool(train_max<=target and curve_bound<=curve_target)
        assert actual_guard==freeze['guard_passed']
        report['strict_guard']=dict(passed=actual_guard,training_max=mp.nstr(train_max,55),
            training_max_target=mp.nstr(target,55),training_max_to_target_ratio=mp.nstr(train_max/target,55),
            curve_upper_bound=mp.nstr(curve_bound,55),curve_target=mp.nstr(curve_target,55),
            note='Original strict guard unchanged. Fallback candidate may improve baseline while failing its stricter 5% target.')
        report['comparisons']={}
        for split,source in [('train',report['datasets']['train']['metrics']),('heldout',aggregate)]:
            report['comparisons'][split]={}
            for name in ['W10C','W10','U10']:
                report['comparisons'][split][name]={}
                for metric in ['product_mean_abs','product_max_abs','product_mean_square']:
                    ratio=mp.mpf(source[name][metric])/mp.mpf(source['H05'][metric])
                    assert abs(ratio-results['comparisons'][name][split][metric]['ratio'])<mp.mpf('1e-8')
                    report['comparisons'][split][name][metric]=dict(ratio=mp.nstr(ratio,45),reduction_percent=mp.nstr(100*(1-ratio),45))
    assert digest(freeze_path)==freeze_hash
    for relative,hash_ in frozen_digests.items():assert digest(out/relative)==hash_
    report['all_passed']=True
    report['limitations']=['Numerical extrema check, not interval-certified theorem',
        'B uses archived float32 constants in real arithmetic; no new quantized B/product-output semantics',
        'No proof time, proving RSS, model PPL or summed layer output measured',
        '400-byte packed capacity does not mean equal Halo2 table footprint']
    report['completed_at']=datetime.now(ZoneInfo('Asia/Taipei')).isoformat()
    save(review/'review.json',report)
    print(json.dumps(dict(strict_guard=report['strict_guard'],W10C_heldout=report['comparisons']['heldout']['W10C']),indent=2),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('output',type=Path)
    main(parser.parse_args().output.resolve())
