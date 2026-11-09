"""Independent mathematical and packed-storage audit; no candidate imports."""
import argparse
from bisect import bisect_right
from datetime import datetime
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import struct
from zoneinfo import ZoneInfo

import mpmath as mp
import numpy as np
from safetensors import safe_open

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'output/gelu-hermite-remez-proof-benchmark-2026-11-02'
MODEL = ROOT / 'YCThesisRepo-macos/src/models/gpt2/model.safetensors'
S, C = 2**24, 2**40
P = 21888242871839275222246405745257275088548364400416034343698204186575808495617


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)+'\n')


def unpack(path):
    data = path.read_bytes()
    assert len(data) == 400
    assert data[:4] == b'HWT1'
    mode, n, se, ce = data[4:8]
    assert mode in (0, 1) and (se, ce) == (24, 40)
    left, right = struct.unpack('<ii', data[8:16])
    assert (left, right) == (-4*S, 2*S)
    coeff = [[int.from_bytes(data[16+8*(4*j+k):24+8*(4*j+k)], 'little', signed=True)
              for k in range(4)] for j in range(n)]
    end = 16+32*n
    if mode == 0:
        assert (right-left) % n == 0
        nodes = [left+i*((right-left)//n) for i in range(n+1)]
    else:
        nodes = [left]+[int.from_bytes(data[end+4*j:end+4*j+4], 'little', signed=True)
                       for j in range(n-1)]+[right]
        end += 4*(n-1)
    assert all(a < b for a, b in zip(nodes, nodes[1:]))
    assert all(v == 0 for v in data[end:])
    return nodes, coeff, dict(mode=mode, cells=n, effective_bytes=end,
                             allocated_bytes=len(data), padding_bytes=len(data)-end)


def integer_value(q, nodes, coeff):
    assert nodes[0] <= q <= nodes[-1]
    j = min(bisect_right(nodes, q)-1, len(coeff)-1)
    local = q-nodes[j]
    numerator = sum(coeff[j][k] * local**k * S**(3-k) for k in range(4))
    quotient, remainder = divmod(numerator, S**3)
    assert 0 <= remainder < S**3
    assert -(2**47) <= quotient < 2**47
    return quotient, j, local


def f(x):
    return x * mp.erfc(-x/mp.sqrt(2))/2


def reconstruct(nodes):
    rows = []
    for left, right in zip(nodes, nodes[1:]):
        a, b = mp.mpf(left)/S, mp.mpf(right)/S
        h = b-a
        # Solve the endpoint value/slope equations, independently of the
        # candidate's explicit power-basis coefficient formula.
        mat = mp.matrix([[1, 0, 0, 0], [0, 1, 0, 0],
                         [1, h, h*h, h**3], [0, 1, 2*h, 3*h*h]])
        coeff = mp.lu_solve(mat, mp.matrix([f(a), mp.diff(f,a), f(b), mp.diff(f,b)]))
        rows.append([int(mp.nint(v*C)) for v in coeff])
        for u in [mp.mpf(0), mp.mpf('0.37'), mp.mpf(1)]:
            endpoint = ((2*u**3-3*u*u+1)*f(a)+(u**3-2*u*u+u)*h*mp.diff(f,a)
                        +(-2*u**3+3*u*u)*f(b)+(u**3-u*u)*h*mp.diff(f,b))
            assert abs(mp.fsum(coeff[k]*(h*u)**k for k in range(4))-endpoint) < mp.mpf('1e-75')
    return rows


def metric_values(errors, sums, maxima, squares):
    n = len(errors)
    absolute = list(map(abs, errors))
    weighted = mp.fsum(mp.mpf(float(w))*e for w,e in zip(sums,absolute))
    return dict(activation_mean_abs=mp.fsum(absolute)/n,
        activation_max_abs=max(absolute),
        product_mean_abs=weighted/(n*768),
        product_max_abs=max(mp.mpf(float(w))*e for w,e in zip(maxima,absolute)),
        product_mean_square=mp.fsum(mp.mpf(float(w))*e*e for w,e in zip(squares,errors))/(n*768),
        weighted_activation_mean_abs=weighted/mp.fsum(map(lambda w:mp.mpf(float(w)),sums)),
        activation_signed_mean=mp.fsum(errors)/n)


def assert_reported(actual, reported):
    for key, value in actual.items():
        delta = abs(value-mp.mpf(reported[key]))
        assert delta <= mp.mpf('5e-17')+abs(value)*mp.mpf('5e-10'), (key, str(value), reported[key], str(delta))


def main(out):
    review = out/'independent_audit'
    review.mkdir(exist_ok=False)
    freeze_path = out/'candidate_freeze.json'
    freeze_hash = digest(freeze_path)
    freeze = json.loads(freeze_path.read_text())
    assert (out/'candidate_freeze.sha256').read_text().strip() == freeze_hash
    plan = json.loads((out/'plan.json').read_text())
    assert digest(out/'plan.json') == freeze['plan_sha256'] == (out/'plan.sha256').read_text().strip()
    assert digest(out/'initial_nodes.json') == freeze['initial_nodes_sha256']
    assert digest(out/'source/weighted_hermite_table.py') == plan['script_sha256']
    baseline = json.loads((BASE/'H05.json').read_text())
    results = json.loads((out/'results.json').read_text())
    report = dict(started_at=datetime.now(ZoneInfo('Asia/Taipei')).isoformat(),
        script_sha256=digest(Path(__file__)), candidate_freeze_sha256=freeze_hash,
        method='Independent byte decoding, 85-digit endpoint linear-system reconstruction, exact integer powers, 70-digit erf references',
        tables={}, datasets={}, all_passed=False)
    frozen_digests = {}
    tables = {}
    with mp.workdps(85):
        for name, hashes in freeze['tables'].items():
            for suffix, field in [('bin','table_sha256'), ('json','metadata_sha256')]:
                path = out/'tables'/f'{name}.{suffix}'
                assert digest(path) == hashes[field]
                frozen_digests[str(path.relative_to(out))] = hashes[field]
            nodes, coeff, storage = unpack(out/'tables'/f'{name}.bin')
            meta = json.loads((out/'tables'/f'{name}.json').read_text())
            assert nodes == meta['nodes_q'] and coeff == meta['coefficients']
            for key in ['cells','effective_bytes','allocated_bytes','padding_bytes']:
                assert storage[key] == meta[key]
            assert reconstruct(nodes) == coeff
            if name == 'H05':
                assert coeff == baseline['coefficients'] and storage['effective_bytes'] == 400
            else:
                assert storage['effective_bytes'] == 372 and storage['padding_bytes'] == 28
                search_path=out/'search_raw'/f'{name}.json'
                assert digest(search_path) == freeze['raw_search_hashes'][search_path.name]
                runs=json.loads(search_path.read_text())
                assert len(runs) == plan['search']['starts_per_objective']
                winner=min((r for r in runs if r['valid']),key=lambda r:r['exact_integer_output_score'])
                assert winner['id'] == meta['source_run'] and winner['nodes_q'] == nodes and winner['coefficients'] == coeff
            boundaries=sorted({q for b in nodes for q in [b-1,b,b+1] if nodes[0] <= q <= nodes[-1]})
            for q in boundaries:
                y,j,t=integer_value(q,nodes,coeff)
                exact=sum(Fraction(v,C)*Fraction(t,S)**k for k,v in enumerate(coeff[j]))*C
                assert y == exact.numerator//exact.denominator
            bounds=[]
            for j, row in enumerate(coeff):
                h=nodes[j+1]-nodes[j]
                nb=sum(abs(row[k])*h**k*S**(3-k) for k in range(4))
                equation_bound=nb+2**47*S**3+S**3-1
                assert equation_bound < P and (nb+S**3-1)//S**3 < 2**47
                bounds.append(str(equation_bound))
            report['tables'][name]={**storage,'boundary_checks':len(boundaries),'coefficients_independently_reconstructed':True,
                'largest_integer_equation_bound':str(max(map(int,bounds))),'no_modular_wrap':True}
            tables[name]=(nodes,coeff)
    # Maximum irregular cell count at unchanged 64-bit coefficient/32-bit node layout.
    assert 16+11*32+10*4 == 408 > 400
    report['capacity_note']='H05 uses all 400 bytes; W10/U10 use 372 data bytes plus 28 zero padding. Same allocated capacity, not equal meaningful data or Halo2 memory.'
    with safe_open(MODEL,framework='numpy') as handle:
        norms={key:[] for key in ['sumabs','maxabs','sumsq']}
        for l in range(12):
            weights=handle.get_tensor(f'h.{l}.mlp.c_proj.weight').astype(np.float64)
            assert weights.shape == (3072,768)
            norms['sumabs'].append(np.abs(weights).sum(axis=1))
            norms['maxabs'].append(np.abs(weights).max(axis=1))
            norms['sumsq'].append((weights*weights).sum(axis=1))
        norms={k:np.array(v) for k,v in norms.items()}
    all_errors={name:[] for name in tables}
    all_factors={k:[] for k in norms}
    with mp.workdps(70):
        for row in results['datasets']:
            name=row['name']; path=out/'datasets'/f'{name}.npz'
            assert digest(path)==row['data_sha256']
            ds=np.load(path); q=ds['quantized']; idx=ds['flattened_indices']
            assert len(q)==row['count']==16384 and row['pair_count']==16384*768
            assert np.array_equal(ds['layer'],idx//(64*3072))
            assert np.array_equal(ds['channel'],idx%3072)
            assert np.array_equal(ds['token'],idx//3072%64)
            factors={k:v[ds['layer'],ds['channel']] for k,v in norms.items()}
            for k,v in factors.items():assert np.array_equal(v,ds[k]),(name,k)
            truth=[f(mp.mpf(int(v))/S) for v in q]
            truth_delta=max(abs(t-mp.mpf(float(v))) for t,v in zip(truth,ds['exact_gelu_at_quantized_input']))
            assert truth_delta < mp.mpf('3e-16')
            metrics={}
            for method,(nodes,coeff) in tables.items():
                expected=[integer_value(int(v),nodes,coeff)[0] for v in q]
                assert expected==ds[method+'_outputs'].tolist()
                if name=='train' and method=='H05':assert expected==baseline['expected_outputs']
                errors=[mp.mpf(y)/C-t for y,t in zip(expected,truth)]
                m=metric_values(errors,factors['sumabs'],factors['maxabs'],factors['sumsq'])
                assert_reported(m,row['metrics'][method])
                metrics[method]={k:mp.nstr(v,55) for k,v in m.items()}
                if name!='train':all_errors[method].extend(errors)
            if name!='train':
                for k,v in factors.items():all_factors[k].extend(v.tolist())
            report['datasets'][name]=dict(count=len(q),metrics=metrics,reference_float_conversion_max_error=mp.nstr(truth_delta,30),
                all_integer_outputs_match=True,weight_mapping_matches_checkpoint=True)
            print('Independent numerical audit passed',name,flush=True)
        aggregate={}
        for name,errors in all_errors.items():
            m=metric_values(errors,all_factors['sumabs'],all_factors['maxabs'],all_factors['sumsq'])
            assert len(errors)==results['heldout_aggregate']['count']==65536
            assert_reported(m,results['heldout_aggregate']['metrics'][name])
            aggregate[name]={k:mp.nstr(v,55) for k,v in m.items()}
        report['heldout_aggregate']=aggregate
        report['tradeoff']={}
        for split, source in [('train',report['datasets']['train']['metrics']),('heldout',aggregate)]:
            maes={k:mp.mpf(v['product_mean_abs']) for k,v in source.items()}
            maxima={k:mp.mpf(v['product_max_abs']) for k,v in source.items()}
            report['tradeoff'][split]=dict(W10_mean_reduction_percent=mp.nstr(100*(1-maes['W10']/maes['H05']),40),
                W10_max_ratio=mp.nstr(maxima['W10']/maxima['H05'],40),
                W10_vs_U10_mean_ratio=mp.nstr(maes['W10']/maes['U10'],40))
            for name in ['W10','U10']:
                for metric in ['product_mean_abs','product_max_abs','product_mean_square']:
                    ratio=mp.mpf(source[name][metric])/mp.mpf(source['H05'][metric])
                    advertised=results['comparisons'][name][split][metric]
                    assert abs(ratio-advertised['ratio']) < mp.mpf('1e-8')
        report['tradeoff_note']='W10 improves average product error, but its observed maximum product error is worse. No all-errors-improve claim.'
    assert digest(freeze_path)==freeze_hash
    for relative, hash_ in frozen_digests.items():assert digest(out/relative)==hash_
    report['all_passed']=True
    report['completed_at']=datetime.now(ZoneInfo('Asia/Taipei')).isoformat()
    save(review/'review.json',report)
    print(json.dumps(report['tradeoff'],indent=2),flush=True)


if __name__ == '__main__':
    parser=argparse.ArgumentParser();parser.add_argument('output',type=Path)
    main(parser.parse_args().output.resolve())
