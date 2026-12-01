"""Read-only independent reduction of all completed raw timing and input files."""
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys
import numpy as np

out=Path(sys.argv[1]).resolve()
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
read=lambda p:json.loads(Path(p).read_text())
plan=read(out/'plan.json');summary=read(out/'summary.json')
assert sha(out/'plan.json')==(out/'plan.sha256').read_text().strip()
assert sha(out/'source/hermite_precision_bench.rs')==plan['rust_sha256']
assert sha(out/'source/run.py')==plan['driver_sha256']
assert sha(out/'shared_real_inputs.npy')==plan['input_sha256']
assert sha(plan['source_input'])==plan['source_input_sha256']
real=np.load(out/'shared_real_inputs.npy')
ids=np.load(out/'source_flat_indices.npy');original=np.load(plan['source_input'])
pool=np.concatenate([original[f'gelu_{i}'].ravel() for i in range(12)])
assert np.array_equal(pool[ids].astype(np.float64),real)
assert len(real)==512
assert read(out/'python_audit.json')['all_passed']
assert read(out/'preflight.json')['passed']
assert sha(out/'params_k10.bin')==read(out/'preflight.json')['params_sha256']
rows=[];proofs=0;gaps=[]
for e in plan['entries']:
    case_path=out/'cases'/f"{e['id']}.json";assert sha(case_path)==e['case_sha256']
    case=read(case_path)
    assert [v['x'] for v in case['inputs']]==[round(float(x)*e['A']) for x in real]
    checks=read(out/'checks'/e['id']/'checks.json')
    assert checks['passed'] and len(checks['tampering_rejected'])==16
    acc=read(out/'cases'/f"{e['id']}_accuracy.json")['cells']
    u=sum(r['ideal_mae'] for r in acc)/len(acc)
    q=sum(r['quantization_extra_mae'] for r in acc)/len(acc)
    assert math.isclose(q/u,e['fixed_pipeline_error_ratio'],rel_tol=1e-14)
    times=[];peaks=[];nibbles=[]
    for rnd in range(1,9):
        d=out/'sessions'/f"r{rnd:02d}_{e['id']}"
        verify=read(d/'independent_verification.json')
        assert verify['passed'] and verify['proofs']==2
        assert read(d/'public.json')==case['inputs']
        stats=read(d/'timing.json')
        assert stats['k']==10 and stats['domain_rows']==1024 and stats['inputs']==512
        assert stats['table_rows']==len(case['cells'])
        for i,t in enumerate(stats['trials']):
            assert t['verified'] and t['corrupt_proof_rejected'] and t['wrong_output_rejected']
            assert (d/f'trial_{i}.proof').stat().st_size==t['proof_bytes']
            trace=read(d/f'trial_{i}_rss.json')
            assert len(trace)>2 and trace[0][0]==0 and trace[-1][0]==t['seconds']
            assert all(a[0]<=b[0] for a,b in zip(trace,trace[1:]))
            peak=max(v[1] for v in trace)
            gap=max(b[0]-a[0] for a,b in zip(trace,trace[1:]))
            assert peak==t['peak_rss_bytes'] and math.isclose(gap,t['max_sampling_gap_seconds'],abs_tol=1e-14)
            gaps.append(gap);proofs+=1
            if not t['warmup']:times.append(t['seconds']);peaks.append(peak)
    saved=next(r for r in summary['rows'] if r['id']==e['id'])
    assert len(times)==8
    assert statistics.median(times)==saved['median_seconds']
    assert max(peaks)/2**20==saved['max_rss_mib']
    assert statistics.median(peaks)/2**20==saved['median_rss_mib']
    positions=[next(j for j,x in enumerate([v for v in plan['schedule'] if v['round']==rnd and v['id'].split('_')[0]==e['id'].split('_')[0]]) if x['id']==e['id']) for rnd in range(1,9)]
    assert all(positions.count(j)==2 for j in range(4))
    rows.append(dict(id=e['id'],all_passed=True,positions=positions))
assert proofs==192
result=dict(all_passed=True,cases=rows,proofs=proofs,formal_proofs=96,
            shared_real_inputs_reproduced=True,all_raw_statistics_recomputed=True,
            all_sources_unchanged=True,max_sampling_gap_seconds=max(gaps),
            memory_scope='sampled whole-process peak, not guaranteed instantaneous peak',
            reviewer='separate deterministic audit program, same assistant; not an independent human review')
target=out/'post_run_audit.json';assert not target.exists()
target.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
print(json.dumps({k:v for k,v in result.items() if k!='cases'}))
