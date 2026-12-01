"""Audit each saved joint packing/batch run and its independent verifier receipts."""
import argparse
import hashlib
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

from audit_small_table_many_inputs import ROOT, close, read, sha, trace_audit

REFERENCE = ROOT/'output/halo2-small-table-many-inputs-2026-11-18'
DEFAULT = ROOT/'output/halo2-joint-batch-packing-2026-11-18'


def check_run(directory, row, frozen):
    timing = read(directory/'timing.json')
    verifier = read(directory/'independent_verification.json')
    stem = timing['id']
    case = frozen[stem]
    assert read(directory/'public.json') == case['inputs']
    batch, lanes, bits = (row[k] for k in ('batch','lanes','bits'))
    assert (batch, lanes, bits) == (timing['batch_size'],timing['packing_lanes'],timing['digit_bits'])
    assert timing['inputs'] == len(case['inputs']) == 10000
    assert timing['actual_input_rows'] == math.ceil(batch/lanes)
    table_size = len(case['cells'])
    assert table_size == timing['function_rows']
    k = (max(table_size, math.ceil(batch/lanes), 1 << bits) + 63).bit_length()
    assert timing['k'] == k and timing['domain_rows'] == 1 << k
    assert timing['range_lookup_rows'] == 1 << bits
    assert timing['per_lane_advice_columns'] == (68 if bits == 4 else 44)
    assert timing['per_lane_lookup_arguments'] == (53 if bits == 4 else 29)
    assert timing['advice_columns'] == timing['per_lane_advice_columns'] * lanes
    assert timing['lookup_arguments'] == timing['per_lane_lookup_arguments'] * lanes
    assert timing['instance_columns'] == 3 * lanes
    assert timing['range_table_copies'] == timing['coefficient_table_copies'] == 1
    assert timing['selector_count'] == lanes
    assert not verifier['loaded_witness'] and verifier['passed'] and verifier['warmup_verified']
    assert (directory/'warmup.proof').stat().st_size > 0
    chunks = timing['batches']
    checks = verifier['checks']
    n = math.ceil(10000/batch)
    assert len(chunks) == len(checks) == timing['formal_proofs'] == verifier['formal_proofs_checked'] == n
    assert sum(c['real_inputs'] for c in chunks) == 10000
    assert sum(c['padded_inputs'] for c in chunks) == timing['padded_inputs'] == batch*n-10000
    for i,(c,v) in enumerate(zip(chunks,checks)):
        assert c['input_offset'] == i*batch and c['real_inputs'] == min(batch,10000-i*batch)
        assert c['padded_inputs'] == batch-c['real_inputs']
        assert c['batch'] == v['batch'] == i
        assert v['verified'] and v['wrong_output_rejected'] and v['last_packed_input_output_rejected']
        assert v['last_checked_lane'] == (batch-1)%lanes
        assert c['proof_bytes'] == v['proof_bytes'] == (directory/f'batch_{i:05}.proof').stat().st_size
    assert len(list(directory.glob('batch_*.proof'))) == n
    assert sum(c['proof_bytes'] for c in chunks) == verifier['total_proof_bytes'] == timing['total_proof_bytes']
    for part,total in [('proof_seconds','total_prove_seconds'),('write_seconds','total_proof_write_seconds'),('witness_and_proof_seconds','total_witness_and_proof_seconds')]:
        close(sum(c[part] for c in chunks), timing[total])
    close(sum(v['verify_seconds'] for v in checks),verifier['valid_verify_seconds'])
    assert timing['formal_wall_seconds'] >= timing['total_witness_and_proof_seconds'] + timing['total_proof_write_seconds']
    trace_audit(directory/'formal_rss.json',timing['formal_wall_seconds'],timing['peak_rss_bytes'],timing['max_sampling_gap_seconds'])
    trace_audit(directory/'verification_rss.json',verifier['entire_verifier_seconds'],verifier['peak_rss_bytes'],verifier['max_sampling_gap_seconds'])
    seconds = timing['formal_wall_seconds'] + verifier['valid_verify_seconds']
    peak_mib = timing['process_lifetime_peak_rss_bytes'] / 2**20
    assert stem == f"{row['method']}_h{row['h']}"
    close(row['formal'],timing['formal_wall_seconds'])
    close(row['verify'],verifier['valid_verify_seconds'])
    close(row['keygen'],timing['keygen_seconds'])
    assert row['domain'] == timing['domain_rows'] and row['proofs'] == n
    assert row['proof_bytes'] == timing['total_proof_bytes']
    close(row['t'],seconds)
    close(row['m'],peak_mib)
    return {'case':stem,'seconds':seconds,'peak_mib':peak_mib,'proofs':n,'bytes':timing['total_proof_bytes']}


def audit_stages(out, rows):
    stages = list(dict.fromkeys(r['stage'] for r in rows))
    prefix = []
    confirmed = defaultdict(list)
    for stage in stages:
        plan = read(out/f'{stage}_plan.json')
        if prefix:
            previous = (json.dumps(prefix, indent=2, ensure_ascii=False)+'\n').encode()
            assert hashlib.sha256(previous).hexdigest() == plan['prior_rows_sha256']
        else:
            assert plan['prior_rows_sha256'] is None
        for path,digest in plan['hashes'].items():
            assert sha(Path(path)) == digest, path
        actual = [r for r in rows if r['stage']==stage]
        expected = {(h,method,*options,turn) for h,settings in plan['settings'].items()
                    for options in settings for method in ('HR_tails','H_uniform')
                    for turn in range(1,plan['rounds']+1)}
        assert len(actual) == len(expected)
        assert {(r['h'],r['method'],r['batch'],r['lanes'],r['bits'],r['round']) for r in actual} == expected
        if plan['rounds']>=3:
            for r in actual:
                confirmed[(r['h'],r['method'],r['batch'],r['lanes'],r['bits'])].append(r)
        prefix.extend(actual)
    assert rows == prefix
    summaries=[]
    for (h, method, batch, lanes, bits),replicates in sorted(confirmed.items()):
        summaries.append(dict(h=h, method=method, batch=batch, lanes=lanes, bits=bits,
                              repeats=len(replicates),t=statistics.median(r['t'] for r in replicates),
                              m=max(r['m'] for r in replicates)))
    comparisons={}
    for h in sorted({item['h'] for item in summaries}):
        yc=[s for s in summaries if s['h']==h and s['method']=='H_uniform']
        th=[s for s in summaries if s['h']==h and s['method']=='HR_tails']
        fast=min(yc,key=lambda s:s['t']); low=min(yc,key=lambda s:s['m'])
        comparisons[h]=dict(yc_fastest=fast,yc_least_memory=low,
                            th_joint_winners=[s for s in th if s['t']<fast['t'] and s['m']<low['m']],
                            th_fastest=min(th,key=lambda s:s['t']),th_least_memory=min(th,key=lambda s:s['m']))
    return stages, comparisons


def audit(out):
    hashes = read(REFERENCE/'artifact_hashes.json')
    refs = ['frozen_binaries/packed_bounded_table_bench','final_sources/packed_bounded_table_bench.rs']
    refs += [f'cases/{m}_h{h}.json' for m in ['HR_tails','H_uniform'] for h in ['0.5','0.25']]
    refs += [str(p.relative_to(REFERENCE)) for p in (REFERENCE/'params').glob('k*.bin')]
    assert all(sha(REFERENCE/f) == hashes[f] for f in refs)
    cases = {Path(f).stem:read(REFERENCE/f) for f in refs if f.startswith('cases/')}
    xs = {tuple(x['x'] for x in c['inputs']) for c in cases.values()}
    assert len(xs)==1 and len(next(iter(xs)))==10000
    rows = read(out/'rows.json')
    checked=[]
    assert len(rows) == len({r['name'] for r in rows})
    dirs = {p.parent.name for p in (out/'runs').glob('*/timing.json')}
    assert dirs == {r['name'] for r in rows}
    for row in rows:
        checked.append(check_run(out/'runs'/row['name'],row,cases))
    stages, comparisons = audit_stages(out, rows)
    return {'passed':True, 'stages':stages,'independent_confirmed_comparison':comparisons, 'reviewed_runs':len(checked),'formal_proofs':sum(v['proofs'] for v in checked),
            'warmup_proofs':len(checked),'checked_archived_components':len(refs),'rows_sha256':sha(out/'rows.json'),
            'scope':'Recomputed saved full-pipeline+valid-verification time and peak RSS, source fingerprints, all 10000 public triples, per-batch order/padding, proof lengths and independent-verifier receipts.'}


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('out',type=Path,nargs='?',default=DEFAULT)
    args=p.parse_args();result=audit(args.out)
    with (args.out/'independent_audit.json').open('x') as f:
        json.dump(result,f,indent=2);f.write('\n')
    print(result)
