"""Independent read-only numerical/measurement audit of the many-input experiment.

No proof benchmarks run here. The verifier process must have already verified every
saved proof. This checks those receipts and independently recomputes raw aggregates.
"""
import argparse
import bisect
import hashlib
import json
import math
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def close(a, b):
    assert math.isclose(a, b, rel_tol=1e-11, abs_tol=1e-10), (a, b)


def domain_audit(out):
    checked = []
    for path in sorted((out / 'cases').glob('*.json')):
        if path.stem.endswith('_check'):
            continue
        case = read(path)
        cells = case['cells']
        rights = [c['left'] + c['width'] for c in cells]
        assert cells[0]['left'] == -64 * 2048 and rights[-1] == 64 * 2048
        assert all(a == b['left'] for a, b in zip(rights, cells[1:]))
        maxima = [0] * 5
        count = negatives = 0
        for x in range(-64 * 2048, 64 * 2048 + 1):
            c = cells[bisect.bisect_left(rights, x)]
            w, t = c['width'], x - c['left']
            inside = int(0 < t < w)
            a, b, d, e = c['coefficients']
            numerator = a*w**3 + b*t*w*w + d*t*t*w + e*t**3
            denominator = 128*w**3
            y, remainder = divmod(numerator, denominator)
            assert 0 <= remainder < denominator
            if t == 0:
                y, remainder = c['left_value'], 0
            elif t == w:
                y, remainder = c['right_value'], 0
            negatives += int(y < 0)
            values = [t-inside, w-t-inside, y+(1 << 47), remainder, denominator-1-remainder]
            assert c['kind'] == 1 and 0 < w < 1 << 17
            assert all(abs(v) < 1 << 40 for v in c['coefficients'])
            assert all(0 <= v < 1 << bits for v, bits in zip(values, [20,20,48,60,60]))
            maxima = [max(a,b) for a,b in zip(maxima,values)]
            count += 1
        checked.append(dict(case=path.stem, checked_inputs=count,
                            negative_outputs=negatives, maxima=maxima,
                            source_sha256=sha(path)))
    assert len(checked) == 4
    return checked


def trace_audit(path, seconds, peak, gap):
    trace = read(path)
    assert len(trace) >= 2
    assert trace[0][0] == 0
    close(trace[-1][0], seconds)
    assert all(a[0] <= b[0] for a,b in zip(trace,trace[1:]))
    assert max(row[1] for row in trace) == peak
    close(max(b[0]-a[0] for a,b in zip(trace,trace[1:])), gap)
    return len(trace)


def run_audit(out):
    checked = []
    for path in sorted(out.rglob('timing.json')):
        relative = path.relative_to(out).parts
        if not (relative[0] in ['screen','confirmation','memory_confirmation'] or
                (len(relative)>1 and relative[:2] in [('packing','screen'),('packing','confirmation')])):
            continue
        timing = read(path)
        if 'formal_proofs' not in timing or 'batches' not in timing:
            continue
        run = path.parent
        case = read(out / 'cases' / f"{timing['id']}.json")
        public = read(run / 'public.json')
        assert public == case['inputs'], run
        assert len(public) == timing['inputs'] == 10000
        batch = timing['batch_size']
        rows = timing['batches']
        n = (10000 + batch - 1) // batch
        assert len(rows) == timing['formal_proofs'] == n
        assert timing['padded_inputs'] == n*batch-10000
        assert timing['function_rows'] == len(case['cells'])
        bits = timing['digit_bits']
        assert bits in [4,8] and timing['range_lookup_rows'] == 1 << bits
        if timing['range_lookup_rows'] > len(case['cells']):
            assert timing['range_cap_relaxed']
        lanes = timing.get('packing_lanes',1)
        assert 1 <= lanes <= 256
        assert timing['advice_columns'] % lanes == timing['lookup_arguments'] % lanes == 0
        assert (bits,timing['advice_columns']//lanes,timing['lookup_arguments']//lanes) in [
            (4,104,89),(4,68,53),(8,60,45),(8,44,29)]
        assert timing['instance_columns'] == 3*lanes
        physical_rows = (batch+lanes-1)//lanes
        if 'packing_lanes' in timing:
            assert timing['actual_input_rows'] == physical_rows
            assert timing['per_lane_advice_columns'] == timing['advice_columns']//lanes
            assert timing['per_lane_lookup_arguments'] == timing['lookup_arguments']//lanes
            assert timing['coefficient_table_copies'] == timing['range_table_copies'] == 1
            assert timing['fixed_table_columns'] == 12 and timing['selector_count'] == lanes
            assert timing['per_lane_instance_columns'] == 3
            # Public serialization remains in logical input order; verify that the
            # independent lane/row interpretation has exactly one place per input.
            lane_positions = [[] for _ in range(lanes)]
            for logical in range(batch):
                lane_positions[logical % lanes].append(logical)
            assert sum(map(len,lane_positions)) == batch
            assert max(map(len,lane_positions)) == physical_rows
            assert all(index == lane+row*lanes for lane,indices in enumerate(lane_positions)
                       for row,index in enumerate(indices))
        expected_k = (max(physical_rows,len(case['cells']),1 << bits)+64-1).bit_length()
        assert timing['k'] == expected_k
        assert timing['domain_rows'] == 1 << expected_k
        for i,row in enumerate(rows):
            assert row['batch'] == i and row['input_offset'] == i*batch
            real = min(batch,10000-i*batch)
            assert row['real_inputs'] == real and row['padded_inputs'] == batch-real
            assert row['proof_bytes'] == (run/f'batch_{i:05}.proof').stat().st_size
            assert 0 <= row['proof_seconds'] <= row['witness_and_proof_seconds']
            assert row['write_seconds'] >= 0
        assert sum(r['real_inputs'] for r in rows) == 10000
        assert sum(r['proof_bytes'] for r in rows) == timing['total_proof_bytes']
        for field, target in [('proof_seconds','total_prove_seconds'),
                              ('witness_and_proof_seconds','total_witness_and_proof_seconds'),
                              ('write_seconds','total_proof_write_seconds')]:
            close(sum(r[field] for r in rows),timing[target])
        assert timing['formal_wall_seconds'] >= timing['total_witness_and_proof_seconds'] + timing['total_proof_write_seconds']
        close(timing['cold_estimate_excluding_warmup_seconds'],timing['params_load_seconds']+timing['keygen_seconds']+timing['formal_wall_seconds'])
        samples = trace_audit(run/'formal_rss.json',timing['formal_wall_seconds'],timing['peak_rss_bytes'],timing['max_sampling_gap_seconds'])
        assert samples == timing['rss_samples']
        verification = read(run/'independent_verification.json')
        assert verification['passed'] and not verification['loaded_witness']
        assert verification['warmup_verified'] and verification['formal_proofs_checked'] == n
        assert verification['total_proof_bytes'] == timing['total_proof_bytes']
        checks = verification['checks']
        assert len(checks) == n
        for i,check in enumerate(checks):
            assert check['batch'] == i and check['verified'] and check['wrong_output_rejected']
            assert check['proof_bytes'] == rows[i]['proof_bytes']
            if 'packing_lanes' in timing:
                assert check['last_packed_input_output_rejected']
                assert check['last_checked_lane'] == (batch-1) % lanes
        close(sum(r['verify_seconds'] for r in checks),verification['valid_verify_seconds'])
        close(sum(r['negative_check_seconds'] for r in checks),verification['negative_check_seconds'])
        trace_audit(run/'verification_rss.json',verification['entire_verifier_seconds'],verification['peak_rss_bytes'],verification['max_sampling_gap_seconds'])
        checked.append(dict(run=str(run.relative_to(out)),id=timing['id'],digit_bits=bits,
                            packing_lanes=lanes,actual_input_rows=physical_rows,
                            advice=timing['advice_columns'],lookups=timing['lookup_arguments'],
                            batch_size=batch,formal_proofs=n,padding=timing['padded_inputs'],
                            full_prover_wall_seconds=timing['formal_wall_seconds'],
                            proof_and_valid_verify_seconds=timing['formal_wall_seconds']+verification['valid_verify_seconds'],
                            formal_peak_rss_bytes=timing['peak_rss_bytes'],
                            process_lifetime_peak_rss_bytes=timing['process_lifetime_peak_rss_bytes'],
                            proof_bytes=timing['total_proof_bytes']))
    return checked


MEDIAN_KEYS = ['formal_wall_seconds','total_prove_seconds','valid_verify_seconds',
               'prove_plus_valid_verify_seconds','keygen_seconds','params_load_seconds',
               'actual_prover_process_seconds','actual_verifier_process_seconds']
MAX_KEYS = ['peak_rss_bytes','process_lifetime_peak_rss_bytes','verifier_peak_rss_bytes',
            'verifier_lifetime_peak_rss_bytes','max_sampling_gap_seconds']


def combined_audit(out, rows):
    for row in rows:
        directory = out/row['directory']
        assert row == read(directory/'combined_measurement.json')
        timing = read(directory/'timing.json')
        verifier = read(directory/'independent_verification.json')
        for key,value in timing.items():
            assert row[key] == value
        close(row['valid_verify_seconds'],verifier['valid_verify_seconds'])
        close(row['prove_plus_valid_verify_seconds'],timing['formal_wall_seconds']+verifier['valid_verify_seconds'])
        assert row['actual_prover_process_seconds'] >= timing['process_through_rss_write_seconds']
        assert row['actual_verifier_process_seconds'] >= verifier['entire_verifier_seconds']


def aggregate_audit(summary, rows):
    assert rows
    assert summary['repeats'] == len(rows)
    for key in MEDIAN_KEYS:
        close(summary[key],statistics.median(r[key] for r in rows))
    if 'total_witness_and_proof_seconds' in summary:
        close(summary['total_witness_and_proof_seconds'],statistics.median(r['total_witness_and_proof_seconds'] for r in rows))
    for key in MAX_KEYS:
        close(summary[key],max(r[key] for r in rows))
    assert summary['total_proof_bytes'] == rows[0]['total_proof_bytes']
    assert all(r['total_proof_bytes'] == summary['total_proof_bytes'] for r in rows)


def verify_frozen(plan):
    for key in ['hashes','original_hashes','prior_evidence_hashes']:
        for filename,digest in plan.get(key,{}).items():
            assert sha(Path(filename)) == digest, filename


def statistics_audit(out):
    # Recompute displayed statistics independently; do not import reporting code.
    screen,confirmed = read(out/'screen_raw.json'),read(out/'confirmation_raw.json')
    combined_audit(out,screen+confirmed)
    summary = read(out/'summary.json')
    assert summary['passed'] and summary['runs'] == len(screen)+len(confirmed)
    for label,raw in [('screen',screen),('confirmation',confirmed)]:
        for item in summary[label]:
            rows = [r for r in raw if r['config']==item['config'] and r['case']==item['case']]
            aggregate_audit(item,rows)
            baseline = next(x for x in summary[label] if x['case']==item['case'] and x['config']=='original16_all')
            for key in ['formal_wall_seconds','prove_plus_valid_verify_seconds','peak_rss_bytes','process_lifetime_peak_rss_bytes']:
                close(item[key+'_change_percent'],100*(item[key]/baseline[key]-1))
    selection = read(out/'selection_freeze.json')
    assert sha(out/'selection_freeze.json') == (out/'selection_freeze.sha256').read_text().strip()
    assert selection['screen_raw_sha256'] == sha(out/'screen_raw.json')
    ranked = []
    for name in sorted({r['config'] for r in screen}-{'original16_all','bounded16_all'}):
        ratios=[];eligible=True
        for case in ['H_uniform_h0.25','HR_tails_h0.25']:
            a=next(r for r in screen if r['config']==name and r['case']==case)
            b=next(r for r in screen if r['config']=='original16_all' and r['case']==case)
            eligible &= a['peak_rss_bytes']<b['peak_rss_bytes'] and a['process_lifetime_peak_rss_bytes']<b['process_lifetime_peak_rss_bytes']
            ratios.append(a['prove_plus_valid_verify_seconds']/b['prove_plus_valid_verify_seconds'])
        if eligible:ranked.append([math.sqrt(math.prod(ratios)),name])
    ranked.sort()
    assert selection['selected']==ranked[0][1]
    assert [x[1] for x in ranked]==[x[1] for x in selection['eligible_ranked']]
    for a,b in zip(ranked,selection['eligible_ranked']):close(a[0],b[0])
    execution=read(out/'execution_plan.json');verify_frozen(execution)
    assert sha(out/'execution_plan.json')==(out/'execution_plan.sha256').read_text().strip()

    packed=[];stages=[]
    for result_path in sorted((out/'packing/stages').glob('*_result.json')):
        stage=read(result_path);plan=stage['plan'];index=plan['stage_index'];mode=plan['mode']
        plan_path=out/'packing/plans'/f'{index:03}_{mode}.json'
        raw_path=result_path.with_name(f'{index:03}_{mode}_raw.json')
        assert plan==read(plan_path)
        assert stage['plan_sha256']==sha(plan_path)==plan_path.with_suffix('.sha256').read_text().strip()
        assert stage['raw_sha256']==sha(raw_path)
        verify_frozen(plan)
        rows=stage['results'];assert rows==read(raw_path)
        assert len(rows)==plan['total_runs']==len(plan['order'])
        combined_audit(out,rows)
        for actual,expected in zip(rows,plan['order']):
            assert all(actual[k]==v for k,v in expected.items())
            assert actual['rust_source_sha256']==plan['rust_source_sha256']
            assert actual['binary_sha256']==plan['binary_sha256']
        for item in stage['summary']['current']:
            group=[r for r in rows if all(r[k]==item[k] for k in ['mode','bits','lanes','case'])]
            aggregate_audit(item,group)
        for pair in stage['summary']['same_lane_comparison']:
            match=lambda method:next(r for r in stage['summary']['current'] if r['bits']==pair['bits'] and r['lanes']==pair['lanes'] and r['case']==f"{method}_h{pair['interval']}")
            a,b=match('H_uniform'),match('HR_tails')
            for key in ['formal_wall_seconds','prove_plus_valid_verify_seconds','peak_rss_bytes','process_lifetime_peak_rss_bytes']:
                close(pair[key+'_change_percent'],100*(b[key]/a[key]-1))
        packed+=rows
        for best in stage['summary']['best_observed_per_method']:
            available=[r for r in packed if r['mode']==best['mode'] and r['case']==best['case'] and r['rust_source_sha256']==plan['rust_source_sha256'] and r['binary_sha256']==plan['binary_sha256']]
            settings={(r['bits'],r['lanes']) for r in available}
            values=[]
            for bits,lanes in settings:
                group=[r for r in available if r['bits']==bits and r['lanes']==lanes]
                values.append((bits,lanes,statistics.median(r['prove_plus_valid_verify_seconds'] for r in group),max(r['process_lifetime_peak_rss_bytes'] for r in group)))
            fastest=min(x[2] for x in values);smallest=min(x[3] for x in values)
            selected_fast=next(x for x in values if x[:2]==(best['fastest_tested']['bits'],best['fastest_tested']['lanes']))
            selected_small=next(x for x in values if x[:2]==(best['lowest_lifetime_memory_tested']['bits'],best['lowest_lifetime_memory_tested']['lanes']))
            close(selected_fast[2],fastest);close(selected_small[3],smallest)
            close(best['fastest_tested']['prove_plus_valid_verify_seconds'],fastest)
            close(best['lowest_lifetime_memory_tested']['process_lifetime_peak_rss_bytes'],smallest)
        preflights=read(out/'packing/stages'/f'{index:03}_{mode}_preflights.json')
        for ref in preflights:
            evidence_path=out/ref['directory']/'preflight_evidence.json'
            assert ref['evidence_sha256']==sha(evidence_path)
            evidence=read(evidence_path);assert evidence['passed']
            for filename,digest in evidence['artifacts'].items():assert sha(Path(filename))==digest
        stages.append(dict(index=index,mode=mode,runs=len(rows),source_sha256=plan['rust_source_sha256']))

    memory_count=0
    if (out/'memory_summary.json').exists():
        memory=read(out/'memory_summary.json');raw=read(out/'memory_confirmation_raw.json')
        memory_count=len(raw);assert memory_count==memory['runs']==24
        combined_audit(out,raw)
        plan=read(out/'memory_tradeoff_plan.json');verify_frozen(plan)
        assert sha(out/'memory_tradeoff_plan.json')==(out/'memory_tradeoff_plan.sha256').read_text().strip()==memory['plan_sha256']
        assert sha(out/'memory_confirmation_raw.json')==memory['raw_sha256']
        for actual,expected in zip(raw,plan['order']):assert all(actual[k]==v for k,v in expected.items())
        for filename,digest in memory['original_reports_unchanged'].items():assert sha(Path(filename))==digest
        for item in memory['summary']:
            group=[r for r in raw if r['case']==item['case'] and r['config']==item['config']]
            aggregate_audit(item,group)
        for item in memory['paired']:
            for pair in item['pairs']:
                a=next(r for r in raw if r['case']==item['case'] and r['round']==pair['round'] and r['config']=='bounded256_all')
                b=next(r for r in raw if r['case']==item['case'] and r['round']==pair['round'] and r['config']=='bounded256_b960')
                for key,value in pair.items():
                    if key.endswith('_change_percent'):
                        metric=key[:-len('_change_percent')]
                        close(value,100*(b[metric]/a[metric]-1))
            for key,value in item.items():
                if key.endswith('_median_paired_change_percent'):
                    metric=key[:-len('_median_paired_change_percent')]
                    close(value,statistics.median(p[metric+'_change_percent'] for p in item['pairs']))
                elif key.endswith('_lower_rounds'):
                    metric=key[:-len('_lower_rounds')]
                    assert value==sum(p[metric+'_change_percent']<0 for p in item['pairs'])
        amendment=out/'memory_resume_amendment'
        if amendment.exists():
            resume=read(amendment/'resume_plan.json');verify_frozen(resume)
            assert sha(amendment/'resume_plan.json')==(amendment/'resume_plan.sha256').read_text().strip()
            completion=read(amendment/'completion_evidence.json')
            assert completion['passed'] and completion['recovered_runs']==3 and completion['new_runs']==21
            assert completion['total_runs']==len(raw)==24
            assert completion['raw_sha256']==sha(out/'memory_confirmation_raw.json')
            assert completion['original_reports_unchanged'] and completion['old_source_and_plan_unchanged']
            archived=read(amendment/'before_resume/memory_confirmation_raw.json')
            assert raw[:2]==archived
            assert raw[2]==read(amendment/'before_resume/third_run/combined_measurement.json')
            assert resume['recovered_order']+resume['remaining_order']==plan['order']
            assert resume['interruption']['failure_difference']!=0
            assert abs(resume['interruption']['failure_difference'])<1e-12
            for check in completion['checks']:
                assert check['passed']
                assert math.isclose(check['summed_batch_seconds'],check['recorded_total_seconds'],rel_tol=1e-12,abs_tol=1e-12)
    return dict(passed=True,original_runs=len(screen)+len(confirmed),packing_runs=len(packed),packing_stages=stages,memory_runs=memory_count)


def correctness_audit(out):
    paths=sorted((out/'correctness').glob('*/verification.json'))+sorted((out/'packing/correctness').glob('*/verification.json'))
    checks=[]
    for path in paths:
        record=read(path);receipt=read(path.parent/'independent_verification.json')
        assert record['passed'] and receipt['passed'] and not receipt['loaded_witness']
        assert record['wrong_public_rejected'] and record['corrupt_proof_rejected'] and record['changed_table_key_rejected']
        assert len(record['witness_tampering_rejected'])==16
        assert (path.parent/'joint.proof').stat().st_size==record['proof_bytes']
        expected=read(out/'cases'/f"{record['id']}_check.json")
        assert read(path.parent/'public.json')==expected['inputs']
        assert receipt['public_operations']==record['operations']==len(expected['inputs'])
        assert record['boundary_operations_checked']==len(expected['boundary_inputs'])
        if 'packing_lanes' in record:
            assert record['actual_proof_active_lanes']==min(record['packing_lanes'],record['operations'])
            assert len(record['lane_checks'])==record['actual_proof_active_lanes']
            assert record['ragged_count']==2*record['packing_lanes']+1
            assert record['ragged_lane_binding_passed'] and record['every_active_lane_wrong_public_proof_rejected']
        checks.append(dict(directory=str(path.parent.relative_to(out)),passed=True,proof_bytes=record['proof_bytes']))
    assert len(checks)==21
    return checks


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('output',type=Path)
    parser.add_argument('--report',type=Path,required=True)
    args = parser.parse_args()
    out = args.output.resolve()
    protocol = read(out/'protocol.json')
    assert sha(out/'protocol.json') == (out/'protocol.sha256').read_text().strip()
    for name, digest in protocol['original_hashes'].items():
        assert sha(ROOT/name) == digest, name
    domains = domain_audit(out)
    runs = run_audit(out)
    assert runs, 'No completed stream runs found'
    summaries = statistics_audit(out)
    assert len(runs) == summaries['original_runs']+summaries['packing_runs']+summaries['memory_runs']
    correctness=correctness_audit(out)
    sources = [ROOT/'scripts/gelu_proof_bench/src/bin'/name for name in [
        'large_input_table_bench.rs','stream_batch_table_bench.rs','stream_bounded_table_bench.rs',
        'packed_bounded_table_bench.rs']]
    result = dict(passed=True,reviewer='cost_audit',script_sha256=sha(Path(__file__)),
                  reviewed_source_sha256={str(p.relative_to(ROOT)):sha(p) for p in sources},
                  bounded_group_bits_by_radix={'4':[20,20,48,60,60],'8':[24,24,48,64,64]},
                  original_sources_unchanged=True,protocol_hash_valid=True,
                  domains=domains,total_domain_inputs=sum(x['checked_inputs'] for x in domains),
                  summary_statistics=summaries,
                  correctness_checks=correctness,correctness_proofs=len(correctness),
                  warmup_proofs=len(runs),
                  runs=runs,total_formal_proofs=sum(x['formal_proofs'] for x in runs),
                  limitations='Independent raw-statistic and integer-domain audit. Does not run proof verification itself; checks saved independent-verifier receipts and all saved proof file lengths. Cold estimate is not a measured unwarmed workload. Process lifetime RSS and formal sampled RSS have different scopes.')
    assert not args.report.exists(), 'refusing to overwrite audit'
    args.report.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(passed=True,runs=len(runs),proofs=result['total_formal_proofs'],domain_inputs=result['total_domain_inputs'])))


if __name__ == '__main__':
    main()
