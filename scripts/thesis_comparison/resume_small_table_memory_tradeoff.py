"""Resume the interrupted additive memory study without rerunning completed work.

Only the reporting validator's floating-point time-sum comparison changes:
math.isclose(rel_tol=1e-12, abs_tol=1e-12), instead of exact equality.
Original source, plans, measurements, proof code and binaries are immutable.

Prepare first; run only after the coordinator confirms the interrupted process
has exited and no other benchmark is running.
"""
import argparse
import math
from pathlib import Path
import shutil
import time

import confirm_small_table_memory_tradeoff as old

base=old.base
OUT=old.OUT
SOURCE=Path(__file__).resolve()
AMEND=OUT/'memory_resume_amendment'
PLAN=AMEND/'resume_plan.json'
PLAN_SHA=AMEND/'resume_plan.sha256'
RAW=OUT/'memory_confirmation_raw.json'


def target_for(row):
    return OUT/'memory_confirmation'/f"r{row['round']}_{row['config']}_{row['case']}"


def validate_measurement(result):
    # All original checks preserved; only the final time comparison is tolerant.
    target=OUT/result['directory']
    old.check_trace(target/'formal_rss.json',result['peak_rss_bytes'],result['max_sampling_gap_seconds'])
    verifier=base.read(target/'independent_verification.json')
    old.check_trace(target/'verification_rss.json',verifier['peak_rss_bytes'],verifier['max_sampling_gap_seconds'])
    assert result['formal_proofs']==(1 if result['config']=='bounded256_all' else 11)
    assert result['padded_inputs']==(0 if result['config']=='bounded256_all' else 560)
    assert all(r['verified'] and r['wrong_output_rejected'] for r in verifier['checks'])
    assert sum(r['proof_bytes'] for r in result['batches'])==result['total_proof_bytes']
    summed=sum(r['proof_seconds'] for r in result['batches'])
    assert math.isclose(summed,result['total_prove_seconds'],rel_tol=1e-12,abs_tol=1e-12)
    return dict(case=result['case'],config=result['config'],round=result['round'],
                summed_batch_seconds=summed,recorded_total_seconds=result['total_prove_seconds'],
                difference=summed-result['total_prove_seconds'],rel_tol=1e-12,abs_tol=1e-12,passed=True)


def validate_existing(row):
    target=target_for(row)
    result=base.read(target/'combined_measurement.json')
    assert all(result[k]==row[k] for k in ['round','case','config'])
    assert result['stage']=='memory_confirmation'
    assert OUT/result['directory']==target
    timing=base.read(target/'timing.json')
    receipt=base.read(target/'independent_verification.json')
    assert all(result[k]==value for k,value in timing.items())
    assert base.read(target/'public.json')==base.read(OUT/'cases'/f"{row['case']}.json")['inputs']
    assert result['inputs']==10000
    assert sum(b['real_inputs'] for b in timing['batches'])==10000
    assert receipt['passed'] and receipt['warmup_verified'] and not receipt['loaded_witness']
    assert receipt['formal_proofs_checked']==timing['formal_proofs']
    assert receipt['total_proof_bytes']==timing['total_proof_bytes']
    assert result['valid_verify_seconds']==receipt['valid_verify_seconds']
    assert result['verifier_peak_rss_bytes']==receipt['peak_rss_bytes']
    assert result['verifier_lifetime_peak_rss_bytes']==receipt['process_lifetime_peak_rss_bytes']
    assert result['prove_plus_valid_verify_seconds']==timing['formal_wall_seconds']+receipt['valid_verify_seconds']
    assert len(receipt['checks'])==timing['formal_proofs']
    for i,(batch,check) in enumerate(zip(timing['batches'],receipt['checks'])):
        assert batch['batch']==check['batch']==i
        assert batch['input_offset']==i*timing['batch_size']
        assert batch['real_inputs']==min(timing['batch_size'],10000-batch['input_offset'])
        assert check['verified'] and check['wrong_output_rejected']
        assert (target/f'batch_{i:05}.proof').stat().st_size==batch['proof_bytes']==check['proof_bytes']
    assert (target/'warmup.proof').stat().st_size>0
    return result,validate_measurement(result)


def prepare(exit_code):
    assert exit_code==1, 'This amendment applies to the coordinator-observed exit code 1'
    original,_=old.load_and_verify_plan()
    assert not AMEND.exists(), 'refusing to replace resume amendment'
    raw=base.read(RAW)
    assert len(raw)==2
    rows=original['order']
    status=base.read(OUT/'status.json')
    assert status['state']=='running' and status['stage']=='memory_confirmation'
    assert all(status[k]==rows[2][k] for k in ['round','case','config'])
    known=[];checks=[]
    for index,row in enumerate(rows[:3]):
        result,check=validate_existing(row)
        if index<2: assert raw[index]==result
        known.append(result);checks.append(check)
    assert all(not target_for(row).exists() for row in rows[3:])
    assert not (OUT/'memory_summary.json').exists() and not (OUT/'MEMORY_TRADEOFF.md').exists()
    AMEND.mkdir()
    archive=AMEND/'before_resume';archive.mkdir()
    originals=[RAW,old.SOURCE,old.PLAN,old.PLAN_SHA,OUT/'status.json',OUT/'memory_start_evidence.json']
    for path in originals:
        shutil.copyfile(path,archive/path.name)
    third=target_for(rows[2]);third_archive=archive/'third_run';third_archive.mkdir()
    for name in ['combined_measurement.json','timing.json','independent_verification.json']:
        shutil.copyfile(third/name,third_archive/name)
    original_file_hashes={str(p):base.sha(p) for row in rows[:3] for p in target_for(row).rglob('*') if p.is_file()}
    original_file_hashes.update({str(old.SOURCE):base.sha(old.SOURCE),str(old.PLAN):base.sha(old.PLAN)})
    base.save(archive/'completed_artifact_hashes.json',original_file_hashes)
    base.save(archive/'validator_reconciliation.json',checks)
    archive_hashes={str(p):base.sha(p) for p in archive.rglob('*') if p.is_file()}
    plan=dict(created_unix=time.time(),reason='The third completed measurement was rejected by exact floating-point equality in report validation, not by a proof failure.',
              observed_original_exit_code=exit_code,coordinator_confirmed_process_stopped=True,
              interruption=dict(status=status,raw_rows=2,completed_measured_runs=3,
                                failure_summed_seconds=checks[2]['summed_batch_seconds'],
                                failure_recorded_seconds=checks[2]['recorded_total_seconds'],
                                failure_difference=checks[2]['difference']),
              correction='Only replace exact equality for sum(batch.proof_seconds) versus total_prove_seconds with math.isclose(rel_tol=1e-12, abs_tol=1e-12). Other validation checks retained and existing public/proof receipt metadata additionally cross-checked. Do not change measured times.',
              scientific_scope='No change to candidate selection, original order, circuits, Rust source, binaries, input/coefficients, precision, timing or memory scope. No completed work rerun or excluded.',
              original_plan_sha256=base.sha(old.PLAN),original_source_sha256=base.sha(old.SOURCE),
              original_raw_sha256=base.sha(RAW),interrupted_status_sha256=base.sha(OUT/'status.json'),
              recovered_order=rows[:3],remaining_order=rows[3:],total_runs=24,recovered_runs=3,remaining_runs=21,
              hashes={str(SOURCE):base.sha(SOURCE),**original_file_hashes,**archive_hashes},
              original_report_hashes=base.read(OUT/'memory_start_evidence.json')['original_reports'])
    base.save(PLAN,plan);PLAN_SHA.write_text(base.sha(PLAN)+'\n')
    print(f'Resume plan frozen, no benchmark started: {PLAN}',flush=True)


def verify_plan():
    assert base.sha(PLAN)==PLAN_SHA.read_text().strip()
    resume=base.read(PLAN)
    base.assert_frozen(resume)
    original,execution=old.load_and_verify_plan()
    assert resume['original_plan_sha256']==base.sha(old.PLAN)
    assert resume['recovered_order']+resume['remaining_order']==original['order']
    assert all(base.sha(Path(p))==digest for p,digest in resume['original_report_hashes'].items())
    return resume,original,execution


def run(confirm_stopped):
    assert confirm_stopped, 'Pass --confirm-interrupted-process-stopped only after the coordinator has observed process exit'
    resume,original,execution=verify_plan()
    assert base.sha(OUT/'status.json')==resume['interrupted_status_sha256'], 'Status changed since interruption; inspect before resuming'
    assert base.sha(RAW)==resume['original_raw_sha256'], 'Raw results changed since interruption'
    for status_path in [OUT/'packing/status.json',OUT/'memory_status.json']:
        if status_path.exists(): assert base.read(status_path).get('state')!='running',status_path
    assert not (OUT/'packing/measurement.lock').exists(), 'Another packing process owns the measurement lock'
    assert all(not target_for(row).exists() for row in resume['remaining_order'])
    assert not (OUT/'memory_summary.json').exists() and not (OUT/'MEMORY_TRADEOFF.md').exists()
    results=[];checks=[]
    for row in resume['recovered_order']:
        result,check=validate_existing(row);results.append(result);checks.append(check)
    base.save(AMEND/'recovery_evidence.json',dict(recovered_runs=3,no_remeasure=True,checks=checks,
                all_saved_artifact_hashes_verified=True,started_unix=time.time(),resume_plan_sha256=base.sha(PLAN)))
    base.save(RAW,results)
    for row in resume['remaining_order']:
        verify_plan()
        result=base.measure('memory_confirmation',row['config'],row['case'],execution,row['round'])
        checks.append(validate_measurement(result));results.append(result)
        base.save(RAW,results)
    verify_plan()
    old.summary_and_report(results,resume['original_report_hashes'])
    base.save(AMEND/'completion_evidence.json',dict(passed=True,recovered_runs=3,new_runs=21,total_runs=24,
                resume_plan_sha256=base.sha(PLAN),raw_sha256=base.sha(RAW),checks=checks,
                original_reports_unchanged=True,old_source_and_plan_unchanged=True,completed_unix=time.time()))
    # Keep the reporting-only amendment visible beside the original generated report.
    with (OUT/'MEMORY_TRADEOFF.md').open('a') as f:
        f.write('\n追加紀錄：第三次量測已完成且證明全部通過，但時間加總的浮點尾數差造成報告檢查中斷。原程式與計畫保留；只將時間加總一致性檢查改為相對／絕對1e-12容差。前三次結果沿用、不重跑，按原順序完成其餘21次。修訂與原始證據在memory_resume_amendment。\n')
    base.save(OUT/'memory_status.json',dict(state='measurement_complete',runs=24,resumed=True,updated_unix=time.time()))
    base.save(OUT/'status.json',dict(state='measurement_complete',stage='memory_confirmation_complete',
               original_runs=base.read(OUT/'summary.json')['runs'],additional_runs=24,resumed_after_validator_roundoff=True))
    print(f'Resumed memory confirmation complete: {OUT/"MEMORY_TRADEOFF.md"}',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare',action='store_true')
    parser.add_argument('--interrupted-exit-code',type=int,default=1)
    parser.add_argument('--confirm-interrupted-process-stopped',action='store_true')
    args=parser.parse_args()
    prepare(args.interrupted_exit_code) if args.prepare else run(args.confirm_interrupted_process_stopped)
