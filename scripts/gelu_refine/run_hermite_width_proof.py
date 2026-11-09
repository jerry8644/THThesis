"""Run six frozen permutations of corrected uniform cubic Hermite widths."""
import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[2]
REFERENCE = ROOT / 'output/gelu-hermite-remez-proof-benchmark-2026-11-02'


def now():
    return datetime.now(ZoneInfo('Asia/Taipei')).isoformat()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def command_text(args):
    result = subprocess.run(args, capture_output=True, text=True, check=False)
    return dict(command=args, returncode=result.returncode,
                stdout=result.stdout.strip(), stderr=result.stderr.strip())


def observe(label):
    cpu = command_text(['ps', '-A', '-o', '%cpu='])
    try:
        summed = sum(float(x) for x in cpu['stdout'].split())
    except ValueError:
        summed = None
    return dict(timestamp=now(), label=label, load_average=list(os.getloadavg()),
                sum_process_cpu_percent=summed,
                cpu_note='ps moving-average snapshot; not exclusive CPU use or a per-proof attribution',
                swap=command_text(['sysctl', 'vm.swapusage']),
                virtual_memory=command_text(['vm_stat']))


def main(out):
    plan = json.loads((out / 'plan.json').read_text())
    preparation = json.loads((out / 'preparation_validation.json').read_text())
    assert preparation['all_passed']
    assert sha(out / 'plan.json') == (out / 'plan.sha256').read_text().strip()
    inputs_frozen = json.loads((out / 'input_freeze.json').read_text())
    for name, digest in inputs_frozen.items():
        assert sha(out / name) == digest, name
    cases = {name: json.loads((out / f'{name}.json').read_text()) for name in ['H05', 'H025', 'H0125']}
    assert all(case['inputs'] == cases['H05']['inputs'] for case in cases.values())
    assert len(cases['H05']['inputs']) == 16384
    assert [case['cells'] for case in cases.values()] == [12, 24, 48]
    assert not (out / 'runs').exists(), 'Use a new output directory; existing runs are never overwritten.'
    assert not (out / 'execution_freeze.json').exists()
    package = ROOT / 'scripts/gelu_proof_bench'
    binary = package / 'target/release/hermite_width_bench'
    assert binary.is_file()
    review = json.loads((out / 'review.json').read_text())
    assert review['ready_for_measurement'] and not review['blocking_issues_remaining']
    assert sha(package / 'src/bin/hermite_width_bench.rs') == review['rust_source_sha256']
    assert sha(binary) == review['binary_sha256']
    snapshot = out / 'execution_source/gelu_proof_bench'
    snapshot.mkdir(parents=True)
    shutil.copytree(package / 'src', snapshot / 'src')
    for name in ['Cargo.toml', 'Cargo.lock']:
        shutil.copy2(package / name, snapshot / name)
    shutil.copy2(__file__, out / 'execution_source' / Path(__file__).name)
    params = out / 'params'
    params.mkdir(exist_ok=True)
    original_params = REFERENCE / 'params/k15.bin'
    params_file = params / 'k15.bin'
    if params_file.exists():
        assert sha(params_file) == sha(original_params)
    else:
        shutil.copy2(original_params, params_file)
    orders = [['H05','H025','H0125'], ['H025','H0125','H05'], ['H0125','H05','H025'],
              ['H05','H0125','H025'], ['H0125','H025','H05'], ['H025','H05','H0125']]
    order = [dict(round=i, order=ids) for i, ids in enumerate(orders, 1)]
    assert order == plan['rounds']
    freeze = dict(
        created_at=now(), primary_metrics=['proving_seconds', 'peak_proving_resident_bytes'],
        case_hashes={name: sha(out / f'{name}.json') for name in cases},
        plan_sha256=sha(out / 'plan.json'), input_freeze_sha256=sha(out / 'input_freeze.json'),
        binary_sha256=sha(binary), binary=str(binary),
        independent_review_sha256=sha(out / 'review.json'),
        source_files={str(p.relative_to(out)): sha(p) for p in sorted((out / 'execution_source').rglob('*')) if p.is_file()},
        shared_params_sha256=sha(params_file), original_params=str(original_params),
        original_benchmark_main_sha256=sha(package / 'src/main.rs'),
        original_pair_binary_source_sha256=sha(package / 'src/bin/phi_pair_bench.rs'),
        original_phi18_binary_source_sha256=sha(package / 'src/bin/phi18_bench.rs'),
        original_phi192_binary_source_sha256=sha(package / 'src/bin/phi192_bench.rs'),
        platform=platform.platform(), machine=platform.machine(),
        cpu=command_text(['sysctl', '-n', 'machdep.cpu.brand_string'])['stdout'],
        system_memory_bytes=int(command_text(['sysctl', '-n', 'hw.memsize'])['stdout']),
        rustc=command_text(['rustc', '--version'])['stdout'],
        cargo=command_text(['cargo', '--version'])['stdout'], threads=4,
        schedule=order, fresh_processes=18, warmups_per_process=1,
        measured_repeats_per_process=1, measured_repeats_per_case=6,
        total_proofs_expected=36, measured_proofs_expected=18,
        time='create_proof through transcript.finalize; no setup, keygen, writes or verification',
        memory='absolute process RSS in same window, target sample period 5ms; includes keys, parameters, input and retained allocations; sampled not guaranteed instantaneous peak',
        statistics='median of six measured proving times; maximum of six measured process RSS peaks; also preserve every pair and min/max/median RSS',
        isolation='our benchmark processes run sequentially; no claim to exclusive machine ownership',
        protocol_note='All six permutations of three corrected Hermite widths fixed before timing; each fresh process warms once and measures once. Same cubic structure, columns, inputs and precision; only widths, grid coefficients and range table contents differ.')
    save(out / 'execution_freeze.json', freeze)
    (out / 'execution_freeze.sha256').write_text(sha(out / 'execution_freeze.json') + '\n')
    (out / 'runs').mkdir()
    env = {**os.environ, 'RAYON_NUM_THREADS': '4'}
    env.pop('GELU_CHECKS_ONLY', None)
    records = []
    observations = out / 'host_observations.jsonl'
    for pair in order:
        round_dir = out / 'runs' / f"round_{pair['round']:02}"
        round_dir.mkdir()
        for position, name in enumerate(pair['order'], 1):
            assert sha(binary) == freeze['binary_sha256'], 'Binary changed during measurement.'
            assert sha(out / f'{name}.json') == freeze['case_hashes'][name]
            assert sha(params_file) == freeze['shared_params_sha256']
            with observations.open('a') as stream:
                stream.write(json.dumps(observe(f"before_round_{pair['round']}_{name}")) + '\n')
            args = [str(binary), str(out / f'{name}.json'), str(round_dir / name), str(params), '1']
            print(f"START round {pair['round']} position {position}: {name}", flush=True)
            started = now()
            with (round_dir / f'{name}.log').open('w') as log:
                proc = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                        text=True, env=env)
                for line in proc.stdout:
                    print(line, end='', flush=True)
                    log.write(line)
                    log.flush()
                code = proc.wait()
            with observations.open('a') as stream:
                stream.write(json.dumps(observe(f"after_round_{pair['round']}_{name}")) + '\n')
            if code:
                save(out / 'run_failure.json', dict(round=pair['round'], id=name, exit_code=code,
                     log=str(round_dir / f'{name}.log'), timestamp=now()))
                raise SystemExit(code)
            result = json.loads((round_dir / name / 'results.json').read_text())
            assert result['operations'] == 16384 and result['k'] == 15 and result['threads'] == '4'
            assert result['checks']['passed']
            assert len(result['trials']) == 2 and result['trials'][0]['warmup'] and not result['trials'][1]['warmup']
            assert all(trial['verified'] for trial in result['trials'])
            records.append(dict(round=pair['round'], position=position, id=name, started_at=started,
                                ended_at=now(), result=str((round_dir / name / 'results.json').relative_to(out)),
                                result_sha256=sha(round_dir / name / 'results.json')))
            save(out / 'run_progress.json', dict(completed_processes=len(records), expected=18, records=records))
    assert sha(package / 'src/main.rs') == freeze['original_benchmark_main_sha256']
    assert sha(package / 'src/bin/phi_pair_bench.rs') == freeze['original_pair_binary_source_sha256']
    assert sha(package / 'src/bin/phi18_bench.rs') == freeze['original_phi18_binary_source_sha256']
    assert sha(package / 'src/bin/phi192_bench.rs') == freeze['original_phi192_binary_source_sha256']
    for name, digest in inputs_frozen.items():
        assert sha(out / name) == digest
    save(out / 'run_complete.json', dict(all_cases_completed=True, completed_at=now(),
         fresh_processes=len(records), total_proofs=36, measured_proofs=18,
         original_main_unchanged=True, records=records))
    print('COMPLETE: 36 verified proofs; 18 measured, six per case.', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    main(parser.parse_args().output.resolve())
