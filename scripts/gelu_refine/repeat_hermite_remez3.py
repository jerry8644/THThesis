"""Freeze, run, and audit 20 order-balanced repetitions of four existing pairs."""
import csv
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / 'output/gelu-hermite-remez-table-sized-2026-11-04'
PAIRS = [(6, 'H6', 'H6R3'), (3, 'H3', 'H3R3'), (2, 'H2', 'H2R3'), (1, 'H1', 'HR3')]


def read(path):
    return json.loads(path.read_text())


def save(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def now():
    return datetime.now(ZoneInfo('Asia/Taipei')).isoformat()


def write_csv(path, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def prepare(out):
    out.mkdir()
    for directory in ['source', 'inputs', 'params', 'runs', 'logs']:
        (out / directory).mkdir()
    archived_plan = read(SOURCE / 'plan.json')
    executable = ROOT / 'scripts/gelu_proof_bench/target/release/gelu_remez_table_sized'
    assert sha(executable) == archived_plan['binary_sha256']
    shutil.copy2(executable, out / 'source/gelu_remez_table_sized')
    shutil.copy2(__file__, out / 'source/repeat_hermite_remez3.py')
    shutil.copy2(SOURCE / 'source/src/main.rs', out / 'source/main.rs')
    for name in ['Cargo.toml', 'Cargo.lock']:
        shutil.copy2(SOURCE / 'source' / name, out / 'source' / name)
    shutil.copy2(SOURCE / 'params/k4.bin', out / 'params/k4.bin')
    sources = {}
    shared_inputs = None
    for _, first, second in PAIRS:
        for name in [first, second]:
            original = SOURCE / 'inputs' / (name + '.json')
            sources[str(original)] = sha(original)
            shutil.copy2(original, out / 'inputs' / original.name)
            case = read(original)
            assert case['degree'] == 3 and len(case['inputs']) == 2
            shared_inputs = case['inputs'] if shared_inputs is None else shared_inputs
            assert case['inputs'] == shared_inputs
            assert read(SOURCE / 'checks' / name / 'constraint_checks.json')['passed']
    schedule = []
    for round_number in range(1, 21):
        # Rotate interval positions independently of the alternating method order.
        shift = (round_number - 1) % 4
        interval_order = PAIRS[shift:] + PAIRS[:shift]
        for width, first, second in interval_order:
            order = [first, second] if round_number % 2 else [second, first]
            schedule.append(dict(round=round_number, interval=width, order=order,
                                 method_order='H-first' if round_number % 2 else 'R-first'))
    save(out / 'plan.json', dict(created_at=now(), source=str(SOURCE), sources=sources,
        schedule=schedule, inputs=shared_inputs, operations_per_proof=2,
        warmups_per_process=1, formal_trials_per_process=3, rounds_per_pair=20,
        fresh_process_each_method=True, threads=4, scope=[-4, 2],
        time='median of three formal trials per process, then paired R/H changes per round',
        memory='largest absolute sampled process RSS of three formal trials, then paired changes per round',
        summary='median of 20 process summaries for each method; also preserve highest RSS over all rounds',
        directional_rule='At least 18/20 rounds in the same direction, including at least 8/10 in each order. Descriptive repeatability rule, not a significance test.',
        timing_scope='create_proof through finalize, excluding preparation/keygen/verification/file output',
        stop_rule='Complete all 20 rounds for all four pairs; keep every measured trial',
        expected_proofs=640, expected_formal_proofs=480))
    paths = [out / 'plan.json', *sorted((out / 'source').iterdir()),
             *sorted((out / 'inputs').iterdir()), out / 'params/k4.bin']
    save(out / 'input_freeze.json', {str(p.relative_to(out)): sha(p) for p in paths})


def validate_freeze(out):
    for path, fingerprint in read(out / 'input_freeze.json').items():
        assert sha(out / path) == fingerprint, path
    plan = read(out / 'plan.json')
    for path, fingerprint in plan['sources'].items():
        assert sha(Path(path)) == fingerprint, path
    return plan


def measure(out):
    plan = validate_freeze(out)
    environment = {**os.environ, 'RAYON_NUM_THREADS': '4'}
    environment.pop('GELU_CHECKS_ONLY', None)
    for pair in plan['schedule']:
        for name in pair['order']:
            label = f"round_{pair['round']:02}_{name}"
            destination = out / 'runs' / label
            assert not destination.exists()
            observation = dict(start=now(), load_before=os.getloadavg())
            args = [out / 'source/gelu_remez_table_sized', out / 'inputs' / (name+'.json'),
                    destination, out / 'params', '3']
            with (out / 'logs' / (label+'.log')).open('w') as log:
                subprocess.run(args, env=environment, stdout=log, stderr=subprocess.STDOUT, check=True)
            observation.update(end=now(), load_after=os.getloadavg())
            save(destination / 'host_observation.json', observation)
            result = read(destination / 'results.json')
            assert len(result['trials']) == 4 and all(t['verified'] for t in result['trials'])
        print(f"Round {pair['round']:02} interval={pair['interval']} {pair['method_order']} verified", flush=True)
    save(out / 'run_complete.json', dict(completed_at=now(), all_completed=True))


def stable_direction(values, orders):
    for sign, label in [(-1, 'Remez較低'), (1, 'Remez較高')]:
        total = sum(sign * value > 0 for value in values)
        counts = [sum(sign * value > 0 for value, order in zip(values, orders) if order == target)
                  for target in ['H-first', 'R-first']]
        if total >= 18 and min(counts) >= 8:
            return label
    return '未達穩定方向門檻'


def report(out):
    plan = validate_freeze(out)
    assert read(out / 'run_complete.json')['all_completed']
    paired, trials, max_gap = [], [], 0.
    structures = {}
    for pair in plan['schedule']:
        methods = {}
        for name in pair['order']:
            label = f"round_{pair['round']:02}_{name}"
            folder = out / 'runs' / label
            result = read(folder / 'results.json')
            assert result['degree'] == 3 and result['domain_rows'] == 16 and result['operations'] == 2
            assert result['threads'] == '4' and result['proof_tamper_and_wrong_public_output_rejected']
            structure = {key: result[key] for key in ['cells', 'k', 'advice_columns', 'constraint_degree', 'table_rows']}
            if pair['interval'] in structures:
                assert structure == structures[pair['interval']]
            structures[pair['interval']] = structure
            assert len(result['trials']) == 4
            for index, trial in enumerate(result['trials']):
                assert trial == read(folder / f'trial_{index}.json')
                assert trial['verified'] and trial['warmup'] == (index == 0)
                assert (folder / f'trial_{index}.proof').stat().st_size == trial['proof_bytes']
                trace = read(folder / f'trial_{index}_memory.json')
                assert trace[0]['seconds'] == 0 and trace[-1]['seconds'] == trial['proving_seconds']
                assert max(row['resident_bytes'] for row in trace) == trial['peak_proving_resident_bytes']
                gaps = [b['seconds']-a['seconds'] for a,b in zip(trace,trace[1:])]
                assert min(gaps) >= 0
                max_gap = max(max_gap, max(gaps))
                trials.append(dict(round=pair['round'], interval=pair['interval'], id=name,
                                   method_order=pair['method_order'], **trial))
            measured = result['trials'][1:]
            key = 'r' if 'R' in name else 'h'
            methods[key+'_ms'] = 1000*statistics.median(t['proving_seconds'] for t in measured)
            methods[key+'_mib'] = max(t['peak_proving_resident_bytes'] for t in measured)/2**20
        paired.append(dict(round=pair['round'], interval=pair['interval'], order=pair['method_order'],
            time_change_percent=100*(methods['r_ms']/methods['h_ms']-1),
            memory_change_percent=100*(methods['r_mib']/methods['h_mib']-1), **methods))
    assert len(paired) == 80 and len(trials) == 640
    summary = []
    for width, _, _ in PAIRS:
        rows = sorted((r for r in paired if r['interval'] == width), key=lambda r:r['round'])
        assert [r['round'] for r in rows] == list(range(1,21))
        orders = [r['order'] for r in rows]
        item = dict(interval=width, rounds=20, **structures[width])
        for key in ['h_ms', 'r_ms', 'h_mib', 'r_mib']:
            item[key] = statistics.median(r[key] for r in rows)
            item[key+'_min'] = min(r[key] for r in rows)
            item[key+'_max'] = max(r[key] for r in rows)
        for metric in ['time', 'memory']:
            values = [r[metric+'_change_percent'] for r in rows]
            item[metric+'_change_percent'] = statistics.median(values)
            item[metric+'_r_lower'] = sum(v<0 for v in values)
            item[metric+'_ties'] = sum(v==0 for v in values)
            item[metric+'_change_min'] = min(values)
            item[metric+'_change_max'] = max(values)
            item[metric+'_direction'] = stable_direction(values, orders)
            for order in ['H-first', 'R-first']:
                subset = [v for v,o in zip(values,orders) if o==order]
                assert len(subset)==10
                item[metric+'_'+order+'_change'] = statistics.median(subset)
                item[metric+'_'+order+'_r_lower'] = sum(v<0 for v in subset)
        summary.append(item)
    write_csv(out/'paired_rounds.csv',paired)
    write_csv(out/'raw_trials.csv',trials)
    write_csv(out/'comparison.csv',summary)
    save(out/'summary.json',dict(rows=summary,max_sample_gap_seconds=max_gap,verified_proofs=640,
         formal_proofs=480,all_checks_passed=True,rule=plan['directional_rule']))
    lines=['# Hermite only 與三次 Remez 交替順序重測','',
      '範圍 [-4,2]，每份 proof 共用原本兩筆真實 GPT-2 輸入。四種 interval 各20輪，奇數輪H先、偶數輪R先，各10輪。每輪輪替interval位置，每種方法用全新程序，暖機1次後量3次。4 threads，電路皆16列，沿用上一輪同一份編譯程式。','',
      '每輪時間取三次中位數，記憶體取三次最高抽樣程序RSS。下表方法欄再取20輪中位數。變化欄先逐輪算100×(R/H−1)，再取20輪中位數。負值表示Remez較少。','',
      '| interval | H時間 ms | R時間 ms | 配對時間變化 | R較快輪數 | H記憶體 MiB | R記憶體 MiB | 配對記憶體變化 | R記憶體較低輪數 |',
      '|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in summary:
        lines.append(f"| {r['interval']} | {r['h_ms']:.3f} | {r['r_ms']:.3f} | {r['time_change_percent']:+.3f}% | {r['time_r_lower']}/20 | {r['h_mib']:.3f} | {r['r_mib']:.3f} | {r['memory_change_percent']:+.3f}% | {r['memory_r_lower']}/20 |")
    lines+=['','## 順序與穩定性','',
      '跑前固定描述性門檻為同方向至少18/20輪，而且兩種先後順序各至少8/10輪。此門檻用於判讀本輪重複性。','',
      '| interval | H先時時間變化 | R先時時間變化 | 時間判定 | H先時記憶體變化 | R先時記憶體變化 | 記憶體判定 |',
      '|---:|---:|---:|---|---:|---:|---|']
    for r in summary:
        lines.append(f"| {r['interval']} | {r['time_H-first_change']:+.3f}% | {r['time_R-first_change']:+.3f}% | {r['time_direction']} | {r['memory_H-first_change']:+.3f}% | {r['memory_R-first_change']:+.3f}% | {r['memory_direction']} |")
    lines+=['','## 完整範圍','',
      '| interval | 配對時間變化最小～最大 | 配對記憶體變化最小～最大 | H全輪最高記憶體 MiB | R全輪最高記憶體 MiB |',
      '|---:|---:|---:|---:|---:|']
    for r in summary:
        lines.append(f"| {r['interval']} | {r['time_change_min']:+.3f}%～{r['time_change_max']:+.3f}% | {r['memory_change_min']:+.3f}%～{r['memory_change_max']:+.3f}% | {r['h_mib_max']:.3f} | {r['r_mib_max']:.3f} |")
    lines+=['',f'640份proof全部驗證，含480份正式量測。全部輪次、先後順序與每筆記憶體軌跡保存。目標每1ms抽樣，最大實際間隔{1000*max_gap:.3f}ms，可能漏掉短暫尖峰。',
      '本機有其他程序運作，每個量測程序保存前後系統負載。判讀範圍限於這部機器、兩筆輸入與目前電路。',
      '兩方法在同一interval下的電路列數、運算欄位與約束次數均相同。Hermite與三次補償在跑前已合併成三次多項式，係數值不同。','']
    (out/'RESULTS.md').write_text('\n'.join(lines))
    save(out/'artifact_hashes.json',{str(p.relative_to(out)):sha(p) for p in sorted(out.rglob('*'))
         if p.is_file() and p!=out/'artifact_hashes.json'})
    print(json.dumps(summary,ensure_ascii=False,indent=2))


if __name__ == '__main__':
    destination=Path(sys.argv[1]).resolve()
    for stage in sys.argv[2:]:
        {'prepare':prepare,'measure':measure,'report':report}[stage](destination)
