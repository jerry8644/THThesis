"""Resume the own-gradient analysis of every saved overview experiment."""
import argparse
import concurrent.futures
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import run as helpers
from overview_correction_gradient_sources import DIRECTORIES, PRIOR, frozen_inputs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--workers', type=int, default=3)
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    manifest_path = out / 'manifest.json'
    frozen = frozen_inputs()
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        assert manifest['overview_inputs'] == frozen
    else:
        manifest = dict(status='running', versions=list(DIRECTORIES), overview_inputs=frozen,
                        gradient_source='variant', range='[-16,6)',
                        paragraphs=2185, all_positions=115896, scored_positions=113711,
                        frequency_denominator=4272390144, reused_versions=['B0', 'B1', 'I2'],
                        pairing='same paragraph/layer/token/channel: d*g before averaging',
                        correction='erf_float32(x_variant) - native_variant_float32(x_variant)',
                        gradient='d(sum next-token NLL)/d(own variant GELU output)',
                        weighting='count / all GELU events, without rescaling after range selection',
                        source_sha256=helpers.sha(Path(__file__)))
        helpers.save(manifest_path, manifest)
    prior_summary = json.loads((PRIOR / 'summary.json').read_text())
    assert json.loads((PRIOR / 'audit_validation.json').read_text())['passed']
    prior_hashes = json.loads((PRIOR / 'artifact_hashes.json').read_text())
    reused = out / 'reused'
    reused.mkdir(exist_ok=True)
    copied = {}
    for name in ['B0', 'B1', 'I2']:
        for suffix in ['all_layers.csv', 'per_layer.csv', 'samples.csv', 'sums.npz']:
            filename = f'{name}_{suffix}'
            source, target = PRIOR / filename, reused / filename
            assert helpers.sha(source) == prior_hashes[filename]
            if target.exists():
                assert helpers.sha(target) == prior_hashes[filename]
            else:
                shutil.copy2(source, target)
            copied[str(source)] = helpers.sha(source)
    helpers.save(reused / 'summary.json', prior_summary)
    helpers.save(reused / 'reuse_validation.json', dict(passed=True, source=str(PRIOR),
                 source_hashes=copied, original_audit_sha256=helpers.sha(PRIOR/'audit_validation.json')))
    jobs = [name for name in DIRECTORIES if name not in prior_summary]
    started = time.monotonic()

    def compute(name):
        directory = out / 'versions' / name
        if (directory / 'manifest.json').exists():
            old = json.loads((directory / 'manifest.json').read_text())
            if old['status'] == 'complete':
                assert old['limit'] is None and old['gradient_source'] == 'variant'
                return name
            raise RuntimeError(f'Incomplete output retained for inspection: {directory}')
        directory.parent.mkdir(exist_ok=True)
        log = out / f'{name}.log'
        env = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='2', MKL_NUM_THREADS='2')
        command = [sys.executable, str(Path(__file__).with_name('overview_section_correction_gradient.py')),
                   '--version', name, '--output', str(directory), '--threads', '2']
        print(f'START {name}', flush=True)
        with log.open('w') as stream:
            result = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, env=env)
        if result.returncode:
            raise RuntimeError(f'{name} failed; inspect {log}')
        print(f'COMPLETE {name}; elapsed {time.monotonic()-started:.1f}s', flush=True)
        return name

    errors = []
    completed = ['B0', 'B1', 'I2']
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(compute, name): name for name in jobs}
        for future in concurrent.futures.as_completed(futures):
            name = futures[future]
            try:
                completed.append(future.result())
            except Exception as error:
                errors.append(str(error))
                print(str(error), flush=True)
            helpers.save(out/'progress.json', dict(completed=completed, total=22, errors=errors))
    assert not errors, errors
    assert set(completed) == set(DIRECTORIES)
    assert frozen_inputs() == frozen
    manifest.update(status='computed', seconds=time.monotonic()-started)
    helpers.save(manifest_path, manifest)
    print('ALL 22 VERSIONS COMPUTED', flush=True)


if __name__ == '__main__':
    main()
