"""Independent audits for the frozen B-only affine-channel experiment."""
import argparse
import ctypes
import json
import math
from pathlib import Path
import shutil
import subprocess

import numpy as np
import torch

import b_weight_linearization as experiment


def write_new(path, value):
    assert not path.exists(), f'Refusing to overwrite {path}'
    experiment.save(path, value)


def bits_equal(a, b):
    return np.array_equal(np.asarray(a).view(np.uint32), np.asarray(b).view(np.uint32))


def common(out):
    plan, fit, hermite, masks, lib = experiment.assets(out)
    ids = {s: experiment.read(out/f'data/{s}_tokens.json')
           for s in ['calibration', 'test', 'validation']}
    calibration = set(map(tuple, ids['calibration']))
    assert len(calibration) == len(ids['calibration']) == 256
    assert not calibration.intersection(map(tuple, ids['test']))
    assert not calibration.intersection(map(tuple, ids['validation']))
    assert [len(ids[s]) for s in ['test', 'validation']] == [2185, 1841]
    assert [sum(len(t)-1 for t in ids[s]) for s in ['test', 'validation']] == [113711, 100447]
    assert all(1 <= len(t) <= 64 for samples in ids.values() for t in samples)
    assert len(plan['cases']) == 11 and len({c['id'] for c in plan['cases']}) == 11
    return plan, fit, hermite, masks, lib, ids


def kernel(out):
    plan, fit, hermite, masks, lib, ids = common(out)
    dest = out/'audit'
    dest.mkdir(exist_ok=True)
    assert not (dest/'kernel.json').exists()
    # Preserve and compile the independently archived, previously verified kernel.
    old_source = experiment.REF/'native.cpp'
    shutil.copy2(old_source, dest/'reference_native.cpp')
    subprocess.run(['clang++', '-std=c++17', '-O3', '-fno-fast-math',
                    '-ffp-contract=off', '-dynamiclib', str(dest/'reference_native.cpp'),
                    '-o', str(dest/'reference.dylib')], check=True)
    old = ctypes.CDLL(str(dest/'reference.dylib'))
    old.hermite.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t,
                           ctypes.c_void_p, ctypes.c_void_p, ctypes.c_double,
                           ctypes.c_int, ctypes.c_void_p]
    old.hermite.restype = ctypes.c_int
    values = np.ascontiguousarray(hermite['values'], dtype=np.float64)
    slopes = np.ascontiguousarray(hermite['slopes'], dtype=np.float64)
    assert values.shape == slopes.shape == (129,)
    model = experiment.load_model()
    norms = np.stack([np.linalg.norm(b.mlp.c_proj.weight.detach().double().numpy(), axis=1)
                      for b in model.transformer.h])
    assert norms.shape == (12, 3072)
    np.testing.assert_allclose(norms, fit['importance'], rtol=2e-15, atol=0)
    del model
    stats = fit['calibration_sufficient_statistics']
    assert stats.shape == (12, 6, 3072) and np.isfinite(stats).all()
    n, sx, sy, sxx, sxy, syy = [stats[:, i] for i in range(6)]
    assert np.all(n == sum(map(len, ids['calibration'])))
    variance = sxx-sx*sx/n
    assert np.all(variance > 1e-12)
    alpha = (sxy-sx*sy/n)/variance
    beta = (sy-alpha*sx)/n
    assert np.array_equal(alpha, fit['alpha']) and np.array_equal(beta, fit['beta'])
    # Both least-squares normal equations must hold to float64 summation precision.
    np.testing.assert_allclose(alpha*sx+beta*n, sy, rtol=2e-12, atol=2e-9)
    np.testing.assert_allclose(alpha*sxx+beta*sx, sxy, rtol=2e-12, atol=2e-9)
    assert np.isfinite(alpha).all() and np.isfinite(beta).all()
    assert np.all(syy-2*alpha*sxy-2*beta*sy+alpha**2*sxx+2*alpha*beta*sx+beta**2*n >= -1e-7)
    # Every endpoint, immediate float32 neighbor and seeded interior samples.
    edges = np.arange(-64, 64.25, .5, dtype=np.float32)
    probes = np.concatenate([edges, np.nextafter(edges, np.float32(-np.inf)),
                             np.nextafter(edges, np.float32(np.inf)),
                             np.array([-0., 0.], dtype=np.float32),
                             np.random.default_rng(7291).uniform(-64,64,6000).astype(np.float32)])
    probes = probes[(probes >= -64) & (probes <= 64)]
    # A rotated copy exposes each channel to distinct signs and values.
    size = 4*experiment.NCHANNEL
    x = np.resize(probes, size).reshape(4, experiment.NCHANNEL).copy()
    ref = np.empty_like(x); bounds = np.empty(2, dtype=np.float64)
    status = old.hermite(x.ctypes.data, ref.ctypes.data, x.size, values.ctypes.data,
                        slopes.ctypes.data, .5, 128, bounds.ctypes.data)
    assert status == 0
    tested = []
    for case in plan['cases']:
        keep = masks[case['id']]
        assert keep.dtype == np.uint8 and keep.shape == (12, 3072)
        assert np.isin(keep, [0, 1]).all()
        for layer in range(12):
            selected = np.flatnonzero(keep[layer] == 0)
            assert len(selected) == case['count']
            if case['mode'] in ['lowB', 'highB']:
                sign = 1 if case['mode'] == 'lowB' else -1
                expected = sorted(range(3072), key=lambda i: (sign*fit['importance'][layer,i], i))[:case['count']]
                assert set(selected) == set(expected)
            elif case['mode'] == 'random':
                expected = np.random.default_rng(np.random.SeedSequence([experiment.SEED, case['seed'], layer])).permutation(3072)[:case['count']]
                assert set(selected) == set(expected)
            else:
                assert len(selected) == 0
            act = experiment.ChannelGELU(keep[layer], alpha[layer], beta[layer], values, slopes, lib)
            actual = act(torch.from_numpy(x)).numpy()
            oracle = ref.copy()
            # Separate NumPy multiplication and addition prohibit fused rounding.
            affine = (x.astype(np.float64)*alpha[layer]+beta[layer]).astype(np.float32)
            oracle[:, selected] = affine[:, selected]
            assert bits_equal(actual, oracle), (case['id'], layer)
            assert act.hermite_elements == 4*(3072-case['count'])
            assert act.affine_elements == 4*case['count']
            assert act.low == float(x.min()) and act.high == float(x.max())
            tested.append(dict(case=case['id'], layer=layer, elements=x.size,
                               affine_channels=len(selected), float32_bitwise_equal=True))
    invalid = [np.float32(np.nan), np.float32(np.inf), np.float32(-np.inf),
               np.nextafter(np.float32(64), np.float32(np.inf)),
               np.nextafter(np.float32(-64), np.float32(-np.inf))]
    rejected = []
    for use_hermite in [0, 1]:
        keep = np.full(3072, use_hermite, dtype=np.uint8)
        for value in invalid:
            bad = np.zeros((1,3072), dtype=np.float32); bad[0,0] = value
            output = np.empty_like(bad)
            status = lib.channel_gelu(bad.ctypes.data, output.ctypes.data, bad.size, 3072,
                keep.ctypes.data, np.ascontiguousarray(alpha[0]).ctypes.data,
                np.ascontiguousarray(beta[0]).ctypes.data, values.ctypes.data,
                slopes.ctypes.data, bounds.ctypes.data)
            assert status != 0
            rejected.append(dict(hermite=use_hermite, value=str(value)))
    write_new(dest/'kernel.json', dict(passed=True,
        source_sha256=experiment.runner.sha(Path(__file__)),
        frozen_source_sha256=experiment.runner.sha(out/'b_weight_linearization.py'),
        freeze_sha256=experiment.runner.sha(out/'freeze.json'),
        independent_reference_native_sha256=experiment.runner.sha(old_source),
        independent_reference_library_sha256=experiment.runner.sha(dest/'reference.dylib'),
        comparisons=tested, invalid_rejections=rejected,
        b_axis_and_sort_verified=True, shared_fit_normal_equations_verified=True,
        no_calibration_token_overlap=True, test_scored_tokens=113711,
        validation_scored_tokens=100447, all_kernel_float32_bits_exact=True))
    print('KERNEL AUDIT PASSED', flush=True)


def results(out):
    plan, fit, hermite, masks, lib, ids = common(out)
    assert experiment.read(out/'audit/kernel.json')['passed']
    checks = []
    for split in ['test', 'validation']:
        ref = experiment.read(experiment.REF/'baseline_erf.json' if split=='test'
                              else experiment.HELD/'baseline_erf/result.json')
        for case in plan['cases']:
            path = out/split/case['id']/'result.json'
            result = experiment.read(path)
            saved = experiment.read(path.parent/'validation.json')
            assert saved['passed'] and saved['result_sha256'] == experiment.runner.sha(path)
            assert saved['freeze_sha256'] == experiment.runner.sha(out/'freeze.json')
            assert result['case'] == case and result['split'] == split
            rows = result['samples']
            assert len(rows) == len(ids[split]) == result['paragraphs']
            assert [r['sample'] for r in rows] == list(range(len(rows)))
            assert [r['scored_tokens'] for r in rows] == [len(t)-1 for t in ids[split]]
            for r in rows:
                assert (r['nll'] is None) == (r['scored_tokens'] == 0)
                assert r['nll'] is None or math.isfinite(r['nll'])
                assert isinstance(r['last_top1'], int) and 0 <= r['last_top1'] < 50257
            count = sum(len(t)-1 for t in ids[split])
            mean = math.fsum(r['nll']*r['scored_tokens'] for r in rows if r['scored_tokens'])/count
            ppl = math.exp(mean)
            assert count == result['scored_tokens'] and mean == result['mean_nll'] and ppl == result['ppl']
            assert 100*(ppl/ref['ppl']-1) == result['relative_ppl_pct']
            assert sum(a['last_top1']==b['last_top1'] for a,b in zip(rows,ref['samples'])) == result['matching_paragraphs']
            assert result['affine_fraction'] == case['count']/3072
            if case['mode'] == 'exact':
                assert rows == ref['samples'] and ppl == ref['ppl']
                assert result['layer_audit'] == []
            else:
                audits = result['layer_audit']; assert len(audits) == 12
                for layer, audit in enumerate(audits):
                    assert audit['layer'] == layer and audit['calls'] == len(rows)
                    total = sum(map(len, ids[split]))
                    assert audit['elements'] == total*3072
                    assert audit['affine_elements'] == total*case['count']
                    assert audit['hermite_elements'] == total*(3072-case['count'])
                    assert -64 <= audit['input_min'] <= audit['input_max'] <= 64
            checks.append(dict(split=split, case=case['id'], samples=len(rows),
                               scored_tokens=count, ppl=ppl, result_sha256=experiment.runner.sha(path)))
    write_new(out/'audit/results.json', dict(passed=True, results=checks,
        full_loss_recomputation=True, all_counts_and_masks_checked=True,
        both_exact_baselines_reproduced=True,
        source_sha256=experiment.runner.sha(Path(__file__)),
        freeze_sha256=experiment.runner.sha(out/'freeze.json')))
    print('FULL RESULTS AUDIT PASSED', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['kernel', 'results'])
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    (kernel if args.action == 'kernel' else results)(args.output.resolve())
