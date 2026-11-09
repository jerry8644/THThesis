"""Freeze six local GELU tables and one shared, real GPT-2 activation workload.

No model scores or model-overview panels are created. Exact integer arithmetic
below defines the computation the Halo2 circuit must prove.
"""
import argparse
from datetime import datetime
import json
from pathlib import Path
import shutil
from zoneinfo import ZoneInfo

import mpmath as mp
import numpy as np
import torch
from transformers import GPT2LMHeadModel

import run as runner
import degree_error_table as study
import polynomial_gelu as pg

S = 1 << 24
C = 1 << 40
SPECS = [('H1', 1, 3, False), ('HR3', 1, 3, True),
         ('H05', .5, 3, False), ('HR4', 1, 4, True),
         ('H025', .25, 3, False), ('HR5', 1, 5, True)]


def hermite(a, h):
    f0, f1 = study.gelu(a), study.gelu(a+h)
    d0, d1 = study.f_derivative(a, 1), study.f_derivative(a+h, 1)
    return [f0, d0, 3*(f1-f0)/h**2-(2*d0+d1)/h,
            2*(f0-f1)/h**3+(d0+d1)/h**2]


def integer_eval(q, width, table):
    index = min((q+4*S)//width, len(table)-1)
    assert 0 <= index < len(table) and -4*S <= q <= 2*S
    t = q+4*S-index*width
    degree = len(table[0])-1
    # One final floor, no intermediate floating-point operations or truncation.
    numerator = sum(c*t**k*S**(degree-k) for k, c in enumerate(table[index]))
    y, remainder = divmod(numerator, S**degree)
    assert -(1 << 47) <= y < (1 << 47)
    return index, t, y, remainder


def main(out, count):
    out.mkdir(parents=True, exist_ok=False)
    ref = runner.DEFAULT_REFERENCE
    manifest = json.loads((ref/'manifest.json').read_text())
    hashes = json.loads((ref/'artifact_hashes.json').read_text())
    for name in ['token_ids.json', 'baseline_erf.json']:
        assert runner.sha(ref/name) == hashes[name]
    modelpath = runner.verified_model_path(manifest)
    ids_all = json.loads((ref/'token_ids.json').read_text())
    sample = next(i for i, ids in enumerate(ids_all) if len(ids) == 64)
    ids = ids_all[sample]
    source = runner.ROOT/'output/gelu-hermite-remez-degree-table-2026-11-02'
    frozen = json.loads((source/'coefficient_freeze.json').read_text())
    for name, digest in frozen.items():
        assert runner.sha(source/name) == digest, name
    assert json.loads((source/'validation.json').read_text())['all_passed']
    plan = dict(created_at=datetime.now(ZoneInfo('Asia/Taipei')).isoformat(),
                scope=[-4, 2], inclusive_endpoints=True, model='GPT-2',
                model_files=manifest['model_files'], sample_index=sample,
                token_ids=ids, input_selection='First archived 64-token paragraph; exact-erf baseline, all 12 layers; evenly spaced in-range flattened indices',
                input_count=count, pairs=[['H1','HR3'], ['H05','HR4'], ['H025','HR5']],
                specs=[dict(id=n, interval=h, degree=d, compensated=r) for n,h,d,r in SPECS],
                input_scale=S, coefficient_and_output_scale=C,
                input_rounding='nearest, ties to even', coefficient_rounding='nearest, ties to even',
                evaluation='P(t), t=x-left; full GELU coefficients; exact integer numerator, one final floor to output scale 2^40',
                table_format='one tuple lookup: index+1 and all merged coefficients; no symmetry compression',
                constraints='input/cell/local coordinate binding, entire fixed coefficient tuple, integer polynomial equation, bounded local coordinate, quotient and remainder, public inputs and outputs',
                system='PSE Halo2 v0.3.0, BN254 KZG SHPLONK, Blake2b transcript',
                system_commit='73408a140737d8336490452193b21f5a7a94e7de',
                threads=4, warmups=1, timed_repeats=3,
                proving_time_definition='create_proof through transcript.finalize; excludes setup, keygen, witness construction, file writes and verification',
                primary_metrics=['proving_time_seconds', 'peak_proving_resident_memory_bytes'],
                memory_definition='Peak process resident memory sampled every 5 ms during create_proof through finalize, including resident keys/parameters/witness; also record baseline and sampled increment',
                proof_size_definition='raw serialized proof bytes; excludes public inputs, keys, parameters and tables',
                old_overviews='unchanged; this is an activation proof benchmark, not a new full-model PPL experiment',
                limitations=['sampled GELU operations only, not entire GPT-2 inference',
                             'public activations and outputs, no claim to private full-model inference',
                             'development setup, not a production ceremony',
                             'costs specific to this integer encoding and circuit layout'],
                coefficient_source=str(source), coefficient_source_sha256=runner.sha(source/'coefficients.json'),
                script_sha256=runner.sha(Path(__file__)))
    runner.save(out/'plan.json', plan)
    (out/'plan.sha256').write_text(runner.sha(out/'plan.json')+'\n')
    (out/'source').mkdir()
    shutil.copy2(__file__, out/'source'/Path(__file__).name)
    print('Plan frozen. Extracting one shared GPT-2 workload.', flush=True)
    torch.set_num_threads(4)
    torch.manual_seed(0)
    torch.use_deterministic_algorithms(True)
    assert torch.__version__ == manifest['torch']
    model = GPT2LMHeadModel.from_pretrained(modelpath, local_files_only=True, attn_implementation='eager').eval()
    model.requires_grad_(False)
    captured = {}
    handles = []
    for layer, block in enumerate(model.transformer.h):
        block.mlp.act = torch.nn.GELU(approximate='none')
        def capture(module, inp, output, layer=layer):
            captured[layer] = inp[0].detach().contiguous().numpy().copy()
        handles.append(block.mlp.act.register_forward_hook(capture))
    x = torch.tensor([ids])
    with torch.inference_mode():
        logits = model(input_ids=x, attention_mask=torch.ones_like(x), use_cache=False).logits[0]
    baseline = json.loads((ref/'baseline_erf.json').read_text())['samples'][sample]
    loss = float(torch.nn.functional.cross_entropy(logits[:-1], x[0,1:]))
    assert loss == baseline['nll']
    assert int(logits[-1].argmax()) == baseline['last_top1']
    for handle in handles:
        handle.remove()
    np.savez_compressed(out/'all_layer_inputs.npz', **{f'layer_{i}': captured[i] for i in range(12)})
    flat = np.concatenate([captured[i].reshape(-1) for i in range(12)])
    eligible = np.flatnonzero((flat >= -4) & (flat <= 2))
    selected = eligible[np.linspace(0, len(eligible)-1, count, dtype=np.int64)]
    assert len(set(selected.tolist())) == count
    raw = flat[selected].astype(np.float64)
    inputs = np.rint(raw*S).astype(np.int64)
    np.savez(out/'selected_inputs.npz', flattened_indices=selected, raw=raw, quantized=inputs)
    runner.save(out/'input_manifest.json', dict(sample_index=sample, baseline_nll=loss,
                baseline_exactly_reproduced=True, total_activations=len(flat), in_range_activations=len(eligible),
                selected_count=count, selected_by_layer=np.bincount(selected//captured[0].size, minlength=12).tolist(),
                raw_min=float(raw.min()), raw_max=float(raw.max()), max_input_rounding_error=float(np.max(abs(raw-inputs/S))),
                source_npz_sha256=runner.sha(out/'all_layer_inputs.npz'), selected_sha256=runner.sha(out/'selected_inputs.npz')))
    fits = {}
    for degree in [3,4,5]:
        for a in range(4):
            p = source/'fits'/f'a{a}_degree{degree:02}.json'
            fits[a,degree] = json.loads(p.read_text())
    checks = []
    with mp.workdps(110):
        for name, width, degree, remez in SPECS:
            h = mp.mpf(width)
            rows, ideal = [], []
            for j in range(int(6/width)):
                a = mp.mpf(-4)+j*h
                if remez:
                    origin = int(a) if a >= 0 else int(-a-1)
                    c = list(map(mp.mpf, fits[origin,degree]['merged']))
                    if a < 0:
                        c = pg.reflect(c)
                    else:
                        c[0] += a
                        c[1] += 1
                    # Identity f(-x)=f(x)-x: independently compare reflected fit.
                    for t in [mp.mpf(0), mp.mpf('.37'), mp.mpf(1)]:
                        residual = abs(study.gelu(a+t)-pg.poly(c,t))
                        assert residual <= mp.mpf(fits[origin,degree]['maximum_at_110_digits'])*(1+mp.mpf('1e-65'))
                else:
                    c = hermite(a, h)
                    for t in [mp.mpf(0), h]:
                        assert abs(pg.poly(c,t)-study.gelu(a+t)) < mp.mpf('1e-95')
                        assert abs(pg.poly(c,t,1)-study.f_derivative(a+t,1)) < mp.mpf('1e-95')
                ideal.append([mp.nstr(v,110) for v in c])
                rows.append([int(mp.nint(v*C)) for v in c])
            step = int(h*S)
            outputs = [integer_eval(int(q),step,rows)[2] for q in inputs]
            # Every endpoint and adjacent input tick, plus shared real inputs.
            boundary = sorted({q for q0 in range(-4*S, 2*S+1, step) for q in [q0-1,q0,q0+1] if -4*S <= q <= 2*S})
            check_inputs = boundary+inputs[:128].tolist()
            max_fixed_error = mp.mpf(0)
            for q in check_inputs:
                j,t,y,r = integer_eval(int(q),step,rows)
                exact_quantized_polynomial = mp.fsum(mp.mpf(v)*(mp.mpf(t)/S)**k for k,v in enumerate(rows[j]))/C
                assert y == int(mp.floor(exact_quantized_polynomial*C))
                ideal_y = pg.poly(list(map(mp.mpf,ideal[j])),mp.mpf(t)/S)
                max_fixed_error=max(max_fixed_error,abs(mp.mpf(y)/C-ideal_y))
            # Field equation cannot wrap: conservative total absolute magnitude.
            bound=(sum(max(abs(row[k]) for row in rows) for k in range(degree+1))+(1<<47)+1)*S**degree
            modulus=21888242871839275222246405745257275088548364400416034343698204186575808495617
            assert bound < modulus
            case=dict(id=name, interval=width, degree=degree, cells=len(rows), input_scale=S,
                      coefficient_scale=C, width_units=step, coefficients=rows, ideal_coefficients=ideal,
                      inputs=inputs.tolist(), expected_outputs=outputs,
                      boundary_inputs=boundary, boundary_outputs=[integer_eval(q,step,rows)[2] for q in boundary])
            runner.save(out/f'{name}.json',case)
            checks.append(dict(id=name, checked_inputs=len(check_inputs), coefficients_max_abs=max(abs(v) for row in rows for v in row),
                               integer_relation_bound=str(bound), field_modulus=str(modulus), no_wrap=True,
                               max_sampled_fixed_vs_ideal=mp.nstr(max_fixed_error,40),
                               passed=True, case_sha256=runner.sha(out/f'{name}.json')))
            print(f'{name}: {len(rows)} cells, degree {degree}, {count} common inputs frozen.',flush=True)
    runner.save(out/'preparation_validation.json',dict(all_passed=True,cases=checks))
    files=[p for p in out.rglob('*') if p.is_file()]
    runner.save(out/'input_freeze.json',{str(p.relative_to(out)):runner.sha(p) for p in files})


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('output',type=Path)
    p.add_argument('--count',type=int,default=16384)
    a=p.parse_args()
    main(a.output.resolve(),a.count)
