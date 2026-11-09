"""Same-input projected errors and double-arithmetic folding checks; no PPL runs."""
import argparse
import json
import math
from pathlib import Path
import shutil

import numpy as np
import torch

import b_weight_linearization as experiment


def metrics(squared_error, squared_reference, count, maximum):
    return dict(squared_error=float(squared_error), squared_reference=float(squared_reference),
                scalar_count=int(count), rmse=math.sqrt(float(squared_error) / count),
                reference_rms=math.sqrt(float(squared_reference) / count),
                relative_rms=None if squared_reference == 0 else math.sqrt(float(squared_error / squared_reference)),
                max_abs=float(maximum))


def aggregate(rows):
    return metrics(math.fsum(r['squared_error'] for r in rows),
                   math.fsum(r['squared_reference'] for r in rows),
                   sum(r['scalar_count'] for r in rows), max(r['max_abs'] for r in rows))


def magnitude(tensor):
    return float(tensor.abs().max()) if tensor.numel() else 0.0


def calibration_diagnostics(dest, fit, masks, cases):
    stats = fit['calibration_sufficient_statistics']
    n, sx, sy, sxx, sxy, syy = [stats[:, i] for i in range(6)]
    alpha, beta, importance = fit['alpha'], fit['beta'], fit['importance']
    terms = [syy, -2*alpha*sxy, -2*beta*sy, alpha*alpha*sxx,
             2*alpha*beta*sx, beta*beta*n]
    residual_sum = sum(terms)
    cancellation_tolerance = 64 * np.finfo(np.float64).eps * sum(np.abs(t) for t in terms)
    assert np.all(residual_sum >= -cancellation_tolerance)
    residual_rms = np.sqrt(np.maximum(residual_sum, 0) / n)
    effect = importance * residual_rms
    np.savez(dest / 'calibration_channel_diagnostics.npz',
             b_row_l2=importance, affine_residual_rms=residual_rms,
             single_channel_projected_vector_rms=effect,
             residual_sum_squares_before_clamp=residual_sum,
             cancellation_tolerance=cancellation_tolerance)
    rows = []
    for layer in range(12):
        for case in cases:
            selected = masks[case['id']][layer] == 0
            if not selected.any():
                continue
            row = dict(layer=layer, case=case['id'], affine_channels=int(selected.sum()))
            for name, array in [('b_row_l2', importance), ('affine_residual_rms', residual_rms),
                                ('single_channel_projected_vector_rms', effect)]:
                q = np.quantile(array[layer, selected], [0, .25, .5, .75, 1])
                row[name] = dict(zip(['min', 'q25', 'median', 'q75', 'max'], map(float, q)))
            rows.append(row)
    experiment.save(dest / 'calibration_channel_summary.json', dict(
        scope='post-hoc description from already frozen calibration statistics; no new selection or fitting',
        residual='sqrt(mean((alpha*x+beta-exact_erf_output)^2)) on calibration inputs',
        effect='B_row_L2 * residual_RMS equals calibration RMS vector norm for one replaced channel',
        caution='single-channel effects cannot be added to reconstruct multi-channel error or model loss',
        tiny_negative_sse_clamped=int((residual_sum < 0).sum()), rows=rows))


def folding_check(u, layer, caseid, parameters, full_hermite):
    """Compare direct mixed activations with only affine channels folded away.

    The arithmetic envelope is deliberately conservative. Expanding either path
    into the same signed sum gives an absolute-sum upper bound T. Every term
    traverses fewer than 4*m+4*d+64 rounded operations. With binary64 unit
    roundoff e and no overflow/underflow, gamma_n bounds the relative error of
    each multiplication/summation chain. 4*gamma_n*T bounds both paths and
    leaves slack for forming the envelope in floating point. The independently
    evaluated retained-H values may differ after input casting; their observed
    max difference times k*max|B| is separately bounded, never silently ignored.
    """
    A, a, B, b, alpha, beta, keep, M, q = parameters
    d, m = A.shape
    k = int(keep.sum())
    linear = ~keep
    u = u.double()
    x = u @ A + a
    h = full_hermite(x.float()).double()
    direct_y = x * alpha + beta
    direct_y[..., keep] = h[..., keep]
    direct = direct_y @ B + b

    # This also exercises the smaller first projection used by a folded block.
    selected_x = u @ A[:, keep] + a[keep]
    folded_x = x.clone()
    folded_x[..., keep] = selected_x
    folded_h = full_hermite(folded_x.float()).double()[..., keep]
    folded = u @ M + q + folded_h @ B[keep, :]
    difference = folded - direct
    input_cast_mismatches = int((selected_x.float() != x[..., keep].float()).sum())
    hermite_difference = magnitude(folded_h - h[..., keep])

    umax, Amax, amax = magnitude(u), magnitude(A), magnitude(a)
    alphamax, betamax, Bmax, bmax = map(magnitude, (alpha, beta, B, b))
    hmax = max(magnitude(h[..., keep]), magnitude(folded_h))
    # T dominates the expanded absolute sum, including bias and retained H.
    T = m * Bmax * (alphamax * (d * umax * Amax + amax) + betamax + hmax) + bmax
    unit_roundoff = 2.0 ** -53
    operation_bound = 4 * m + 4 * d + 64
    gamma = operation_bound * unit_roundoff / (1 - operation_bound * unit_roundoff)
    arithmetic_bound = 4 * gamma * max(T, np.finfo(np.float64).tiny)
    retained_h_bound = k * Bmax * hermite_difference
    total_bound = arithmetic_bound + retained_h_bound
    observed = magnitude(difference)
    assert torch.isfinite(direct).all() and torch.isfinite(folded).all()
    assert observed <= total_bound, (layer, caseid, observed, total_bound)
    original_macs = 2 * d * m
    folded_macs = d * d + 2 * d * k
    return dict(layer=layer, case=caseid, tokens=u.shape[-2],
                affine_channels=int(linear.sum()), retained_hermite_channels=k,
                max_abs_difference=observed, rmse=float(difference.square().mean().sqrt()),
                direct_max_abs=magnitude(direct),
                selected_projection_max_abs_difference=magnitude(selected_x - x[..., keep]),
                selected_projection_float32_mismatches=input_cast_mismatches,
                retained_hermite_max_abs_difference=hermite_difference,
                arithmetic_envelope_T=T, arithmetic_operation_depth_bound=operation_bound,
                binary64_unit_roundoff=unit_roundoff, gamma=gamma,
                conservative_arithmetic_bound=arithmetic_bound,
                retained_hermite_difference_bound=retained_h_bound,
                total_difference_bound=total_bound, passed=True,
                original_matrix_macs_per_token=original_macs,
                folded_matrix_macs_per_token=folded_macs,
                matrix_mac_reduction_fraction=1 - folded_macs / original_macs)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    out = args.output.resolve()
    plan, fit, h, masks, lib = experiment.assets(out)
    dest = out / 'diagnostics'
    dest.mkdir(exist_ok=False)
    shutil.copy2(__file__, dest / Path(__file__).name)
    model = experiment.load_model()
    cases = [c for c in plan['cases'] if c['mode'] != 'exact']
    calibration_diagnostics(dest, fit, masks, cases)
    acts = {c['id']: experiment.modules(c, fit, h, masks, lib) for c in cases}
    fold_cases = ['lowB_768', 'lowB_1536']
    assert all(c in acts for c in fold_cases)
    full_hermite = acts['all_hermite']
    weights, biases, fold_parameters = [], [], {}
    for layer, block in enumerate(model.transformer.h):
        A, a = block.mlp.c_fc.weight.double(), block.mlp.c_fc.bias.double()
        B, b = block.mlp.c_proj.weight.double(), block.mlp.c_proj.bias.double()
        assert A.shape == (768, 3072) and B.shape == (3072, 768)
        weights.append(B)
        biases.append(b)
        alpha = torch.from_numpy(fit['alpha'][layer].copy())
        beta = torch.from_numpy(fit['beta'][layer].copy())
        for caseid in fold_cases:
            keep = torch.from_numpy(masks[caseid][layer].astype(bool))
            linear = ~keep
            M = (A[:, linear] * alpha[linear]) @ B[linear, :]
            q = (a[linear] * alpha[linear] + beta[linear]) @ B[linear, :] + b
            fold_parameters[layer, caseid] = (A, a, B, b, alpha, beta, keep, M, q)

    captured = {}
    handles = []
    def capture_input(layer):
        def hook(module, inputs):
            captured.setdefault(layer, {})['u'] = inputs[0].detach().clone()
        return hook
    def capture_activation(layer):
        def hook(module, inputs, output):
            captured.setdefault(layer, {}).update(x=inputs[0].detach().clone(), y=output.detach().clone())
        return hook
    for layer, block in enumerate(model.transformer.h):
        handles.append(block.mlp.c_fc.register_forward_pre_hook(capture_input(layer)))
        handles.append(block.mlp.act.register_forward_hook(capture_activation(layer)))

    selection = {}
    for split in ['test', 'validation']:
        ids = experiment.read(out / f'data/{split}_tokens.json')
        selected = np.linspace(0, len(ids) - 1, 8, dtype=int).tolist()
        assert len(set(selected)) == 8
        selection[split] = dict(indices=selected, paragraph_count=len(ids),
                                selected_token_lengths=[len(ids[i]) for i in selected])
    scope = dict(
        purpose='same-input full c_proj vector error; separate double-arithmetic folding check',
        source_freeze_sha256=experiment.runner.sha(out / 'freeze.json'),
        source_script_sha256=experiment.runner.sha(Path(__file__)),
        frozen_files=experiment.read(out / 'freeze.json')['files'],
        selection=selection, selection_rule='np.linspace(0, paragraph_count-1, 8, dtype=int)',
        cases=[c['id'] for c in cases], layers=list(range(12)),
        activation_input='same float32 x captured from the exact-erf model; candidates never propagated',
        exact_activation='captured torch.nn.GELU(approximate=none) float32 output',
        candidate_activation='frozen ChannelGELU including its final float32 output',
        delta='(candidate_y.double - exact_y.double) @ original_c_proj_weight.double',
        reference='exact_y.double @ B.double + c_proj.bias.double; includes all 768 outputs',
        relative_rms='sqrt(sum(delta^2)/sum(reference^2)); null only for zero reference norm',
        coverage='all tokens including final token; all 12 layers; only the fixed 8 paragraphs per split',
        aggregation='sum squared errors and reference squares then compute RMS; no mean of ratios',
        fold_cases=fold_cases,
        fold_formula='M=A[:,L]diag(alpha_L)B[L,:]; q=(a_L*alpha_L+beta_L)B[L,:]+b; z=uM+q+H(uA[:,K]+a_K)B[K,:]',
        folding_arithmetic='float64 x=uA+a and affine/matrix arithmetic; only H input/output use float32',
        folding_scope='checks algebraic folding of this double formulation, not bitwise equivalence to main float32 model',
        folding_bound='4*gamma_(4*m+4*d+64)*T plus k*max|B|*observed retained-H difference; finite normal arithmetic; see source derivation',
        mac_scope='matrix multiply-accumulates only, per token and layer; excludes offline folding, biases, activation arithmetic, lookup/range/proof costs',
        no_proof_timing_claim=True, no_full_dataset_diagnostic_claim=True,
        data_hashes={f'{s}_tokens.json': experiment.runner.sha(out / f'data/{s}_tokens.json') for s in selection})
    experiment.save(dest / 'scope.json', scope)
    rows, fold_rows = [], []
    with torch.inference_mode():
        for split, selected in selection.items():
            ids = experiment.read(out / f'data/{split}_tokens.json')
            for index in selected['indices']:
                captured.clear()
                model(**experiment.encoding(ids[index]), use_cache=False)
                assert set(captured) == set(range(12))
                for layer in range(12):
                    x, exact = captured[layer]['x'], captured[layer]['y'].double()
                    B, b = weights[layer], biases[layer]
                    reference = exact @ B + b
                    ref_squared = float(reference.square().sum())
                    errors = torch.cat([acts[c['id']][layer](x).double() - exact for c in cases], dim=0)
                    projected = errors @ B
                    for ci, case in enumerate(cases):
                        delta = projected[ci]
                        rows.append(dict(split=split, sample=index, layer=layer, case=case['id'],
                                         tokens=len(ids[index]), **metrics(float(delta.square().sum()), ref_squared,
                                                                         delta.numel(), magnitude(delta))))
                    for caseid in fold_cases:
                        result = folding_check(captured[layer]['u'], layer, caseid,
                                               fold_parameters[layer, caseid], full_hermite[layer])
                        fold_rows.append(dict(split=split, sample=index, **result))
                print(f'DIAGNOSTIC {split} sample {index}: 12 layers complete', flush=True)
                # Save incremental evidence; reruns must use a new diagnostics folder.
                experiment.save(dest / 'per_sample_layer.json', rows)
                experiment.save(dest / 'folding_per_sample_layer.json', fold_rows)
    for handle in handles:
        handle.remove()
    assert len(rows) == 16 * 12 * len(cases)
    assert len(fold_rows) == 16 * 12 * len(fold_cases)
    per_sample, per_layer, summary = [], [], []
    for split in selection:
        for case in cases:
            selected_rows = [r for r in rows if r['split'] == split and r['case'] == case['id']]
            summary.append(dict(split=split, case=case['id'], **aggregate(selected_rows)))
            for layer in range(12):
                per_layer.append(dict(split=split, case=case['id'], layer=layer,
                                      **aggregate([r for r in selected_rows if r['layer'] == layer])))
            for index in selection[split]['indices']:
                per_sample.append(dict(split=split, case=case['id'], sample=index,
                                       **aggregate([r for r in selected_rows if r['sample'] == index])))
    experiment.save(dest / 'per_sample.json', per_sample)
    experiment.save(dest / 'per_layer.json', per_layer)
    experiment.save(dest / 'summary.json', summary)
    experiment.save(dest / 'folding_summary.json', dict(
        passed=all(r['passed'] for r in fold_rows), checks=len(fold_rows),
        maximum_absolute_difference=max(r['max_abs_difference'] for r in fold_rows),
        maximum_bound_ratio=max(r['max_abs_difference'] / r['total_difference_bound'] for r in fold_rows),
        selected_projection_float32_mismatches=sum(r['selected_projection_float32_mismatches'] for r in fold_rows),
        cases={caseid: {key: next(r for r in fold_rows if r['case'] == caseid)[key]
                        for key in ['affine_channels', 'retained_hermite_channels',
                                    'original_matrix_macs_per_token', 'folded_matrix_macs_per_token',
                                    'matrix_mac_reduction_fraction']} for caseid in fold_cases},
        no_proof_timing_claim=True))
    # Revalidate the frozen inputs after all diagnostics.
    experiment.assets(out)
    experiment.save(dest / 'validation.json', dict(passed=True, paragraphs=16, projected_error_checks=len(rows),
                                                  folding_checks=len(fold_rows), freeze_unchanged=True,
                                                  files={p.name: experiment.runner.sha(p) for p in dest.glob('*.json')}))
    print('DIAGNOSTICS COMPLETE', flush=True)


if __name__ == '__main__':
    main()
