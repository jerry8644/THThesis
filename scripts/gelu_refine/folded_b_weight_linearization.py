"""Predeclared float32 folded variants; audit-only full projection retains bounds."""
import argparse
import hashlib
import math
from pathlib import Path
import shutil
import time

import numpy as np
import torch

import b_weight_linearization as experiment

CASES = ('lowB_768', 'lowB_1536')


def tensor_hash(tensor):
    return hashlib.sha256(tensor.detach().contiguous().cpu().numpy().tobytes()).hexdigest()


class SelectedHermite(torch.nn.Module):
    def __init__(self, channels, values, slopes, lib):
        super().__init__()
        self.channels = channels
        self.keep = np.ones(channels, dtype=np.uint8)
        self.alpha = np.zeros(channels, dtype=np.float64)
        self.beta = np.zeros(channels, dtype=np.float64)
        self.values, self.slopes, self.lib = values, slopes, lib
        self.calls = self.elements = 0
        self.low, self.high = math.inf, -math.inf

    def forward(self, x):
        assert x.dtype == torch.float32 and x.device.type == 'cpu'
        assert x.shape[-1] == self.channels
        x = x.contiguous()
        y = torch.empty_like(x)
        bounds = np.empty(2, dtype=np.float64)
        status = self.lib.channel_gelu(x.data_ptr(), y.data_ptr(), x.numel(), self.channels,
                                      self.keep.ctypes.data, self.alpha.ctypes.data, self.beta.ctypes.data,
                                      self.values.ctypes.data, self.slopes.ctypes.data, bounds.ctypes.data)
        assert status == 0, 'Selected Hermite input nonfinite or outside [-64,64]'
        self.calls += 1
        self.elements += x.numel()
        self.low = min(self.low, float(bounds[0]))
        self.high = max(self.high, float(bounds[1]))
        return y


class FoldedMLP(torch.nn.Module):
    def __init__(self, original, keep, alpha, beta, values, slopes, lib):
        super().__init__()
        assert not original.training
        keep = torch.from_numpy(np.asarray(keep, dtype=bool))
        linear = ~keep
        A, a = original.c_fc.weight.detach(), original.c_fc.bias.detach()
        B, b = original.c_proj.weight.detach(), original.c_proj.bias.detach()
        assert A.shape == (768, 3072) and B.shape == (3072, 768)
        alpha, beta = torch.from_numpy(alpha.copy()), torch.from_numpy(beta.copy())
        A64, a64, B64, b64 = A.double(), a.double(), B.double(), b.double()
        M64 = (A64[:, linear] * alpha[linear]) @ B64[linear, :]
        q64 = (a64[linear] * alpha[linear] + beta[linear]) @ B64[linear, :] + b64
        self.register_buffer('M', M64.float().contiguous())
        self.register_buffer('q', q64.float().contiguous())
        self.register_buffer('selected_A', A[:, keep].contiguous())
        self.register_buffer('selected_a', a[keep].contiguous())
        self.register_buffer('selected_B', B[keep, :].contiguous())
        self.register_buffer('audit_A', A)
        self.register_buffer('audit_a', a)
        self.register_buffer('keep', keep)
        self.hermite = SelectedHermite(int(keep.sum()), values, slopes, lib)
        self.affine_channels = int(linear.sum())
        self.calls = self.tokens = self.audit_elements = 0
        self.audit_low, self.audit_high = math.inf, -math.inf
        self.derived = dict(M_sha256=tensor_hash(self.M), q_sha256=tensor_hash(self.q),
                            selected_A_sha256=tensor_hash(self.selected_A),
                            selected_a_sha256=tensor_hash(self.selected_a),
                            selected_B_sha256=tensor_hash(self.selected_B),
                            M_float32_cast_max_abs=float((self.M.double()-M64).abs().max()),
                            q_float32_cast_max_abs=float((self.q.double()-q64).abs().max()))

    def forward(self, u):
        assert u.dtype == torch.float32 and u.device.type == 'cpu' and u.shape[-1] == 768
        flat = u.reshape(-1, 768)
        # Audit work is not used for the actual output. It preserves the main
        # experiment's all-channel domain guard and is excluded from core MACs.
        audit_x = torch.addmm(self.audit_a, flat, self.audit_A)
        assert torch.isfinite(audit_x).all()
        lo, hi = float(audit_x.min()), float(audit_x.max())
        assert lo >= -64 and hi <= 64, 'Audit-only original activation outside [-64,64]'
        self.audit_low = min(self.audit_low, lo)
        self.audit_high = max(self.audit_high, hi)
        self.audit_elements += audit_x.numel()

        x = torch.addmm(self.selected_a, flat, self.selected_A)
        retained = self.hermite(x)
        result = torch.addmm(self.q, flat, self.M) + retained @ self.selected_B
        assert torch.isfinite(result).all()
        self.calls += 1
        self.tokens += flat.shape[0]
        return result.reshape(*u.shape[:-1], 768)


def prepare(out):
    plan, *_ = experiment.assets(out)
    dest = out / 'folded'
    dest.mkdir(exist_ok=False)
    shutil.copy2(__file__, dest / Path(__file__).name)
    addendum = dict(
        case_ids=list(CASES), splits=['test', 'validation'], created_date='2026-11-04',
        purpose='actual folded-model quality evaluation, separately from frozen unfused candidates',
        choice='fixed 25% and 50% low-B affine replacement; no refitting, reranking, or search',
        original_freeze_sha256=experiment.runner.sha(out / 'freeze.json'),
        source_sha256=experiment.runner.sha(Path(__file__)),
        source_snapshot=Path(__file__).name,
        arithmetic='precompute M and q in float64 then cast float32; live matrix arithmetic float32; Hermite float64 internal then float32 output',
        formula='L=affine, K=retained; M=A[:,L]diag(alpha_L)B[L,:]; q=(a_L*alpha_L+beta_L)B[L,:]+b; output=uM+q+H(uA[:,K]+a_K)B[K,:]',
        rounding_note='different float32 evaluation order; not bitwise identical to unfused or double algebra check',
        audit_only='each layer additionally computes original full x=uA+a to enforce all-channel finite [-64,64] domain; never used for output',
        mac_note='core table excludes explicit audit-only full projection, offline folding, biases and activation arithmetic',
        no_runtime_speedup_claim=True, no_proof_timing_claim=True,
        reference_cases='exact erf, frozen all_hermite, and each corresponding frozen unfused case',
        evaluation_sizes={s:len(experiment.read(out / f'data/{s}_tokens.json')) for s in ['test', 'validation']},
        original_plan_sha256=experiment.runner.sha(out / 'plan.json'),
        frozen_before_folded_evaluation=True)
    experiment.save(dest / 'addendum.json', addendum)
    (dest / 'addendum.sha256').write_text(experiment.runner.sha(dest / 'addendum.json') + '\n')
    print('FOLDED ADDENDUM FROZEN', flush=True)


def load(out, caseid):
    assert caseid in CASES
    addendum = experiment.read(out / 'folded/addendum.json')
    assert experiment.runner.sha(out / 'folded/addendum.json') == (out / 'folded/addendum.sha256').read_text().strip()
    assert experiment.runner.sha(Path(__file__)) == addendum['source_sha256']
    assert experiment.runner.sha(out / 'freeze.json') == addendum['original_freeze_sha256']
    plan, fit, h, masks, lib = experiment.assets(out)
    model = experiment.load_model()
    blocks = []
    for layer, block in enumerate(model.transformer.h):
        replacement = FoldedMLP(block.mlp, masks[caseid][layer], fit['alpha'][layer], fit['beta'][layer],
                                h['values'], h['slopes'], lib)
        replacement.eval()
        block.mlp = replacement
        blocks.append(replacement)
    return model, blocks, (plan, fit, h, masks, lib)


def probe(out):
    dest = out / 'folded/probe.json'
    assert not dest.exists()
    records = []
    for caseid in CASES:
        model, blocks, assets = load(out, caseid)
        plan, fit, h, masks, lib = assets
        rng = torch.Generator().manual_seed(20261104)
        with torch.inference_mode():
            for layer, block in enumerate(blocks):
                u = torch.randn(2, 3, 768, generator=rng) * .1
                output = block(u)
                x = torch.addmm(block.selected_a, u.reshape(-1, 768), block.selected_A)
                # Frozen full kernel, evaluated at the corresponding selected
                # coordinates, independently checks the variable-channel wrapper.
                full_x = torch.zeros(6, 3072)
                full_x[:, block.keep] = x
                full_act = experiment.modules(next(c for c in plan['cases'] if c['id']=='all_hermite'), fit, h, masks, lib)[layer]
                reference_h = full_act(full_x)[:, block.keep]
                assert torch.equal(block.hermite(x), reference_h)
                manual = (torch.addmm(block.q, u.reshape(-1, 768), block.M) + reference_h @ block.selected_B).reshape_as(output)
                assert torch.equal(output, manual)
                records.append(dict(case=caseid, layer=layer, variable_channel_kernel_bitwise_equal=True,
                                    explicit_formula_bitwise_equal=True, output_shape=list(output.shape),
                                    derived=block.derived))
            # A real paragraph checks the complete replacement's shape and call path.
            ids = experiment.read(out / 'data/test_tokens.json')[0]
            before = [b.calls for b in blocks]
            logits = model(**experiment.encoding(ids), use_cache=False).logits
            assert logits.shape == (1, len(ids), 50257) and torch.isfinite(logits).all()
            assert all(b.calls == n+1 for b,n in zip(blocks,before))
            records.append(dict(case=caseid, real_paragraph_index=0, finite_logits=True,
                                shape=list(logits.shape), all_layers_called=True))
        del model, blocks
    experiment.save(dest, dict(passed=True, records=records,
                               addendum_sha256=experiment.runner.sha(out/'folded/addendum.json')))
    print('FOLDED PROBE PASSED', flush=True)


def evaluate(out, caseid, split):
    probe_result = experiment.read(out / 'folded/probe.json')
    assert probe_result['passed']
    assert probe_result['addendum_sha256'] == experiment.runner.sha(out / 'folded/addendum.json')
    dest = out / 'folded' / split / caseid
    dest.mkdir(parents=True, exist_ok=False)
    model, blocks, _ = load(out, caseid)
    ids = experiment.read(out / f'data/{split}_tokens.json')
    exact = experiment.read(experiment.REF / 'baseline_erf.json' if split=='test' else experiment.HELD / 'baseline_erf/result.json')
    rows = []
    start = time.monotonic()
    with torch.inference_mode():
        for index, tokens in enumerate(ids):
            encoded = experiment.encoding(tokens)
            logits = model(**encoded, use_cache=False).logits
            assert torch.isfinite(logits).all()
            count = len(tokens)-1
            loss = None if not count else float(torch.nn.functional.cross_entropy(
                logits[:,:-1,:].contiguous().view(-1,logits.shape[-1]), encoded['input_ids'][:,1:].contiguous().view(-1)))
            rows.append(dict(sample=index, scored_tokens=count, nll=loss,
                             last_top1=int(logits[0,-1].argmax())))
            if index % 400 == 0 or index == len(ids)-1:
                print(f'FOLDED {split}/{caseid} {index+1}/{len(ids)}', flush=True)
    scored = sum(r['scored_tokens'] for r in rows)
    mean = math.fsum(r['nll']*r['scored_tokens'] for r in rows if r['scored_tokens']) / scored
    ppl = math.exp(mean)
    audit = []
    for layer, block in enumerate(blocks):
        total_tokens = sum(map(len,ids))
        assert block.calls == len(ids) and block.tokens == total_tokens
        assert block.hermite.calls == len(ids)
        assert block.hermite.elements == total_tokens * block.hermite.channels
        assert block.audit_elements == total_tokens * 3072
        core_macs = 768*768 + 2*768*block.hermite.channels
        audit.append(dict(layer=layer, calls=block.calls, tokens=block.tokens,
                          hermite_elements=block.hermite.elements, affine_channels=block.affine_channels,
                          retained_hermite_channels=block.hermite.channels,
                          audit_original_input_min=block.audit_low, audit_original_input_max=block.audit_high,
                          actual_hermite_input_min=block.hermite.low, actual_hermite_input_max=block.hermite.high,
                          original_core_matrix_macs_per_token=2*768*3072,
                          folded_core_matrix_macs_per_token=core_macs,
                          additional_audit_matrix_macs_per_token=768*3072,
                          derived=block.derived))
    comparisons = {}
    for name in ['all_hermite', caseid]:
        reference = experiment.read(out / split / name / 'result.json')
        comparisons[name] = dict(ppl=reference['ppl'], ppl_delta=ppl-reference['ppl'],
                                 relative_ppl_pct=100*(ppl/reference['ppl']-1),
                                 last_top1_matches=sum(a['last_top1']==b['last_top1'] for a,b in zip(rows,reference['samples'])))
    result = dict(case=caseid, split=split, implementation='folded', ppl=ppl, mean_nll=mean,
                  relative_ppl_pct=100*(ppl/exact['ppl']-1),
                  matching_paragraphs=sum(a['last_top1']==b['last_top1'] for a,b in zip(rows,exact['samples'])),
                  paragraphs=len(ids), scored_tokens=scored, samples=rows, comparisons=comparisons,
                  elapsed_seconds_not_a_performance_benchmark=time.monotonic()-start,
                  layer_audit=audit, addendum_sha256=experiment.runner.sha(out/'folded/addendum.json'))
    experiment.save(dest/'result.json', result)
    saved = experiment.read(dest/'result.json')
    assert math.exp(math.fsum(r['nll']*r['scored_tokens'] for r in saved['samples'] if r['scored_tokens']) / saved['scored_tokens']) == saved['ppl']
    assert len(saved['samples']) == len(ids) == exact['paragraphs']
    assert [r['scored_tokens'] for r in saved['samples']] == [len(tokens)-1 for tokens in ids]
    experiment.assets(out)
    experiment.save(dest/'validation.json', dict(passed=True, full_losses_recomputed=True,
                    audit_only_all_channel_domain_checked=True, all_layer_call_and_operation_counts_checked=True,
                    result_sha256=experiment.runner.sha(dest/'result.json'),
                    no_bitwise_unfolded_equivalence_claim=True, no_speedup_claim=True))
    print(f'FOLDED COMPLETE {split}/{caseid}: PPL={ppl}', flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['prepare','probe','evaluate'])
    parser.add_argument('output', type=Path)
    parser.add_argument('--case', choices=CASES)
    parser.add_argument('--split', choices=['test','validation'])
    args = parser.parse_args()
    out = args.output.resolve()
    if args.action == 'prepare': prepare(out)
    elif args.action == 'probe': probe(out)
    else:
        assert args.case and args.split
        evaluate(out, args.case, args.split)


if __name__ == '__main__':
    main()
