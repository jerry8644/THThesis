"""Run the full local GPT-2/WikiText-2 experiment, with restartable conditions."""
import argparse
import csv
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import sys
import time
import traceback

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from huggingface_hub import snapshot_download
from core import BoundedGELU, windows, conditions, assigned_conditions, condition_id, relative_ppl
from native import build_info

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / 'reference/zk-gelu-research-hermiteLUT-main/dataset/wikitext-2-raw-v1/wikitext-2-raw/wiki.test.raw'
SPEC = ROOT / 'docs/research/2026-09-15-gpt2-gelu-bounded-error-spec.md'
DEFAULT_EPSILONS = [1e-6, 1e-5, 1e-4, 1e-3, 1e-2]


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def save(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    temporary.replace(path)


def progress(out, **values):
    values['updated_at'] = time.strftime('%Y-%m-%dT%H:%M:%S%z')
    save(out / 'status.json', values)
    print(json.dumps(values, ensure_ascii=False), flush=True)


@torch.inference_mode()
def evaluate(model, ids, spans, wrappers, reference_top, out, label, device):
    started = time.monotonic()
    nll, count, matched = 0.0, 0, 0
    top_parts, nll_parts = [], []
    for window in spans:
        for wrapper in wrappers:
            wrapper.window = window.index
        inputs = torch.tensor(ids[window.begin:window.end], device=device).unsqueeze(0)
        # Skip LM-head calculations for overlapping, already scored context.
        hidden = model.transformer(input_ids=inputs, use_cache=False).last_hidden_state
        offset = window.first_target - window.begin - 1
        logits = model.lm_head(hidden[:, offset:-1, :])[0].cpu()
        targets = torch.tensor(ids[window.first_target:window.end], dtype=torch.long)
        # float64 logsumexp and accumulation; all model calculations are float32.
        # Chunking avoids retaining a full double-precision vocabulary matrix.
        local_nll = 0.0
        for start in range(0, targets.numel(), 64):
            scores = logits[start:start+64].double()
            gold = targets[start:start+64]
            losses = torch.logsumexp(scores, dim=-1) - scores.gather(1, gold[:, None]).squeeze(1)
            local_nll += losses.sum().item()
        top = logits.argmax(dim=-1).numpy()  # first / lowest index wins ties
        if reference_top is not None:
            matched += int(np.count_nonzero(top == reference_top[count:count + len(top)]))
        top_parts.append(top)
        nll_parts.append(local_nll)
        count += len(top)
        nll = math.fsum(nll_parts)
        if window.index % 20 == 0 or window == spans[-1]:
            progress(out, state='running', condition=label, window=window.index+1,
                     windows=len(spans), scored_positions=count,
                     elapsed_seconds=time.monotonic()-started)
    expected_elements = sum(w.end-w.begin for w in spans) * model.config.n_inner if model.config.n_inner else sum(w.end-w.begin for w in spans) * (4 * model.config.n_embd)
    audits = []
    for wrapper in wrappers:
        stat = dict(wrapper.stats, layer=wrapper.layer)
        if stat['calls'] != len(spans) or stat['elements'] != expected_elements:
            raise AssertionError('Not every layer/position was perturbed exactly once')
        stat['zero_error_fraction'] = stat['zero_elements']/stat['elements']
        audits.append(stat)
    if count != len(ids)-1:
        raise AssertionError('Target coverage is incomplete or duplicated')
    result = dict(nll_sum=nll, count=count, ppl=math.exp(nll/count),
                  match_count=matched if reference_top is not None else count,
                  top1_match_pct=100*matched/count if reference_top is not None else 100.0,
                  elapsed_seconds=time.monotonic()-started, layer_audits=audits,
                  max_actual_local_error=max((s['max_actual_error'] for s in audits), default=0),
                  zero_error_fraction=(sum(s['zero_elements'] for s in audits)/sum(s['elements'] for s in audits)) if audits else None,
                  window_nll_sums=nll_parts)
    result['max_actual_local_error_components'] = list(max(
        ((s['max_actual_error'], s['max_actual_error_residual']) for s in audits), default=(0.0, 0.0)))
    return result, np.concatenate(top_parts)


def write_reports(out, manifest):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rows = [json.loads((out / 'conditions' / (condition_id(*c)+'.json')).read_text())
            for c in conditions(manifest['epsilons'])
            if (out / 'conditions' / (condition_id(*c)+'.json')).exists()]
    fields = ['epsilon', 'mode', 'seed', 'ppl_relative_change_pct', 'top1_match_pct']
    with (out / 'results.csv').open('w') as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        writer.writeheader(); writer.writerows(rows)
    summary = []
    for epsilon in manifest['epsilons']:
        group = [r for r in rows if r['epsilon'] == epsilon and r['mode'] == 'random']
        if len(group) != 10:
            continue
        entry = dict(epsilon=epsilon, repeats=10)
        for metric in fields[-2:]:
            values = np.array([r[metric] for r in group])
            entry[metric] = dict(mean=float(values.mean()), sample_std=float(values.std(ddof=1)),
                                 min=float(values.min()), max=float(values.max()))
        summary.append(entry)
    save(out / 'random_summary.json', summary)
    for metric, title, zero in [('ppl_relative_change_pct', 'PPL relative change (%)', 0),
                                ('top1_match_pct', 'Top1 Match (%)', 100)]:
        fig, ax = plt.subplots(figsize=(8, 5))
        for mode in ('positive', 'negative'):
            selected = [r for r in rows if r['mode'] == mode]
            ax.plot([r['epsilon'] for r in selected], [r[metric] for r in selected], 'o-', label=mode)
        if summary:
            ax.errorbar([s['epsilon'] for s in summary], [s[metric]['mean'] for s in summary],
                        yerr=[s[metric]['sample_std'] for s in summary], fmt='o-', capsize=4,
                        label='random mean ± sample SD (10 seeds)')
        ax.axhline(zero, color='gray', ls=':', label='epsilon = 0 reference')
        ax.set(xscale='log', xlabel='Local absolute error bound (epsilon)', ylabel=title,
               title=title + (' — smoke test only' if manifest['smoke_tokens'] else ''))
        ax.legend(); ax.grid(alpha=.2); fig.tight_layout()
        fig.savefig(out / (metric+'.png'), dpi=180)
        fig.savefig(out / (metric+'.svg')); plt.close(fig)
    lines = ['# GPT-2 bounded GELU error results', '',
             'SMOKE TEST ONLY' if manifest['smoke_tokens'] else 'Full WikiText-2 test set; all 12 layers.', '',
             f'Completed conditions: {len(rows)} / {manifest.get("condition_count", 1+12*len(manifest["epsilons"]))}.',
             f'Partition: {manifest.get("shard_index", "combined")} / {manifest.get("shard_count", 1)}.',
             f'Valid target positions per condition: {manifest["valid_positions"]}.', '',
             '| epsilon | mode | seed | PPL relative change (%) | Top1 Match (%) |',
             '|---|---|---|---|---|']
    lines += [f'| {r["epsilon"]:g} | {r["mode"]} | {r["seed"] if r["seed"] is not None else "—"} | {r["ppl_relative_change_pct"]:+.9f} | {r["top1_match_pct"]:.9f} |' for r in rows]
    lines += ['', 'Random mean, sample SD (ddof=1), minimum and maximum: `random_summary.json`.',
              'Raw PPL, NLL sums and exhaustive per-layer error audits: `conditions/*.json`.',
              'These measurements cover the tested directions only; they are not worst-case guarantees.',
              'No PPL/Top1 pass threshold is imposed. Additional epsilon points require inspection of these results.']
    (out / 'REPORT.md').write_text('\n'.join(lines)+'\n')
    return rows


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--device', choices=['cpu', 'mps'], default='mps')
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--epsilons', type=float, nargs='+', default=DEFAULT_EPSILONS)
    p.add_argument('--smoke-tokens', type=int, default=0, help='Validation only, never a formal result')
    p.add_argument('--resume', action='store_true')
    p.add_argument('--shard-count', type=int, default=1)
    p.add_argument('--shard-index', type=int, default=0)
    args = p.parse_args()
    if sorted(set(args.epsilons)) != args.epsilons or any(not math.isfinite(e) or e <= 0 for e in args.epsilons):
        p.error('epsilons must be finite, positive, unique and increasing')
    if args.smoke_tokens and args.smoke_tokens < 2:
        p.error('smoke-tokens must be zero or >= 2')
    if not 1 <= args.shard_count <= 60 or not 0 <= args.shard_index < args.shard_count:
        p.error('invalid shard-index / shard-count')
    schedule = assigned_conditions(args.epsilons, args.shard_index, args.shard_count)
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=args.resume)
    (out / 'conditions').mkdir(exist_ok=True)
    torch.set_num_threads(args.threads)
    torch.manual_seed(0)
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision('highest')
    model_path = Path(snapshot_download('gpt2', local_files_only=True))
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(model_path, local_files_only=True,
                dtype=torch.float32, attn_implementation='eager').to(args.device).eval()
    model.requires_grad_(False)
    if len(model.transformer.h) != 12 or model.config.activation_function != 'gelu_new':
        raise AssertionError('Expected 12-layer GPT-2 gelu_new')
    ids = tokenizer(DATA.read_bytes().decode('utf-8'), add_special_tokens=False, truncation=False)['input_ids']
    if args.smoke_tokens:
        ids = ids[:args.smoke_tokens]
    spans = list(windows(len(ids)))
    manifest = dict(model='gpt2', model_revision=model_path.name,
        model_files={f.name: sha(f) for f in sorted(model_path.iterdir()) if f.is_file()},
        dataset=str(DATA), dataset_sha256=sha(DATA), spec_sha256=sha(SPEC),
        source_sha256={f.name: sha(f) for f in sorted(Path(__file__).parent.iterdir()) if f.suffix in ('.py', '.cpp')},
        bounded_add_backend=build_info(),
        tokens_sha256=hashlib.sha256(np.array(ids, dtype=np.int64).tobytes()).hexdigest(),
        token_count=len(ids), valid_positions=len(ids)-1, window_count=len(spans),
        context=1024, stride=512, add_special_tokens=False, truncation=False,
        smoke_tokens=args.smoke_tokens, epsilons=args.epsilons, seeds=list(range(10)),
        shard_index=args.shard_index, shard_count=args.shard_count, condition_count=len(schedule),
        assigned_conditions=[condition_id(*c) for c in schedule],
        random_algorithm='NumPy PCG64 SeedSequence([replicate, window_index, layer]); C-order position/channel',
        device=args.device, dtype='float32', audit_dtype='CPU float64 with error-free TwoSum residual', attention='eager',
        threads=args.threads, deterministic_algorithms=True, use_cache=False,
        activation_classes=[type(b.mlp.act).__name__ for b in model.transformer.h],
        platform=platform.platform(), processor=platform.processor(), python=sys.version,
        packages={name: importlib.metadata.version(name) for name in ['torch','transformers','numpy','tokenizers','huggingface-hub','matplotlib']},
        environment={k: os.environ.get(k) for k in ['PYTORCH_ENABLE_MPS_FALLBACK','PYTORCH_MPS_FAST_MATH','OMP_NUM_THREADS']})
    if (out / 'manifest.json').exists():
        if json.loads((out / 'manifest.json').read_text()) != manifest:
            raise RuntimeError('Resume settings/source/data/model differ from saved manifest')
    else:
        save(out / 'manifest.json', manifest)
        np.save(out / 'token_ids.npy', np.array(ids, dtype=np.int64))
        save(out / 'windows.json', [vars(w) for w in spans])
    try:
        reference_path = out / 'reference.json'
        if reference_path.exists():
            reference = json.loads(reference_path.read_text())
            reference_top = np.load(out / 'reference_top1.npy')
        else:
            reference, reference_top = evaluate(model, ids, spans, [], None, out, 'reference', args.device)
            np.save(out / 'reference_top1.npy', reference_top)
            save(reference_path, reference)
        wrappers = []
        for i, block in enumerate(model.transformer.h):
            wrapper = BoundedGELU(block.mlp.act, i)
            block.mlp.act = wrapper
            wrappers.append(wrapper)
        for epsilon, mode, seed in schedule:
            label = condition_id(epsilon, mode, seed)
            target = out / 'conditions' / (label+'.json')
            if target.exists():
                saved = json.loads(target.read_text())
                if epsilon == 0 and not saved.get('zero_validation_passed'):
                    raise AssertionError('Cannot resume without zero-error validation')
                continue
            for wrapper in wrappers:
                wrapper.configure(epsilon, mode, seed)
            result, top = evaluate(model, ids, spans, wrappers, reference_top, out, label, args.device)
            result.update(epsilon=epsilon, mode=mode, seed=seed,
                          ppl_relative_change_pct=relative_ppl(result['nll_sum'], reference['nll_sum'], result['count']))
            if epsilon == 0:
                if result['nll_sum'] != reference['nll_sum'] or not np.array_equal(top, reference_top):
                    raise AssertionError('Zero-error gate failed: stop before nonzero conditions')
                result['zero_validation_passed'] = True
            save(target, result)
            progress(out, state='condition_complete', condition=label,
                     ppl_relative_change_pct=result['ppl_relative_change_pct'], top1_match_pct=result['top1_match_pct'])
        rows = write_reports(out, manifest)
        if len(rows) != len(schedule):
            raise AssertionError('Missing conditions')
        save(out / 'artifact_hashes.json', {str(f.relative_to(out)): sha(f) for f in sorted(out.rglob('*'))
             if f.is_file() and f.name not in ('artifact_hashes.json','status.json','run.log')})
        progress(out, state='completed', completed_conditions=len(rows), smoke_only=bool(args.smoke_tokens))
    except BaseException as exc:
        progress(out, state='failed', error=str(exc), traceback=traceback.format_exc())
        raise


if __name__ == '__main__':
    main()
