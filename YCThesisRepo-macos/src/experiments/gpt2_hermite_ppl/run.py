"""Paired full-test GPT-2 perplexity for unquantized erf Hermite step sizes."""
import argparse
import csv
import hashlib
import importlib.util
import importlib.metadata
import json
import math
from pathlib import Path
import sys

import numpy as np
import torch
from huggingface_hub import snapshot_download
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE.parent / 'gpt2_gelu_bounded_error_fast'))


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


evaluation = load('ppl_evaluation', HERE.parent / 'gpt2_gelu_bounded_error_fast/run.py')
hermite = load('hermite_activation', HERE.parent / 'gpt2_hermite_propagated/run.py')


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--smoke-tokens', type=int, default=0)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=args.resume)
    torch.set_num_threads(4)
    torch.manual_seed(0)
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision('highest')
    device = 'mps'
    model_path = Path(snapshot_download('gpt2', local_files_only=True))
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(model_path, local_files_only=True,
        dtype=torch.float32, attn_implementation='eager').to(device).eval()
    model.requires_grad_(False)
    assert len(model.transformer.h) == 12 and model.config.activation_function == 'gelu_new'
    ids = tokenizer(evaluation.DATA.read_text(), add_special_tokens=False, truncation=False)['input_ids']
    if args.smoke_tokens:
        ids = ids[:args.smoke_tokens]
    spans = list(evaluation.windows(len(ids)))
    # Each predictable token must appear exactly once, including the final short window.
    assert [w.first_target for w in spans] == [1] + [w.end for w in spans[:-1]]
    assert sum(w.end - w.first_target for w in spans) == len(ids) - 1
    manifest = dict(model_revision=model_path.name,
        model_files={p.name: evaluation.sha(p) for p in model_path.iterdir() if p.is_file()},
        dataset=str(evaluation.DATA), dataset_sha256=evaluation.sha(evaluation.DATA),
        tokens_sha256=hashlib.sha256(np.array(ids, dtype=np.int64).tobytes()).hexdigest(),
        token_count=len(ids), valid_positions=len(ids)-1, window_count=len(spans),
        context=1024, stride=512, device=device, dtype='float32', nll_dtype='CPU float64',
        attention='eager', threads=4, use_cache=False, smoke_tokens=args.smoke_tokens,
        target='erf GELU', steps=[1, .5, .25], range=[-64,64], quantization=False,
        source_sha256={str(p): evaluation.sha(p) for p in
            [Path(__file__), Path(evaluation.__file__), Path(hermite.__file__),
             HERE.parent/'gpt2_gelu_bounded_error_fast/core.py']},
        packages={p: importlib.metadata.version(p) for p in ['torch','transformers','numpy','mpmath','tokenizers']})
    if (out/'manifest.json').exists():
        assert json.loads((out/'manifest.json').read_text()) == manifest, 'Resume identity mismatch'
    else:
        evaluation.save(out/'manifest.json', manifest)
        np.save(out/'token_ids.npy', np.array(ids, dtype=np.int64))
        evaluation.save(out/'windows.json', [vars(w) for w in spans])
    original = [b.mlp.act for b in model.transformer.h]
    results = []
    for label, h in [('original_tanh', None), ('exact_erf', None), ('hermite_h1',1.0),
                     ('hermite_h0.5',.5), ('hermite_h0.25',.25)]:
        destination = out/(label+'.json')
        if destination.exists():
            results.append(json.loads(destination.read_text()))
            continue
        validation = None
        if h is not None:
            act = hermite.HermiteGELU(h=h, target='erf')
            validation = hermite.validate_formula(act)
            np.save(out/(label+'_coefficients.npy'), act.coefficients.numpy())
            act = act.to(device)
        elif label == 'exact_erf':
            act = torch.nn.GELU(approximate='none').to(device)
        calls = [0]*12
        elements = [0]*12
        def hook(i):
            def record(module, inputs, output):
                calls[i] += 1
                elements[i] += output.numel()
            return record
        handles = []
        for i, block in enumerate(model.transformer.h):
            # Distinct module objects give unambiguous per-layer call audits.
            if h is not None:
                import copy
                block.mlp.act = copy.deepcopy(act)
            elif label == 'exact_erf':
                block.mlp.act = torch.nn.GELU(approximate='none').to(device)
            else:
                block.mlp.act = original[i]
            handles.append(block.mlp.act.register_forward_hook(hook(i)))
        reference_top = None if label == 'original_tanh' else np.load(out/'original_tanh_top1.npy')
        result, top = evaluation.evaluate(model, ids, spans, [], reference_top, out, label, device)
        for handle in handles:
            handle.remove()
        assert calls == [len(spans)]*12
        assert elements == [sum(w.end-w.begin for w in spans)*3072]*12
        result.update(condition=label, h=h, formula_validation=validation,
                      activation_calls=calls, activation_elements=elements)
        np.save(out/(label+'_top1.npy'), top)
        evaluation.save(destination, result)
        results.append(result)
        print(f"Completed {label}: PPL={result['ppl']:.12f}", flush=True)
    baseline, erf = results[:2]
    rows = []
    for result in results:
        row = {k: result[k] for k in ['condition','h','ppl','count','nll_sum','top1_match_pct']}
        for name, ref in [('original',baseline), ('exact_erf',erf)]:
            row['delta_ppl_vs_'+name] = result['ppl']-ref['ppl']
            row['delta_pct_vs_'+name] = 100*math.expm1((result['nll_sum']-ref['nll_sum'])/result['count'])
        rows.append(row)
    with (out/'results.csv').open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    evaluation.save(out/'results.json', rows)
    lines = ['# GPT-2 Hermite PPL', '',
        'SMOKE ONLY' if args.smoke_tokens else 'Full WikiText-2 raw test; all 12 activations replaced.',
        f"Scored tokens: {len(ids)-1}; context 1024, stride 512; float32 model, float64 NLL.", '',
        '| Condition | PPL | ΔPPL vs original | Δ% vs original | ΔPPL vs exact erf |',
        '|---|---:|---:|---:|---:|']
    for r in rows:
        lines.append(f"| {r['condition']} | {r['ppl']:.9f} | {r['delta_ppl_vs_original']:+.9f} | {r['delta_pct_vs_original']:+.9f}% | {r['delta_ppl_vs_exact_erf']:+.9f} |")
    lines += ['', 'Original GPT-2 uses tanh GELU. Hermite approximates erf GELU without integer quantization.',
              'The exact-erf reference separates target-function changes from interpolation changes.',
              'All local inputs are range-checked; no clipping or fallback. Lower PPL is better.']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n')
    evaluation.progress(out, state='completed', conditions=len(rows), smoke_only=bool(args.smoke_tokens))


if __name__ == '__main__':
    main()
