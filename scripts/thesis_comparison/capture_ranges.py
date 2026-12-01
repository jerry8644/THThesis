"""Capture exact-erf GPT-2 GELU and unmasked, max-shifted attention inputs.

The original attention implementation is reproduced operation for operation;
all archived paragraph losses/top1 values must match before accepting ranges.
No approximation or parameter selection occurs in this pass.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import transformers.models.gpt2.modeling_gpt2 as gpt
from transformers import GPT2LMHeadModel

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts/gelu_refine'))
import run as reference


def main(out):
    out.mkdir(parents=True, exist_ok=False)
    ref = reference.DEFAULT_REFERENCE
    manifest = json.loads((ref/'manifest.json').read_text())
    hashes = json.loads((ref/'artifact_hashes.json').read_text())
    for name in ['token_ids.json', 'baseline_erf.json']:
        assert reference.sha(ref/name) == hashes[name]
    path = reference.verified_model_path(manifest)
    ids = json.loads((ref/'token_ids.json').read_text())
    old = json.loads((ref/'baseline_erf.json').read_text())['samples']
    chosen = next(i for i, v in enumerate(ids) if len(v) == 64)
    reference.save(out/'plan.json', dict(model_files=manifest['model_files'],
        tokens_sha256=reference.sha(ref/'token_ids.json'), source_sha256=reference.sha(Path(__file__)),
        paragraphs=len(ids), proof_sample=chosen, threads=4,
        exp_domain='unmasked attention scores minus per-row unmasked maximum',
        reference='exact erf GELU; original float32 attention',
        inference_purpose='range capture and exact baseline replay only'))
    torch.set_num_threads(4)
    torch.manual_seed(0)
    torch.use_deterministic_algorithms(True)
    model = GPT2LMHeadModel.from_pretrained(path, local_files_only=True, attn_implementation='eager').eval()
    model.requires_grad_(False)
    stats = {kind: [dict(min=float('inf'), max=-float('inf'), count=0) for _ in range(12)]
             for kind in ['gelu', 'exp']}
    sample = {}
    current = 0

    def collect(kind, layer, values):
        s = stats[kind][layer]
        s['min'] = min(s['min'], float(values.min()))
        s['max'] = max(s['max'], float(values.max()))
        s['count'] += values.numel()

    handles = []
    for layer, block in enumerate(model.transformer.h):
        block.mlp.act = torch.nn.GELU(approximate='none')
        def hook(module, args, result, layer=layer):
            x = args[0]
            collect('gelu', layer, x)
            if current == chosen:
                sample[f'gelu_{layer}'] = x.numpy().copy()
        handles.append(block.mlp.act.register_forward_hook(hook))
    original = gpt.eager_attention_forward

    def attention(module, query, key, value, attention_mask, scaling=None, dropout=0.0, **kwargs):
        if scaling is None:
            scaling = query.size(-1) ** -0.5
        scores = torch.matmul(query, key.transpose(-1, -2)) * scaling
        if attention_mask is not None:
            scores = scores + attention_mask
            valid = (attention_mask == 0).expand_as(scores)
        else:
            valid = torch.ones_like(scores, dtype=torch.bool)
        assert valid.any(-1).all()
        maximum = scores.masked_fill(~valid, -torch.inf).max(-1, keepdim=True).values
        shifted = scores.double() - maximum.double()
        collect('exp', module.layer_idx, shifted[valid])
        if current == chosen:
            sample[f'scores_{module.layer_idx}'] = scores.numpy().copy()
            sample[f'valid_{module.layer_idx}'] = valid.numpy().copy()
        weights = torch.nn.functional.softmax(scores, dim=-1).type(value.dtype)
        weights = torch.nn.functional.dropout(weights, p=dropout, training=module.training)
        return torch.matmul(weights, value).transpose(1, 2), weights

    gpt.eager_attention_forward = attention
    rows = []
    try:
        with torch.inference_mode():
            for current, token in enumerate(ids):
                x = torch.tensor([token])
                logits = model(input_ids=x, attention_mask=torch.ones_like(x), use_cache=False).logits[0]
                loss = float(torch.nn.functional.cross_entropy(logits[:-1], x[0, 1:])) if len(token)>1 else 0.0
                previous = old[current]
                if len(token)>1:
                    assert loss == previous['nll'], (current, loss, previous['nll'])
                assert int(logits[-1].argmax()) == previous['last_top1'], current
                rows.append(dict(sample=current, tokens=len(token), loss=loss, matched=True))
                if (current+1)%100 == 0:
                    print(f'range capture {current+1}/{len(ids)}', flush=True)
    finally:
        gpt.eager_attention_forward = original
        for h in handles:
            h.remove()
    np.savez_compressed(out/'proof_sample.npz', **sample)
    reference.save(out/'replay.json', rows)
    reference.save(out/'ranges.json', dict(layers=stats, global_ranges={
        kind: dict(min=min(s['min'] for s in group), max=max(s['max'] for s in group),
                   count=sum(s['count'] for s in group)) for kind, group in stats.items()},
        paragraphs=len(rows), all_baseline_losses_and_top1_matched=True,
        sample_sha256=reference.sha(out/'proof_sample.npz')))
    print(json.dumps(json.loads((out/'ranges.json').read_text())['global_ranges']), flush=True)


if __name__ == '__main__':
    p=argparse.ArgumentParser();p.add_argument('output', type=Path)
    main(p.parse_args().output)
