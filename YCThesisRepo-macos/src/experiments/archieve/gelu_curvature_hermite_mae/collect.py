"""Collect unchanged GPT-2 pre-GELU activations; local files only, resumable."""
import argparse
import hashlib
import importlib.metadata
import json
import platform
import random
import resource
import sys
import time
from pathlib import Path

import numpy as np
import torch
from transformers import GPT2LMHeadModel, GPT2Tokenizer

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / 'results/gelu_curvature_hermite_mae/2026-09-09'
DATA = ROOT / 'reference/zk-gelu-research-hermiteLUT-main/dataset/wikitext-2-raw-v1/wikitext-2-raw/wiki.test.raw'


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def save(path, obj):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + '\n')
    tmp.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--limit', type=int, default=100)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    eligible, article, headings = [], None, []
    for line_number, line in enumerate(DATA.read_text().splitlines(), 1):
        text = line.strip()
        if not text:
            continue
        if text.startswith('=') and text.endswith('='):
            # A top-level WikiText heading has exactly one leading '='.
            level = len(text) - len(text.lstrip('='))
            # This corpus uses spaces between repeated '=' characters.
            prefix = text.split(next(c for c in text if c not in '= '), 1)[0]
            level = prefix.count('=')
            headings = [h for h in headings if h['level'] < level]
            headings.append({'line_number': line_number, 'text': text, 'level': level})
            if level == 1:
                article = {'id': f'article_line_{line_number}', 'title': text, 'line_number': line_number}
            continue
        if article is None:
            raise ValueError(f'No article identity for line {line_number}')
        eligible.append({'line_number': line_number, 'text': text, 'article': article.copy(), 'headings': headings.copy()})
    if len(eligible) < 100:
        raise ValueError('Fewer than 100 eligible lines')
    selected_lines = random.Random(42).sample([p['line_number'] for p in eligible], 100)
    selected = [p for p in eligible if p['line_number'] in selected_lines]
    cache = Path.home() / '.cache/huggingface/hub/models--gpt2'
    revision = (cache / 'refs/main').read_text().strip()
    snapshot = cache / 'snapshots' / revision
    torch.set_num_threads(4)
    torch.manual_seed(42)
    torch.use_deterministic_algorithms(True)
    tokenizer = GPT2Tokenizer.from_pretrained(snapshot, local_files_only=True)
    tokenizer.truncation_side = 'right'
    model = GPT2LMHeadModel.from_pretrained(snapshot, local_files_only=True, dtype=torch.float32,
                                          attn_implementation='eager').cpu().eval()
    model.config.use_cache = False
    assert len(model.transformer.h) == 12
    assert model.config.activation_function == 'gelu_new'
    acts = [b.mlp.act for b in model.transformer.h]
    assert all(type(a).__name__ == 'NewGELUActivation' for a in acts)
    for i, p in enumerate(selected):
        p['sample_id'] = i
        ids = tokenizer(p['text'], truncation=True, max_length=256, add_special_tokens=False)['input_ids']
        assert 0 < len(ids) <= 256
        p['token_ids'] = ids
        p['effective_length'] = len(ids)
        p['raw_path'] = f'raw/sample_{i:03d}.npz'
    manifest = {
        'status': 'collecting', 'spec': 'docs/research/2026-09-09-gelu-curvature-hermite-mae-spec.md',
        'spec_sha256': sha(ROOT / 'docs/research/2026-09-09-gelu-curvature-hermite-mae-spec.md'),
        'dataset': str(DATA), 'dataset_sha256': sha(DATA), 'eligible_lines': len(eligible),
        'random_seed': 42, 'draw_order_line_numbers': selected_lines, 'samples': selected,
        'model': 'gpt2', 'revision': revision, 'snapshot': str(snapshot),
        'model_files_sha256': {p.name: sha(p) for p in snapshot.iterdir() if p.is_file()},
        'device': 'cpu', 'dtype': 'float32', 'threads': 4, 'attention': 'eager',
        'eval': True, 'gradients': False, 'use_cache': False, 'activation_function': model.config.activation_function,
        'activation_classes': [type(a).__name__ for a in acts], 'activation_replaced': False,
        'raw_layout': 'npz layer_00..layer_11; each float32 array [token_position, channel]; no padding',
        'versions': {k: importlib.metadata.version(k) for k in ['torch', 'transformers', 'numpy', 'mpmath', 'matplotlib', 'safetensors']},
        'python': sys.version, 'platform': platform.platform(),
        'settings': {'h': '0.25', 'range': ['-64', '64'], 'intervals': 512, 'dps': 80, 'check_dps': 160,
                     'min_inputs': 100, 'min_paragraphs': 10, 'sample_count': 100, 'max_tokens': 256},
    }
    path = OUT / 'manifest.json'
    if path.exists():
        previous = json.loads(path.read_text())
        for key in ['dataset_sha256', 'samples', 'model_files_sha256', 'versions', 'settings']:
            assert previous[key] == manifest[key], f'Resume mismatch: {key}'
        manifest['collection'] = previous.get('collection', [])
    else:
        manifest['collection'] = []
    save(path, manifest)
    captured = {}
    def hook(layer):
        def capture(module, inputs):
            assert layer not in captured
            arr = inputs[0].detach().cpu().numpy()[0].copy()
            if not np.isfinite(arr).all():
                bad = np.argwhere(~np.isfinite(arr))[0].tolist()
                raise ValueError(f'Non-finite input: sample={sample_id}, layer={layer}, token/channel={bad}')
            captured[layer] = arr
        return capture
    handles = [act.register_forward_pre_hook(hook(i)) for i, act in enumerate(acts)]
    (OUT / 'raw').mkdir(exist_ok=True)
    try:
        for p in selected[:args.limit]:
            sample_id = p['sample_id']
            dest = OUT / p['raw_path']
            done = next((v for v in manifest['collection'] if v['sample_id'] == sample_id), None)
            if done and dest.exists():
                assert sha(dest) == done['sha256']
                continue
            captured.clear()
            start = time.perf_counter()
            with torch.inference_mode():
                model(torch.tensor([p['token_ids']], dtype=torch.long))
            assert set(captured) == set(range(12))
            assert all(a.shape == (p['effective_length'], 3072) for a in captured.values())
            assert all(b.mlp.act is acts[i] for i, b in enumerate(model.transformer.h))
            np.savez(dest, **{f'layer_{i:02d}': captured[i] for i in range(12)})
            row = {'sample_id': sample_id, 'seconds': time.perf_counter() - start,
                   'inputs': sum(a.size for a in captured.values()), 'bytes': dest.stat().st_size,
                   'sha256': sha(dest), 'peak_rss_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
            manifest['collection'].append(row)
            save(path, manifest)
            print(json.dumps(row), flush=True)
    finally:
        for handle in handles:
            handle.remove()
    manifest['status'] = 'inputs_complete' if len(manifest['collection']) == 100 else 'pilot_inputs_complete'
    save(path, manifest)


if __name__ == '__main__':
    main()
