"""Count every actual GPT-2 GELU input for existing B0, B1, and I2 runs."""
import argparse
import csv
import ctypes
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import snapshot_download
from transformers import GPT2LMHeadModel

import run as helpers

ROOT = helpers.ROOT
REF = helpers.DEFAULT_REFERENCE
VARIANTS = {
    'B0': None,
    'B1': ROOT / 'output/gelu-h2-refined-center-2026-10-05',
    'I2': ROOT / 'output/gelu-overview-parent-comparison-2026-10-06/experiments/I2',
}


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def bin_indices(values, nodes):
    indices = np.searchsorted(nodes, values, side='right') - 1
    # Only the last interval is closed on both ends.
    indices = np.minimum(indices, len(nodes) - 2)
    assert np.all((values >= nodes[0]) & (values <= nodes[-1]))
    return indices


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    out = args.output.resolve()
    if out.exists():
        assert not any(out.iterdir()), 'Use a new or empty output directory'
    else:
        out.mkdir(parents=True)
    started = time.monotonic()
    source_hashes = {}

    def verify(path, digest):
        assert helpers.sha(path) == digest, str(path)
        source_hashes[str(path)] = digest

    ref_manifest = json.loads((REF / 'manifest.json').read_text())
    hashes = json.loads((REF / 'artifact_hashes.json').read_text())
    for name in ['token_ids.json', 'h2.json', 'run_model.py']:
        verify(REF / name, hashes[name])
    verify(Path(ref_manifest['dataset_path']), ref_manifest['dataset_sha256'])
    modelpath = Path(snapshot_download('gpt2', local_files_only=True))
    assert modelpath.name == ref_manifest['model_revision']
    for name, digest in ref_manifest['model_files'].items():
        verify(modelpath / name, digest)
    assert torch.__version__ == ref_manifest['torch']
    assert __import__('transformers').__version__ == ref_manifest['transformers']
    ids = json.loads((REF / 'token_ids.json').read_text())
    total_tokens = sum(map(len, ids))
    assert len(ids) == 2185 and total_tokens == 115896
    values_per_layer = total_tokens * 3072
    source = helpers.load_module(REF / 'run_model.py', 'original_reference')
    configs = {}
    for name, directory in VARIANTS.items():
        if directory is None:
            nodes = helpers.grid(2, [])
            coeff = helpers.coefficients(nodes, source)
            saved = json.loads((REF / 'h2.json').read_text())
            library_path = VARIANTS['B1'] / 'hermite.dylib'
        else:
            artifact_hashes = json.loads((directory / 'artifact_hashes.json').read_text())
            for filename in ['coefficients.npz', 'refined.json', 'manifest.json', 'hermite.dylib']:
                verify(directory / filename, artifact_hashes[filename])
            manifest = json.loads((directory / 'manifest.json').read_text())
            assert manifest['status'] == 'complete'
            with np.load(directory / 'coefficients.npz') as arrays:
                nodes = arrays['nodes'].copy()
                coeff = arrays['values'].copy(), arrays['cell_slopes'].copy()
            assert np.array_equal(nodes, manifest['table_nodes'])
            saved = json.loads((directory / 'refined.json').read_text())
            library_path = directory / 'hermite.dylib'
        lib = ctypes.CDLL(str(library_path))
        lib.hermite.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t,
                               ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                               ctypes.c_int, ctypes.c_void_p]
        lib.hermite.restype = ctypes.c_int
        configs[name] = nodes, coeff, saved, lib
    assert np.array_equal(configs['B1'][0], helpers.grid(2, ['-2:0:1', '0:2:1']))
    assert np.array_equal(configs['I2'][0], helpers.grid(2, ['-4:-2:1']))
    common_nodes = np.unique(np.concatenate([c[0] for c in configs.values()]))
    # Verify exact boundary ownership with a separate NumPy histogram.
    probes = np.concatenate([common_nodes.astype(np.float32),
                             np.nextafter(common_nodes.astype(np.float32), -np.inf),
                             np.nextafter(common_nodes.astype(np.float32), np.inf)])
    probes = probes[(probes >= -64) & (probes <= 64)]
    assert np.array_equal(np.bincount(bin_indices(probes, common_nodes),
                                     minlength=len(common_nodes) - 1),
                          np.histogram(probes, common_nodes)[0])
    torch.set_num_threads(4)
    torch.manual_seed(0)
    torch.use_deterministic_algorithms(True)
    model = GPT2LMHeadModel.from_pretrained(modelpath, local_files_only=True,
                                           attn_implementation='eager').eval()
    model.requires_grad_(False)
    assert len(model.transformer.h) == 12
    results, all_rows, total_rows, common_rows = {}, [], [], []
    for name, (nodes, coeff, saved, lib) in configs.items():
        phase_start = time.monotonic()

        class Count(helpers.Hermite):
            def __init__(self):
                super().__init__(nodes, *coeff, lib)
                self.counts = np.zeros(len(common_nodes) - 1, dtype=np.int64)

            def forward(self, x):
                flat = x.contiguous().numpy().reshape(-1)
                assert x.shape[-1] == 3072
                counts = np.bincount(bin_indices(flat, common_nodes),
                                     minlength=len(common_nodes) - 1)
                if self.calls in [0, len(ids) - 1]:
                    assert np.array_equal(counts, np.histogram(flat, common_nodes)[0])
                self.counts += counts
                return super().forward(x)

        acts = [Count() for _ in range(12)]
        for block, act in zip(model.transformer.h, acts):
            block.mlp.act = act
        max_nll_difference = 0.
        with torch.inference_mode():
            for sample, tokens in enumerate(ids):
                x = torch.tensor([tokens])
                logits = model(input_ids=x, attention_mask=torch.ones_like(x), use_cache=False).logits
                assert int(logits[0, -1].argmax()) == saved['samples'][sample]['last_top1'], (name, sample)
                if len(tokens) > 1:
                    nll = torch.nn.functional.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]),
                                                            x[:, 1:].reshape(-1)).item()
                    diff = abs(nll - saved['samples'][sample]['nll'])
                    max_nll_difference = max(max_nll_difference, diff)
                    assert diff < 5e-5, (name, sample, diff)
                if sample % 400 == 0 or sample == len(ids) - 1:
                    print(f'{name}: {sample + 1}/{len(ids)} paragraphs; {time.monotonic() - phase_start:.1f}s', flush=True)
        common_counts = np.stack([a.counts for a in acts])
        assert np.all(common_counts.sum(axis=1) == values_per_layer)
        assert all(a.calls == len(ids) and a.elements == values_per_layer for a in acts)
        native_counts = np.zeros((12, len(nodes) - 1), dtype=np.int64)
        for j, (left, right) in enumerate(zip(nodes, nodes[1:])):
            mask = (common_nodes[:-1] >= left) & (common_nodes[1:] <= right)
            native_counts[:, j] = common_counts[:, mask].sum(axis=1)
        assert np.all(native_counts.sum(axis=1) == values_per_layer)
        layer_rows = []
        for layer in range(12):
            for j, (left, right) in enumerate(zip(nodes, nodes[1:])):
                row = dict(version=name, layer=layer + 1, section=j + 1,
                           left=float(left), right=float(right), width=float(right - left),
                           right_inclusive=j == len(nodes) - 2,
                           count=int(native_counts[layer, j]),
                           percentage=100 * int(native_counts[layer, j]) / values_per_layer)
                layer_rows.append(row)
            for j, (left, right) in enumerate(zip(common_nodes, common_nodes[1:])):
                common_rows.append(dict(version=name, layer=layer + 1, left=float(left), right=float(right),
                                        count=int(common_counts[layer, j]),
                                        percentage=100 * int(common_counts[layer, j]) / values_per_layer))
        pooled = native_counts.sum(axis=0)
        pooled_rows = [dict(version=name, section=j + 1, left=float(left), right=float(right),
                            width=float(right - left), right_inclusive=j == len(nodes) - 2,
                            count=int(pooled[j]), percentage=100 * int(pooled[j]) / (12 * values_per_layer))
                       for j, (left, right) in enumerate(zip(nodes, nodes[1:]))]
        np.savez_compressed(out / f'{name}_counts.npz', nodes=nodes, counts=native_counts,
                            common_nodes=common_nodes, common_counts=common_counts)
        write_csv(out / f'{name}_per_layer.csv', layer_rows)
        write_csv(out / f'{name}_all_layers.csv', pooled_rows)
        all_rows.extend(layer_rows)
        total_rows.extend(pooled_rows)
        results[name] = dict(nodes=nodes.tolist(), counts=native_counts.tolist(),
                             all_layers_counts=pooled.tolist(),
                             common_counts=common_counts.tolist(),
                             layers=[dict(layer=i + 1, count=a.elements, input_min=a.low, input_max=a.high)
                                     for i, a in enumerate(acts)],
                             validation=dict(all_saved_last_top1_match=True,
                                             max_saved_nll_difference=max_nll_difference,
                                             every_layer_total_verified=True,
                                             independent_first_last_histograms_match=True),
                             seconds=time.monotonic() - phase_start)
        helpers.save(out / 'progress.json', dict(completed_versions=list(results)))
    write_csv(out / 'all_versions_per_layer.csv', all_rows)
    write_csv(out / 'all_versions_all_layers.csv', total_rows)
    write_csv(out / 'common_sections_per_layer.csv', common_rows)
    helpers.save(out / 'summary.json', dict(status='complete', paragraphs=len(ids),
                 tokens=total_tokens, channels_per_layer=3072, layers=12,
                 values_per_layer=values_per_layer, values_per_version=12 * values_per_layer,
                 scope='All actual GELU inputs, all channels and all token positions including final tokens; no padding or sampling',
                 section_rule='[left,right), except final section [left,64]',
                 common_nodes=common_nodes.tolist(), versions=results,
                 source_hashes=source_hashes, script_sha256=helpers.sha(Path(__file__)),
                 model_revision=modelpath.name, seconds=time.monotonic() - started))
    print(f'Complete: {out}', flush=True)


if __name__ == '__main__':
    main()
