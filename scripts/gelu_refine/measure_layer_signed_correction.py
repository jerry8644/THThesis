"""Measure erf-minus-B0 correction on all existing WikiText-2 B0 inputs.

Every value is counted. Means use float64 sums of the actual float32 outputs.
Quantiles use a full-population histogram, with 1e-6-wide enclosing bins.
This is a read-only diagnostic of an existing model configuration.
"""
import argparse
import csv
import ctypes
import hashlib
import importlib.util
import json
import time
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import snapshot_download
from transformers import GPT2LMHeadModel

ROOT = Path(__file__).resolve().parents[2]
REF = ROOT / 'output/gelu-session-erf-recomputed-2026-10-05-r1/reference'
STEP = 1e-6
LOW = -0.05
BINS = 100001


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    out = args.output.resolve()
    assert not out.exists(), 'Output directory already exists'
    out.mkdir(parents=True)
    hashes = json.loads((REF / 'artifact_hashes.json').read_text())
    for name in ['token_ids.json', 'h2.json', 'run_model.py']:
        if name in hashes:
            assert sha(REF / name) == hashes[name], name
    manifest = json.loads((REF / 'manifest.json').read_text())
    assert sha(manifest['dataset_path']) == manifest['dataset_sha256']
    modelpath = Path(snapshot_download('gpt2', local_files_only=True))
    assert modelpath.name == manifest['model_revision']
    for name, digest in manifest['model_files'].items():
        assert sha(modelpath / name) == digest, name
    spec = importlib.util.spec_from_file_location('b0_reference', REF / 'run_model.py')
    original = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(original)
    libpath = ROOT / 'output/gelu-unquantized-seven-widths-2026-10-05/hermite.dylib'
    libhashes = json.loads((libpath.parent / 'artifact_hashes.json').read_text())
    assert sha(libpath) == libhashes['hermite.dylib']
    lib = ctypes.CDLL(str(libpath))
    lib.hermite.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t,
                           ctypes.c_void_p, ctypes.c_void_p, ctypes.c_double,
                           ctypes.c_int, ctypes.c_void_p]
    lib.hermite.restype = ctypes.c_int
    coeff = original.coefficients(2.)
    torch.set_num_threads(4)
    torch.manual_seed(0)
    torch.use_deterministic_algorithms(True)
    model = GPT2LMHeadModel.from_pretrained(modelpath, local_files_only=True,
                                           attn_implementation='eager').eval()
    model.requires_grad_(False)
    ids = json.loads((REF / 'token_ids.json').read_text())
    saved = json.loads((REF / 'h2.json').read_text())
    assert len(ids) == 2185
    total_tokens = sum(map(len, ids))
    assert total_tokens == 115896
    probe_max = 0.

    class Measure(original.Hermite):
        def __init__(self):
            super().__init__(2., *coeff, lib)
            self.hist = np.zeros(BINS, dtype=np.int64)
            self.signed_sum = self.abs_sum = 0.
            self.negative = self.positive = self.zero = 0
            self.minimum, self.maximum = np.inf, -np.inf
            self.channel_sum = np.zeros(3072, dtype=np.float64)
            self.channel_abs_sum = np.zeros(3072, dtype=np.float64)
            self.channel_positive = np.zeros(3072, dtype=np.int64)
            self.channel_negative = np.zeros(3072, dtype=np.int64)

        def forward(self, x):
            nonlocal probe_max
            y = super().forward(x)
            exact = torch.nn.functional.gelu(x, approximate='none')
            delta = exact.numpy().astype(np.float64) - y.numpy().astype(np.float64)
            assert np.isfinite(delta).all()
            self.signed_sum += float(delta.sum())
            self.abs_sum += float(np.abs(delta).sum())
            self.negative += int(np.count_nonzero(delta < 0))
            self.positive += int(np.count_nonzero(delta > 0))
            self.zero += int(np.count_nonzero(delta == 0))
            self.minimum = min(self.minimum, float(delta.min()))
            self.maximum = max(self.maximum, float(delta.max()))
            indices = np.floor((delta.reshape(-1) - LOW) / STEP).astype(np.int64)
            assert indices.min() >= 0 and indices.max() < BINS
            self.hist += np.bincount(indices, minlength=BINS)
            rows = delta.reshape(-1, 3072)
            self.channel_sum += rows.sum(axis=0)
            self.channel_abs_sum += np.abs(rows).sum(axis=0)
            self.channel_positive += (rows > 0).sum(axis=0)
            self.channel_negative += (rows < 0).sum(axis=0)
            if self.calls == 1:
                z = x.flatten()[::max(1, x.numel() // 1024)].double()
                independent = z * (1 + torch.erf(z / np.sqrt(2))) / 2
                comparison = torch.nn.functional.gelu(z, approximate='none')
                assert torch.max(torch.abs(independent - comparison)).item() < 1e-13
                diff = torch.max(torch.abs(exact.flatten()[::max(1, x.numel() // 1024)].double() - independent)).item()
                probe_max = max(probe_max, diff)
            return y

    acts = [Measure() for _ in model.transformer.h]
    assert len(acts) == 12
    for block, act in zip(model.transformer.h, acts):
        block.mlp.act = act
    start = time.monotonic()
    max_nll_diff = 0.
    with torch.inference_mode():
        for i, sequence in enumerate(ids):
            x = torch.tensor([sequence])
            logits = model(input_ids=x, attention_mask=torch.ones_like(x), use_cache=False).logits
            assert int(logits[0, -1].argmax()) == saved['samples'][i]['last_top1'], i
            if len(sequence) > 1:
                loss = torch.nn.functional.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]),
                                                         x[:, 1:].reshape(-1)).item()
                diff = abs(loss - saved['samples'][i]['nll'])
                max_nll_diff = max(max_nll_diff, diff)
                assert diff < 5e-5, (i, diff)
            if i % 200 == 0 or i == len(ids) - 1:
                print(f'B0 layer measurement: {i+1}/{len(ids)}; {time.monotonic()-start:.1f}s', flush=True)
    rows = []
    def quantile_bounds(act, q):
        rank = max(1, int(np.ceil(q * act.elements)))
        if act.negative < rank <= act.negative + act.zero:
            return [0., 0.]
        j = int(np.searchsorted(np.cumsum(act.hist), rank))
        lo = LOW + j * STEP
        return [lo, lo + STEP]
    for layer, act in enumerate(acts):
        assert act.calls == len(ids)
        assert act.elements == total_tokens * 3072
        assert int(act.hist.sum()) == act.elements == act.negative + act.positive + act.zero
        assert abs(float(act.channel_sum.sum()) - act.signed_sum) < 1e-6
        rows.append(dict(layer=layer + 1, layer_zero_based=layer, count=act.elements,
                         signed_mean=act.signed_sum / act.elements,
                         mean_absolute_correction=act.abs_sum / act.elements,
                         median_bin=quantile_bounds(act, .5), p05_bin=quantile_bounds(act, .05),
                         p95_bin=quantile_bounds(act, .95),
                         central_90_enclosing_range=[quantile_bounds(act, .05)[0], quantile_bounds(act, .95)[1]],
                         positive_pct=100 * act.positive / act.elements,
                         negative_pct=100 * act.negative / act.elements,
                         zero_pct=100 * act.zero / act.elements, minimum=act.minimum, maximum=act.maximum,
                         input_min=act.low, input_max=act.high))
    np.savez_compressed(out / 'layer_histograms.npz', counts=np.stack([a.hist for a in acts]),
                        bin_left=LOW, bin_width=STEP)
    with (out / 'per_channel_means.csv').open('w') as f:
        writer = csv.writer(f)
        writer.writerow(['layer', 'channel_zero_based', 'count', 'signed_mean', 'mean_absolute_correction',
                         'positive_pct', 'negative_pct'])
        for layer, act in enumerate(acts):
            for channel in range(3072):
                writer.writerow([layer + 1, channel, total_tokens, act.channel_sum[channel] / total_tokens,
                                 act.channel_abs_sum[channel] / total_tokens,
                                 100 * act.channel_positive[channel] / total_tokens,
                                 100 * act.channel_negative[channel] / total_tokens])
    result = dict(trajectory='B0', correction='float64(erf_GELU_float32(x))-float64(B0_Hermite_float32(x))',
                  input_scope='same actual B0 input for both functions, all positions including final token',
                  paragraphs=len(ids), tokens=total_tokens, values_per_layer=total_tokens * 3072,
                  pooled_channels_per_layer=3072, histogram_bin_width=STEP, layers=rows,
                  validation=dict(all_saved_last_top1_match=True, max_saved_nll_difference=max_nll_diff,
                                  full_population_counts_verified=True, model_hashes_verified=True,
                                  float32_erf_vs_independent_float64_max_probe_difference=probe_max),
                  source_hashes={str(p): sha(p) for p in [REF / 'token_ids.json', REF / 'h2.json',
                                                         REF / 'run_model.py', libpath, Path(__file__)]},
                  seconds=time.monotonic() - start)
    (out / 'summary.json').write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    text = ['GPT-2 B0 各層 GELU 帶方向修正量', '',
            '修正量＝精確 erf GELU − B0 近似 GELU；正值往上補，負值往下減。',
            'B0：完整 [-64,64] 每格寬度 2。使用原本 WikiText-2 全部 2,185 段文字。',
            '每層統計 356,032,512 個值，合併該層全部 3,072 個通道與文字位置。',
            '大部分＝中間 90% 的值；中位數＝一半數值在它之上，一半在它之下。',
            '平均值直接計算；中位數與範圍以寬度 0.000001 的完整計數估計。', '',
            '層 | 帶方向平均 | 中位數約 | 中間 90% 範圍 | 往上補比例']
    for r in rows:
        lo, hi = r['central_90_enclosing_range']
        text.append(f"{r['layer']:2} | {r['signed_mean']:+.6f} | {np.mean(r['median_bin']):+.6f} | {lo:+.6f} ～ {hi:+.6f} | {r['positive_pct']:.1f}%")
    text += ['', '正負值可能互相抵銷，所以帶方向平均不等於平均修正幅度。',
             '這是各層在 B0 實際輸入上的函數修正量；不能直接解讀成文字預測會改善多少。',
             '全部段落的首選預測與既有 B0 結果一致，逐層計數核對通過。']
    (out / 'report.txt').write_text('\n'.join(text) + '\n')
    print('\n'.join(text), flush=True)


if __name__ == '__main__':
    main()
