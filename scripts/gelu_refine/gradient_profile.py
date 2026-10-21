"""Profile d(sum next-token NLL)/d(GELU output) on verified erf GPT-2."""
import argparse
import csv
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import snapshot_download
from transformers import GPT2LMHeadModel

ROOT = Path(__file__).resolve().parents[2]
REFERENCE = ROOT / 'output/gelu-session-erf-recomputed-2026-10-05-r1/reference'
LOW, HIGH, BINS = -16., 4., 10000
EDGES = np.power(10., np.linspace(LOW, HIGH, BINS + 1))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


class Capture(torch.nn.Module):
    def forward(self, x):
        self.y = torch.nn.functional.gelu(x, approximate='none')
        if not self.y.requires_grad:
            self.y.requires_grad_(True)
        return self.y


def quantile(hist, zero, q, signed=False):
    # Exact full-population bin counts; reported estimates lie in these brackets.
    negative, positive = hist
    if signed:
        counts = np.concatenate([negative[::-1], [zero], positive])
        left = np.concatenate([-EDGES[1:][::-1], [0.], EDGES[:-1]])
        right = np.concatenate([-EDGES[:-1][::-1], [0.], EDGES[1:]])
    else:
        counts = np.concatenate([[zero], negative + positive])
        left = np.concatenate([[0.], EDGES[:-1]])
        right = np.concatenate([[0.], EDGES[1:]])
    cumulative = np.cumsum(counts)
    rank = q * (int(cumulative[-1]) - 1) + 1
    j = int(np.searchsorted(cumulative, rank))
    return dict(estimate=float((left[j]+right[j])/2), lower=float(left[j]), upper=float(right[j]))


def write_csv(path, rows):
    with path.open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--limit', type=int)
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    torch.manual_seed(0)
    torch.use_deterministic_algorithms(True)
    ids = json.loads((REFERENCE/'token_ids.json').read_text())
    baseline = json.loads((REFERENCE/'baseline_erf.json').read_text())
    manifest = json.loads((REFERENCE/'manifest.json').read_text())
    ref_hashes = json.loads((REFERENCE/'artifact_hashes.json').read_text())
    for name in ['token_ids.json', 'baseline_erf.json']:
        assert sha(REFERENCE/name) == ref_hashes[name]
    assert sha(Path(manifest['dataset_path'])) == manifest['dataset_sha256']
    modelpath = Path(snapshot_download('gpt2', local_files_only=True))
    assert modelpath.name == manifest['model_revision']
    for name, digest in manifest['model_files'].items():
        assert sha(modelpath/name) == digest
    assert len(ids) == 2185 and sum(len(x)-1 for x in ids) == 113711
    model = GPT2LMHeadModel.from_pretrained(modelpath, local_files_only=True,
                                           attn_implementation='eager').eval()
    model.requires_grad_(False)
    acts = [Capture() for _ in model.transformer.h]
    assert len(acts) == 12 and model.config.n_inner in [None, 3072]
    for block, act in zip(model.transformer.h, acts):
        block.mlp.act = act
    hist = np.zeros((12, 2, BINS), dtype=np.int64)
    sums = np.zeros((12, 3072), dtype=np.float64)
    abs_sums = np.zeros_like(sums)
    neg_counts = np.zeros((12, 3072), dtype=np.int64)
    zeros = np.zeros(12, dtype=np.int64)
    max_abs = np.zeros(12)
    min_abs_nonzero = np.full(12, np.inf)
    rows, probes = [], []
    n_positions = 0
    start = time.monotonic()
    sequence = ids[:args.limit] if args.limit else ids
    save(out/'manifest.json', dict(status='running', activation='exact erf GELU',
         objective='sum of all next-token negative log probabilities',
         derivative='d(sum NLL)/d(GELU output)', device='cpu', dtype='float32',
         threads=4, reference=str(REFERENCE), model_revision=modelpath.name,
         input_sha256=sha(REFERENCE/'token_ids.json'), dataset_sha256=manifest['dataset_sha256'],
         source_sha256=sha(Path(__file__)), torch=torch.__version__,
         transformers=__import__('transformers').__version__, limit=args.limit,
         distribution='all 3072 channels at all scored positions; excludes unscored final positions',
         quantiles='full-population logarithmic histogram; bracket width <= 0.462%',
         no_model_training=True))
    for i, tokens in enumerate(sequence):
        n = len(tokens)-1
        if not n:
            continue
        x = torch.tensor([tokens])
        logits = model(input_ids=x, attention_mask=torch.ones_like(x), use_cache=False).logits
        loss = torch.nn.functional.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]),
                                                 x[:, 1:].reshape(-1), reduction='sum')
        mean_loss = torch.nn.functional.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]),
                                                      x[:, 1:].reshape(-1), reduction='mean').item()
        diff = abs(mean_loss-baseline['samples'][i]['nll'])
        assert diff < 5e-5, (i, diff)
        derivatives = torch.autograd.grad(loss, [act.y for act in acts])
        for layer, g in enumerate(derivatives):
            assert torch.count_nonzero(g[:, -1]).item() == 0
            v = g[0, :-1].detach().numpy().astype(np.float64)
            assert v.shape == (n, 3072) and np.isfinite(v).all()
            a = np.abs(v)
            sums[layer] += v.sum(axis=0)
            abs_sums[layer] += a.sum(axis=0)
            neg_counts[layer] += (v < 0).sum(axis=0)
            zeros[layer] += np.count_nonzero(v == 0)
            nonzero = a > 0
            nz = a[nonzero]
            assert np.all((nz >= EDGES[0]) & (nz < EDGES[-1]))
            max_abs[layer] = max(max_abs[layer], float(a.max()))
            min_abs_nonzero[layer] = min(min_abs_nonzero[layer], float(nz.min()))
            bins = np.floor((np.log10(nz)-LOW)*BINS/(HIGH-LOW)).astype(np.int64)
            signs = (v[nonzero] > 0).astype(np.int64)
            hist[layer] += np.bincount(signs*BINS+bins, minlength=2*BINS).reshape(2, BINS)
        # Independent central differences: simultaneous signed unit changes,
        # checking both early and late layers on two paragraphs.
        if i in [0, 100]:
            for layer in [0, 5, 11]:
                direction = derivatives[layer].detach().sign()
                expected = float((derivatives[layer].double()*direction.double()).sum())
                estimates = []
                for epsilon in [1e-3, 3e-4]:
                    values = []
                    for sign in [-1, 1]:
                        handle = acts[layer].register_forward_hook(
                            lambda m, inputs, y, s=sign, e=epsilon, d=direction: y+s*e*d)
                        with torch.no_grad():
                            zz = model(input_ids=x, attention_mask=torch.ones_like(x), use_cache=False).logits
                            ll = torch.nn.functional.cross_entropy(zz[:, :-1].double().reshape(-1, zz.shape[-1]),
                                                                  x[:, 1:].reshape(-1), reduction='sum').item()
                        handle.remove()
                        values.append(ll)
                    estimates.append(dict(epsilon=epsilon, finite_difference=(values[1]-values[0])/(2*epsilon)))
                error = min(abs(r['finite_difference']-expected)/max(abs(expected), 1e-10) for r in estimates)
                assert error < .02, (i, layer, expected, estimates)
                probes.append(dict(sample=i, layer=layer+1, expected=expected, estimates=estimates,
                                   best_relative_error=error, passed=True))
        rows.append(dict(sample=i, scored_positions=n, mean_nll=mean_loss,
                         sum_nll=loss.item(), reference_mean_nll_difference=diff))
        n_positions += n
        if i % 100 == 0 or i == len(sequence)-1:
            print(f'gradient: {i+1}/{len(sequence)}; {time.monotonic()-start:.1f}s', flush=True)
        for act in acts:
            act.y = None
    count = n_positions*3072
    assert np.all(hist.sum(axis=(1,2)) + zeros == count)
    ppl = math.exp(math.fsum(r['mean_nll']*r['scored_positions'] for r in rows)/n_positions)
    if args.limit is None:
        assert n_positions == 113711 and abs(ppl-baseline['ppl']) < 1e-4
    layer_rows, details, channels = [], [], []
    for layer in range(12):
        aq = {str(q): quantile(hist[layer], zeros[layer], q) for q in [.1, .5, .9]}
        sq = {str(q): quantile(hist[layer], zeros[layer], q, signed=True) for q in [.1, .5, .9]}
        row = dict(layer=layer+1, code_layer_index=layer, count=count,
                   mean_signed=float(sums[layer].sum()/count), mean_abs=float(abs_sums[layer].sum()/count),
                   abs_p10=aq['0.1']['estimate'], abs_median=aq['0.5']['estimate'], abs_p90=aq['0.9']['estimate'],
                   signed_p10=sq['0.1']['estimate'], signed_median=sq['0.5']['estimate'], signed_p90=sq['0.9']['estimate'],
                   negative_pct=float(100*neg_counts[layer].sum()/count), zero_pct=float(100*zeros[layer]/count),
                   max_abs=float(max_abs[layer]), sum_signed=float(sums[layer].sum()),
                   sum_abs=float(abs_sums[layer].sum()))
        layer_rows.append(row)
        details.append(dict(**row, abs_quantile_brackets=aq, signed_quantile_brackets=sq))
        for channel in range(3072):
            channels.append(dict(layer=layer+1, code_layer_index=layer, channel_index=channel,
                          count=n_positions, mean_signed=float(sums[layer,channel]/n_positions),
                          mean_abs=float(abs_sums[layer,channel]/n_positions),
                          negative_pct=float(100*neg_counts[layer,channel]/n_positions)))
    write_csv(out/'layers.csv', layer_rows)
    write_csv(out/'channels.csv', channels)
    write_csv(out/'samples.csv', rows)
    save(out/'layers.json', details)
    np.savez_compressed(out/'histograms.npz', edges=EDGES, signed_counts=hist, zero_counts=zeros)
    save(out/'validation.json', dict(passed=True, paragraphs=len(sequence), scored_positions=n_positions,
         elements_per_layer=count, all_layers_histogram_counts_match=True,
         final_unscored_positions_exact_zero=True, baseline_ppl=ppl, reference_ppl=baseline['ppl'],
         max_sample_mean_nll_difference=max(r['reference_mean_nll_difference'] for r in rows),
         finite_difference_checks=probes, seconds=time.monotonic()-start))
    strongest = max(layer_rows, key=lambda r:r['mean_abs'])['layer']
    text = ['GPT-2 各層 GELU 輸出梯度：簡明報告', '',
            f'設定：精確 erf GELU；WikiText-2 test；{len(sequence):,} 段；每段最多 64 tokens（文字單位,模型讀取文字的小片段）。',
            f'共 {n_positions:,} 個計分位置；每層 3,072 個通道；每層統計 {count:,} 個梯度。',
            f'同設定 PPL = {ppl:.8f}。層號 1–12 對應程式索引 0–11。', '',
            '梯度 g = 總扣分對 GELU 輸出的變化率；並非 GELU 函數本身的斜率。',
            '平均大小 = |g| 的平均，避免正負互相抵銷；帶符號平均保留方向。',
            '大部分 = 中間 80%（第 10 至第 90 百分位）；中位數表示一半更小、一半更大。', '',
            '層 | 平均大小 | 大小中位數 | 大部分大小（80%） | 帶符號平均',
            '---|----------|------------|------------------|-------------']
    for r in layer_rows:
        text.append(f"{r['layer']:2} | {r['mean_abs']:.3e} | {r['abs_median']:.3e} | {r['abs_p10']:.3e} ～ {r['abs_p90']:.3e} | {r['mean_signed']:+.3e}")
    text += ['', '帶正負號的常見梯度範圍（中間 80%）：',
             '層 | 大部分梯度（保留正負號）', '---|--------------------------']
    for r in layer_rows:
        text.append(f"{r['layer']:2} | {r['signed_p10']:+.3e} ～ {r['signed_p90']:+.3e}")
    text += ['', f'平均梯度大小最高：第 {strongest} 層。',
             '數字格式：1e-3 = 0.001；表格數值保留三位小數的科學記號。', '',
             '如何預測 PPL：',
             '輸出改變量 Δa = 新 GELU 輸出 − 舊 GELU 輸出。',
             '加總影響 T = 所有層、位置、通道的 Σ(g × Δa)。T < 0 預測 PPL 下降；T > 0 預測上升。',
             f'預測新 PPL ≈ 原 PPL × exp(T / {n_positions})。只保留微小改變的一階作用。',
             '梯度為負，只表示該輸出增加時總扣分傾向下降；仍需搭配 Δa 的方向。',
             '不能只把各層平均梯度相加，取代逐項 g × Δa。', '',
             '範圍來自全量梯度的細分統計，沒有抽樣；百分位估計的格寬不超過 0.462%。',
             '平均值用全量計算；每段最後位置未計分且梯度為零，不納入常見範圍。',
             '這些數值只適用於上述模型、資料與 64 文字單位設定。',
             'layers.csv 包含帶符號的 80% 範圍與負值比例；channels.csv 包含各層各通道的平均。',
             '定義來源：https://huggingface.co/docs/transformers/en/perplexity',
             '已做：完成 12 層梯度統計。', '是否成功：計數、原 PPL 重現與梯度方向檢查通過。',
             '你的下一步：先看上表的平均大小與中間 80% 範圍。']
    (out/'report.txt').write_text('\n'.join(text)+'\n')
    manifest_out = json.loads((out/'manifest.json').read_text())
    manifest_out.update(status='complete', paragraphs=len(sequence), scored_positions=n_positions)
    save(out/'manifest.json', manifest_out)
    save(out/'artifact_hashes.json', {p.name:sha(p) for p in out.iterdir() if p.is_file()})
    print(json.dumps(dict(ppl=ppl, strongest_layer=strongest, seconds=time.monotonic()-start)), flush=True)


if __name__ == '__main__':
    main()
