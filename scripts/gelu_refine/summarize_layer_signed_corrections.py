"""Validate and summarize the existing B0, B1, and I2 layer measurements."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DEST = ROOT / 'output/gpt2-b0-b1-i2-layer-signed-correction-2026-10-12'


def main():
    assert not DEST.exists(), 'Output directory already exists'
    summaries, validation = {}, {}
    for name in ['B0', 'B1', 'I2']:
        directory = ROOT / f'output/gpt2-{name.lower()}-layer-signed-correction-2026-10-12'
        result = json.loads((directory / 'summary.json').read_text())
        histogram = np.load(directory / 'layer_histograms.npz')
        centers = float(histogram['bin_left']) + (
            np.arange(histogram['counts'].shape[1]) + .5) * float(histogram['bin_width'])
        with (directory / 'per_channel_means.csv').open() as f:
            channels = list(csv.DictReader(f))
        assert len(channels) == 12 * 3072
        assert result['trajectory'] == name and result['paragraphs'] == 2185
        assert len(result['layers']) == 12
        for i, row in enumerate(result['layers']):
            counts = histogram['counts'][i]
            assert counts.sum() == row['count'] == 356032512
            assert row['mean_absolute_correction'] >= abs(row['signed_mean'])
            assert abs(np.dot(counts, centers) / row['count'] - row['signed_mean']) <= .500001e-6
            selected = channels[i*3072:(i+1)*3072]
            assert all(int(v['layer']) == i+1 and int(v['count']) == 115896 for v in selected)
            assert abs(np.mean([float(v['signed_mean']) for v in selected]) - row['signed_mean']) < 1e-12
            assert abs(sum(row[k] for k in ['positive_pct', 'negative_pct', 'zero_pct']) - 100) < 1e-10
        for path, digest in result['source_hashes'].items():
            assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == digest, path
        assert result['validation']['all_saved_last_top1_match']
        assert result['validation']['max_saved_nll_difference'] < 5e-5
        summaries[name] = result
        validation[name] = {'passed': True, 'values_per_layer': 356032512,
                            'per_channel_rows': len(channels), 'source_hashes_unchanged': True,
                            'channel_and_histogram_means_verified': True,
                            'original_forward_validation': result['validation']}
    overall = {name: {'signed_mean': float(np.mean([r['signed_mean'] for r in s['layers']])),
                     'mean_absolute_correction': float(np.mean([r['mean_absolute_correction'] for r in s['layers']]))}
               for name, s in summaries.items()}
    for name in ['B1', 'I2']:
        overall[name]['mean_absolute_correction_reduction_vs_B0_pct'] = 100 * (
            1 - overall[name]['mean_absolute_correction'] / overall['B0']['mean_absolute_correction'])
    text = ['GPT-2 B0 B1 I2 各層 GELU 帶方向修正量', '',
            '修正量＝精確 erf GELU − 該版本的近似 GELU。正值往上補，負值往下減。',
            '使用同一批 WikiText-2 全部 2,185 段文字，各版本分別沿自己的實際運算路徑量測。',
            '每層合併全部 3,072 個通道，共 356,032,512 個值。',
            '大部分＝中間 90% 的值。中位數＝一半的值在它之上，一半在它之下。',
            '中位數與範圍精度約 0.000001；平均值直接計算。', '',
            '整體平均（合併全部 12 層）',
            '版本 | 帶方向平均 | 平均修正幅度']
    for name, values in overall.items():
        text.append(f"{name} | {values['signed_mean']:+.6f} | {values['mean_absolute_correction']:.6f}")
    text += ['', '平均修正幅度把正負都當成大小算，避免互相抵銷。',
             f"B1 的整體平均修正幅度比 B0 小 {overall['B1']['mean_absolute_correction_reduction_vs_B0_pct']:.1f}%；I2 小 {overall['I2']['mean_absolute_correction_reduction_vs_B0_pct']:.1f}%。"]
    settings = {'B0': '完整 [-64,64] 每格寬度 2。',
                'B1': '[-2,2] 每格寬度 1，其餘每格寬度 2。',
                'I2': '[-4,-2] 每格寬度 1，其餘每格寬度 2。'}
    for name, result in summaries.items():
        text += ['', name + '：' + settings[name],
                 '層 | 帶方向平均 | 中位數約 | 中間 90% 範圍']
        for row in result['layers']:
            lo, hi = row['central_90_enclosing_range']
            text.append(f"{row['layer']:2} | {row['signed_mean']:+.6f} | {np.mean(row['median_bin']):+.6f} | {lo:+.6f} ～ {hi:+.6f}")
    text += ['', '這些是函數修正量；修正幅度變小，不代表文字預測一定改善。',
             '三個版本全部段落的首選預測都與既有結果一致；逐層計數與輸出核對通過。']
    DEST.mkdir(parents=True)
    (DEST / 'report.txt').write_text('\n'.join(text) + '\n')
    (DEST / 'comparison.json').write_text(json.dumps({'overall': overall, 'versions': summaries},
                                                    ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    (DEST / 'validation.json').write_text(json.dumps(validation, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(overall, ensure_ascii=False, indent=2))
    print('All three measurements and exports verified.')


if __name__ == '__main__':
    main()
