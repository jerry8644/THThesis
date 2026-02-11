# Task 3: Phase2D 負控制加強（jittered events + half-cycle shift）

## 目標
跑加強版負控制，驗證 proxy 是定位到「特定事件位置」還是只對齊「週期」。

## 前置條件
- `phase2d_event_proxy_benchmark.py` **已被修改**，加入了 `half_cycle_shift` condition
- `--controls` 預設已改為 `["real", "shuffled_anchor", "shuffled_target", "jittered_events", "half_cycle_shift"]`
- pilot data 在 `data/raw/`

## 執行步驟

```bash
cd /Users/jerry/Desktop/THThesis
python scripts/phase2d_event_proxy_benchmark.py \
  --methods bandpass_zero_crossing derivative_phase hilbert_phase emd_zero_crossing \
  --anchors magnitude axis:x \
  --target magnitude \
  --controls real shuffled_anchor shuffled_target jittered_events half_cycle_shift random_events \
  --min-sep-sec 0.40 --window-sec 0.50 \
  --output-dir results/phase2/phase2D_neg_control_strengthened
```

### 檢查結果
```bash
python3 -c "
import json
with open('results/phase2/phase2D_neg_control_strengthened/bandpass_zero_crossing/magnitude/all_results.json') as f:
    data = json.load(f)
for r in data:
    print(f'{r[\"condition\"]:30s}  corr_mean={r[\"corr_mean\"]:.3f}  ipi_ok={r[\"ipi_monotonic_ok\"]}')
"
```

## 產出
- `results/phase2/phase2D_neg_control_strengthened/` 下每個 method/anchor 的結果

## 結果解讀
| real corr | jittered corr | half_cycle corr | 結論 |
|-----------|--------------|-----------------|------|
| 高 | 明顯低 | 明顯低 | proxy 定位精確（好） |
| 高 | 差不多 | 差不多 | proxy 只偵測週期（嚴重問題） |

## 依賴：無
## 被依賴：無
