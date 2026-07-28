# 04 — 只平行化順序不敏感的 diagnostics

**What to build:** 模型評估利用多 workers 加速 histogram、count 與 maximum 等 diagnostics，同時讓所有 FP64 sums 保持既有累加順序及 exact serialized values。

**Blocked by:** 03 — 加入固定八 worker 的精確 Hermite kernel.

**Status:** completed

- [x] 同一輸入的所有 error-state 欄位在 workers=1 與 workers=8 時逐值相同。
- [x] FP64 sums 明確由原有順序的 serial pass 產生。
- [x] histogram、overflow、count 與 maximum 可用固定分片平行處理。
- [x] 完整 layer metric payload 在 reference 與 candidate 路徑保持相同。
