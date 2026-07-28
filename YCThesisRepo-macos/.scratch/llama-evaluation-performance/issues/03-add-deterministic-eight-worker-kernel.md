# 03 — 加入固定八 worker 的精確 Hermite kernel

**What to build:** 正式模型評估可用固定八 workers 平行計算每層 circuit-faithful Hermite values，同時保持所有元素與錯誤行為可重現。

**Blocked by:** 02 — 分離 Model Activation Value 與 Witness Evaluation Record.

**Status:** completed

- [x] workers 使用固定連續分片且 worker 數不影響 FP32 bit pattern。
- [x] out-of-domain、non-finite 與 overflow 仍回報最早的 flat index。
- [x] 正式模式明確要求 workers=8，development 模式可明確使用其他正整數。
- [x] worker 數與 evaluator mode 寫入 Formal Run Identity。
- [x] 只有完整 Formal Run Identity 相同的中斷結果可續跑。
