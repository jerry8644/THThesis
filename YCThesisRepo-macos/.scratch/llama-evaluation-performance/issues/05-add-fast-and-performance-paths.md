# 05 — 建立 Fast Iteration Path 與 Performance Qualification

**What to build:** 開發者可在數秒內跑 tiny integration、在一分鐘目標內跑 real-model smoke，並以凍結的兩 corpus × 三 budgets workload 產生 paired timing 與 95% 信賴區間。

**Blocked by:** 04 — 只平行化順序不敏感的 diagnostics.

**Status:** complete

- [x] Tiny Integration Check 從 public CLI 驗證所有 layers、三 budgets、result bundle 與 resume。
- [x] Real-Model Smoke Check 使用 canonical model、固定 sample、所有 layers、workers=8 並標示非研究證據。
- [x] Performance Qualification workload 同時涵蓋 WikiText-2、LAMBADA 與 512/8192/32768。
- [x] qualification 交錯 reference/candidate、排除 warm-up、保留所有 trial，並輸出 paired speedup 的 95% 信賴區間。
- [x] qualification 文件與輸出明確禁止模型品質推論。
- [x] 乾淨 warmed qualification 完成 6/6 exact pairs；整體中位數 2.316×，95% CI 2.155×–2.621×。
