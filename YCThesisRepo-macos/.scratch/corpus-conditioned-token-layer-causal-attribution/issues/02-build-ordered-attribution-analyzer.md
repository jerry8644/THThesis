# 02 — 建立 bidirectional ordered attribution analyzer

**What to build:** 研究者可把 forward／reverse layer-intervention token-loss paths 轉為逐 layer、逐 token 的 causal contributions，並在任何 contribution 無法重建 all-layer ΔNLL 時 fail closed。

**Blocked by:** None — can start immediately.

**Status:** completed

- [x] analyzer 同時輸出 forward increments、reverse increments、兩者平均與 order disagreement。
- [x] 每個 token、sample 與 aggregate 的 attribution sum 都在固定容差內重建 endpoint delta。
- [x] 不同 layer counts、不同 token counts、missing endpoints 與非有限數值都有公開 seam 測試。
- [x] 產物與術語不把 bidirectional ordered attribution 誤稱為 exact Shapley。
