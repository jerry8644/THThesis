# 02 — 加入 Hermite-LUT 效果與 baseline 比較

**What to build:** 在進度簡報中建立 Native exact SiLU 與 Hermite-LUT SiLU 的清楚比較框架，將 approximation error 定位為 activation-level 的初步發現，並移除沒有比較對象的單獨 timing 敘述。

**Blocked by:** 01 — 重建研究進度簡報主線

**Status:** ready-for-agent

- [x] Native exact SiLU 被明確標示為唯一 baseline
- [x] 近似誤差被說明為 Hermite-LUT 與 exact SiLU 的差異
- [x] proof time 只被描述為 proof cost，不被描述成 Native SiLU 的速度優勢
- [x] 所有保留的時間數字都有明確比較脈絡，或被移除
- [x] 只保留少量能支撐研究敘事的 headline numbers
