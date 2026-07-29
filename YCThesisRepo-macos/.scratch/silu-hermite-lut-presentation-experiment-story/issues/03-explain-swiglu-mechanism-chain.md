# 03 — 建立 SwiGLU mechanism 驗證鏈

**What to build:** 讓聽眾從 propagation 線索理解為何鎖定 up branch，並看懂 real trace、controlled intervention 與 four-arm MLP robustness check 各自回答不同層次的問題。

**Blocked by:** 02 — 從模型品質連到 error propagation。

Status: resolved

- [x] Real-trace 頁用白話解釋 up branch 與 product error identity。
- [x] Intervention 頁說明保持 local error 不變、只改 up value 的 scale 或 alignment。
- [x] Factorial 頁用四種 MLP 組合白話解釋 activation effect、gating effect 與 interaction。
- [x] 三頁依序區分 observed attenuation、可控制的 amplification 條件與跨 setting robustness。
- [x] 不建立「SwiGLU 一定抑制」或「一定放大」的普遍主張。
- [x] 每頁保留完整附錄引用。
