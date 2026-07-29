# 02 — 從模型品質連到 error propagation

**What to build:** 讓聽眾理解 local metric 為何不足、full-model gate 回答了什麼，以及所有 cells 通過後為何仍要研究 corpus direction 與 downstream propagation。

**Blocked by:** 01 — 建立實驗地圖與 activation-level 因果鏈。

Status: resolved

- [x] Model-quality 頁用白話說明 native baseline、三個 corpora、三個 budgets 與 all-layer replacement。
- [x] Corpus 頁明確承接「全部通過但方向不同」的疑問。
- [x] Propagation 頁說明量測位置與 ratio 的白話意義，不把較高 ratio 說成較差 absolute error。
- [x] 三頁依序回答品質是否退化、activation error 是否足以解釋方向、不同 model paths 是否呈現不同 error 傳遞。
- [x] 每頁保留專屬附錄引用與原有研究限制。
