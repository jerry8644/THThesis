# SiLU Hermite-LUT 實驗敘事壓力測試

## 這次要修正的問題

目前第 5–15 頁雖然列出完整結果，但頁面以 RMSE、relative L2、
normalized propagation、factorial interaction 等術語為中心。聽眾會看到
「結果是多少」，卻不知道：

1. 為什麼需要做這個實驗；
2. 實驗改了什麼、保持什麼不變；
3. 它是在回答上一個實驗留下的哪個疑問；
4. 做完後能排除哪個解釋，又留下哪個新問題。

簡報需要從「結果清單」改成「逐步排除疑問的研究故事」。

## 自我質詢與決策

使用者已授權採用所有建議答案，因此以下問題不再逐題等待確認。

### 問題一：第 5 頁為什麼不能直接從模型品質開始？

**建議答案：**先在相同 numerical resources 下比較 GELU 與 SiLU，才能確認
Hermite-LUT 移植後是否出現 activation-level 差異。若直接比較 GPT-2 與
LLaMA，model、tokenizer 與 MLP architecture 會同時改變。

**決策：**第 5 頁先回答「同樣的 LUT 資源下，SiLU 是否一樣容易近似？」

### 問題二：第 5 頁看到 SiLU total error 較高後，下一步要驗證什麼？

**建議答案：**不能立刻說 SiLU 函數比較難。Total error 同時包含浮點 cubic
interpolation 與 circuit fixed-point rounding，必須拆開兩者。

**決策：**第 6 頁承接第 5 頁，回答差距主要來自函數近似還是 circuit
數值處理。

### 問題三：知道 fixed-point 會改變排名後，為什麼還要做 MLP 實驗？

**建議答案：**Standalone function RMSE 只描述 activation output 的差；
實際模型會把這個差送進 projection 或 gating。需要先放進受控 MLP，確認
「函數層排名」是否能預測「block output 排名」。

**決策：**第 7 頁使用相同 input、matched MLP 與相同 budget，回答 local
function error 能否直接代表 MLP effect。

### 問題四：MLP 指標已經很小，為什麼還要做 full-model evaluation？

**建議答案：**Local error 與 block relative L2 都不是使用者看到的模型品質。
最後仍要把每個 model 和自己的 exact-activation baseline 配對，檢查
perplexity 與 prediction agreement。

**決策：**第 8 頁回答最核心問題：「Hermite-LUT 移植到 SiLU／SwiGLU 後，
模型品質是否退化？」

### 問題五：所有 quality cells 都通過後，還有什麼值得研究？

**建議答案：**通過 gate 只代表沒有超過退化門檻，不代表三個 corpus 的
變化方向相同。LLaMA 在不同 corpus 出現正負不同的 ΔPPL，表示 model-level
response 仍受資料條件影響。

**決策：**第 9 頁承接第 8 頁，檢查不同 corpus 的方向與 activation error
是否足以解釋它。

### 問題六：Activation error 無法解釋 ΔPPL 方向後，下一步看哪裡？

**建議答案：**追蹤 error 從 local activation 經過 MLP 到 logits 的變化，
並使用相對尺度的 ratio，避免直接比較不同模型的 raw magnitude。

**決策：**第 10 頁回答「相同 local error 在兩種 architecture 中如何傳遞」，
並把較高 ratio 當作線索，不當作因果結論。

### 問題七：看到 LLaMA 路徑的 propagation ratio 較高，為什麼先研究 up branch？

**建議答案：**SwiGLU 和一般 GELU MLP 最直接的新差異，是 SiLU output 會乘上
另一條 up branch。這個乘法提供可直接驗證的 error identity，是最小且可解釋
的 mechanism seam。

**決策：**第 11 頁用真實 LLaMA traces 檢查 observed up values 目前是縮小
還是放大 local error。

### 問題八：真實 traces 都顯示縮小，為什麼還要人工改變 up branch？

**建議答案：**Observed ratio 可能只是目前資料分布的巧合。固定同一批 local
error，只改 up-value scale、順序與 alignment，才能驗證 up branch 是否真的
控制 error amplification。

**決策：**第 12 頁回答「SwiGLU 是否天生抑制誤差」。預期答案必須區分
observed behavior 與普遍機制。

### 問題九：有真實 trace intervention 後，為什麼還需要 factorial MLP？

**建議答案：**Trace intervention 直接驗證 up branch，但仍來自一個 pretrained
architecture。四種 matched MLP arms 可以分開 activation identity 與 gating
structure，並檢查 interaction direction 是否跨 budget、input scale 與 matching
design 都一致。

**決策：**第 13 頁作為 mechanism robustness check，回答是否能建立
「gating 一定抑制」或「一定放大」的通則。

### 問題十：Mechanism 問題結束後，為什麼轉到 proof cost？

**建議答案：**研究目標不只要知道 approximation 是否正確，也要知道移植到
SiLU 是否額外增加 proving cost。這是第二條實務問題線，必須用相同 proof
setting，只更換 activation-specific LUT 與 witness。

**決策：**第 14 頁明確標示敘事轉折：「品質與機制確認後，接著檢查移植成本。」

### 問題十一：Proof cost 已量完，最後為什麼還要比較 budget？

**建議答案：**前面已知三種 budget 都通過 quality gate，而 proof cost 主要
由 budget 決定。因此最後需要把 quality drift、controlled error、time 與
memory 放在一起，回答不同研究需求該選哪個 budget。

**決策：**第 15 頁是前面所有實驗的決策收束，不再尋找單一 universal winner。

## 核准的頁面固定句型

第 5–15 頁統一使用四個 audience-facing 元素：

1. **為什麼做：**上一頁留下的疑問，或本頁要開啟的新實務問題。
2. **怎麼測：**只說比較組、保持不變的條件與觀察指標。
3. **看到什麼：**一個主要結果，搭配最少量數據。
4. **得到的答案／下一個問題：**說明排除了什麼解釋，並把下一頁自然帶出。

專業術語第一次出現時必須附白話解釋；頁面標題優先使用問題或結論，不以
metric 名稱當作標題。

## 核准的實驗故事線

```text
相同資源下有差異
→ 拆開浮點近似與 circuit rounding 找原因
→ 放進受控 MLP，檢查 local metric 能否預測 block effect
→ 進入完整模型，確認品質是否退化
→ 品質都通過，但 corpus 方向不同
→ 追蹤 error 如何從 activation 傳到 logits
→ 鎖定 SwiGLU 新增的 up branch
→ 主動改變 up branch，驗證抑制／放大的條件
→ 用受控四臂 MLP 檢查 mechanism 是否穩健
→ 回到實務面，比較 GELU／SiLU proof cost
→ 綜合 quality、error 與 cost 選擇 budget
```

## 文件邊界

- 不新增研究背景頁，也不重述 GELU-only 已知成果。
- 不刪除主頁對專屬附錄的引用。
- 不把主頁改成技術文件；完整矩陣仍留在一對一附錄。
- 不重跑實驗或修改 machine-readable results。
- 不新增 ADR：簡報敘事是可逆的溝通決策。
- 不修改 glossary：所需研究名詞已存在於 `CONTEXT.md`，主頁只增加白話翻譯。
