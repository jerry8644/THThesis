# LLaMA SiLU/SwiGLU 評估效能最佳化實作報告

## 結論

CPU-first 實作、研究資料不變性護欄、Fast Iteration Path、Performance Qualification runner 與完整 formal candidate 入口均已完成。Tiny Integration Check 的完整測試套件通過；Real-Model Smoke Check 在 M4 Pro/MPS 上以 canonical LLaMA-2-7B、32 layers、三 budgets 與完整 diagnostics 完成於 38.33 秒，通過 60 秒目標。

乾淨資源環境的 warmed qualification 已完成，6/6 paired trials 均通過 Research Result Invariance；整體中位數加速為 2.316×，95% CI 為 2.155×–2.621×。另以完整 LAMBADA-1000 對 accepted reference 驗證離散 task batching，baseline 與三 budgets 共 4,000 個 exact-match 值全部逐值相同。兩-corpus完整 candidate 尚待最後正式執行；同一主機的 matched-study pipeline 持續自動重啟 model evaluation、7B capture 與 proof stages，目前無法取得足夠長的無競爭窗口。

## 已實作的保護

- 昨天的 WikiText-2 與 LAMBADA 結果已由靜態 Accepted Research Reference manifest 凍結；正規化研究資料 digests 分別為 `29bd035a...d93c6` 與 `181370ad...b7c8`。
- Formal Invariance Gate 會展開並逐值比較 sample、budget、layer、boundary 與 metric；runtime、memory、record hash 與 storage reference 不參與研究資料等同性。
- candidate output 不得與 accepted reference 相同、互為父子目錄或在其中續跑。
- Formal Run Identity 包含程式 hashes、model/corpus/numerical identity、環境、workers、activation path、diagnostics 與 warm-up 狀態；不相同即拒絕續跑。
- execution checkpoint 與 Formal Run Identity 綁定，每筆 durable record 與普通中斷時累加各次 process segment 的 wall time、setup/warm-up 及 peak RSS；resume 不會重設正式效能時鐘。
- formal mode 只接受完整 manifest、`workers=8`、`activation-path=model`、accepted-reference manifest，且禁止 development warm-up。

## 已實作的加速

- Witness Evaluation Record 繼續取得 FP32 output、integer quotient 與 remainder。
- Model Activation Value 使用相同的 C++ `__int128` arithmetic core，但不配置兩個未使用的整數 arrays。
- Model Activation Value 採固定連續分片的八 worker kernel；不同 worker 數的 FP32 bit patterns 相同，多錯誤輸入仍回報最早 flat index。
- diagnostics 的五個 FP64 sums 保留原有單執行緒累加順序；histogram、maximum 與 overflow 使用固定分片平行計算，完整 error state 在 workers 1/8 下逐欄相等。
- LAMBADA 額外 task 將 native 與三個 Hermite arms 合併為一次四列 model batch，只回收 exact-match 布林值；loss、KL、boundary 與 per-layer diagnostics 維持原本逐 arm forward。完整 1,000 筆 preflight 已確認 4,000 個布林值與 accepted reference 完全相同。

## 實測結果

| 檢查 | Reference | Candidate | 結果 |
|---|---:|---:|---:|
| Hermite kernel，`64 × 11008` values，中位數 7 runs | 13.78 ms | 3.04 ms | 4.53× |
| diagnostics，`64 × 11008` pairs，中位數 7 runs | 6.90 ms | 3.18 ms | 2.17× |
| Real-Model Smoke Check | 60 秒目標 | 38.33 秒 | 通過 |
| Python tests | — | 86 tests / 55.83 秒 | 全部通過 |
| Warmed paired qualification，6 pairs | 7.578 秒中位數 | 3.294 秒中位數 | 2.316×；95% CI 2.155×–2.621× |
| LAMBADA task batching preflight | 1,000 samples × 4 arms | 4,000 exact-match 值 | 全部與 accepted reference 相同 |

第一版 3-trial qualification 的 6 個 pairs 全部通過 Research Result Invariance，且穩定的 per-budget measurements 顯示約 2–7× 加速；但兩個 candidate 的第一個 budget 發生 57–59 秒 cold MPS/JIT outliers，使 overall 95% CI 不可用。該 pilot 被保留但不作效能結論。runner 隨後改為每個 trial 在同一 process 完整暖機，再開始 wall-time measurement；乾淨重跑的 wall-time reduction 中位數為 56.79%，95% CI 為 53.57%–61.85%。

## 操作入口

- `scripts/run_silu_swiglu_real_model_smoke.sh`
- `scripts/run_silu_swiglu_performance_qualification.sh`
- `scripts/run_silu_swiglu_optimized_evaluation.sh`

完整 candidate 預設寫入 `results/llama_silu_swiglu_eval_optimized_v1/`，不會覆寫 `results/llama_silu_swiglu_eval/`。完成後 `formal_acceptance.json` 同時要求兩個 invariance reports 通過，以及兩 corpus evaluator wall time 合計不超過 7,200 秒。

## Code Review

### Standards

Repo 沒有額外的 coding-standard 文件；變更通過 `git diff --check`、Python compile、shell syntax 與完整 unittest suite。Fowler smell baseline 下，三個操作 scripts 重複 config arguments 屬於可接受的 Duplicated Code judgment call：每個腳本是獨立研究入口，抽象化目前會降低 command provenance 的可讀性。

### Spec

程式需求已實作。Review 發現並修正三點：qualification resume 現在會驗證 code/worker/path/warm-up identity；implementation hash 只包含實際存在的 evaluator dependencies，乾淨 checkout 不會因相鄰未追蹤模組而失敗；formal evaluator 的 execution checkpoint 會跨 resume 累加成本，不會只報告最後一段時間。Warmed qualification 與 LAMBADA task batching 全量 preflight 已補齊；尚缺在無其他重型實驗競爭時完成兩-corpus formal candidate。

Formal candidate v3 曾完成 WikiText 534/2,185，但新的外部 7B capture 導致 swap，該執行已停止且不作 wall-time acceptance。外部 pipeline 隨後又從 0 重算 GPT-2 WikiText，顯示阻擋不是短暫尾端作業。為保留 Execution Cost Data 的公信力，本報告不使用中斷或受競爭影響的 candidate 宣稱 7,200 秒目標通過，也未中斷或暫停另一項研究程序。
