# LLaMA SiLU/SwiGLU 正式評估效能最佳化規格

## Problem Statement

目前 LLaMA-2-7B 的 All-Layer Hermite Intervention 在 M4 Pro 上完成 WikiText-2 與 LAMBADA、三個 LUT budgets 及完整 diagnostics 約需 4.92 小時。主要成本不是 proof，而是每層將 gate activation 從 MPS 搬到 CPU、執行精確 `__int128` Hermite 計算、建立 model path 不使用的 witness 整數資料，以及計算完整誤差指標。研究者需要縮短實驗回饋時間，但不能讓效能修改改變任何 Research Result Data。

## Solution

建立由不變性護欄保護的 CPU-first 最佳化流程。先凍結昨天完成的 WikiText-2 與 LAMBADA 結果為 Accepted Research Reference，所有新結果只能寫入隔離的 Candidate Formal Result。模型評估與 witness 生成共用同一精確運算核心，但分別回傳 Model Activation Value 與 Witness Evaluation Record；正式模型路徑固定使用八個 CPU workers，加速逐元素精確運算及順序不敏感的 diagnostics，同時維持 Order-Sensitive Research Metric 的既有累加順序。

Fast Iteration Path 提供 Tiny Integration Check 與一分鐘內的 Real-Model Smoke Check。Performance Qualification 在凍結的兩個 corpus × 三個 budgets 小型 workload 上交錯重複測量 reference 與 candidate，報告加速比及 95% 信賴區間。LAMBADA 額外 task 的完整研究輸出只有各 arm 的 exact-match 布林值，因此允許把 native 與三個 Hermite arms 合併成一次 model batch；loss、KL、per-layer diagnostics 與其他浮點研究資料一律不得使用此方式。最後只執行一次完整 Candidate Formal Result；它必須逐值通過 Formal Invariance Gate，且 M4 Pro 上的完整 wall time 不超過兩小時。上述受控路徑仍未達標時，才另行評估具相同精確整數語意的 MLX／custom Metal 核心。

## User Stories

1. 身為研究者，我希望最佳化後的 Research Result Data 與昨天結果逐值相同，以確保論文結論沒有因加速而改變。
2. 身為研究者，我希望 runtime 與 peak memory 被明確分類為 Execution Cost Data，以免它們被誤判為研究數據漂移。
3. 身為研究者，我希望 Accepted Research Reference 是唯讀且版本化的，以免失敗的候選執行覆寫原始證據。
4. 身為研究者，我希望 Candidate Formal Result 寫入新目錄，以便安全比較、除錯與復原。
5. 身為研究者，我希望任何研究欄位不一致時正式流程立即失敗，以免產生外觀完整但不可採用的報告。
6. 身為研究者，我希望錯誤報告指出最早不一致的 corpus、sample、budget、layer、boundary 與欄位，以便定位問題。
7. 身為開發者，我希望中斷的正式實驗可以續跑，以免普通當機浪費已完成工作。
8. 身為開發者，我希望只有 Formal Run Identity 完全相同時才能續跑，以免混合不同程式、模型、設定或 worker 數的資料。
9. 身為 witness 維護者，我希望 Witness Evaluation Record 仍包含整數輸出與餘數，以維持 proof 與稽核需求。
10. 身為模型評估維護者，我希望 Model Activation Value 不建立未使用的 witness arrays，以降低記憶體寫入與配置成本。
11. 身為模型評估維護者，我希望兩種輸出共用單一精確定點核心，以免日後出現兩套公式。
12. 身為模型評估維護者，我希望不同輸出具有不同名稱與型別，以避免 model-only 結果誤入 witness 流程。
13. 身為研究者，我希望正式執行明確指定八個 workers 並寫入 provenance，以確保 Execution Cost Data 可重現。
14. 身為研究者，我希望固定點元素運算無論 worker 數為何都 bit-exact，以保留 Circuit-Faithful Hermite Evaluation。
15. 身為研究者，我希望浮點 sums 維持原有順序，只平行化 histogram、count 與 maximum 等順序不敏感工作。
16. 身為開發者，我希望 Tiny Integration Check 在數秒內驗證完整評估契約，以快速發現介面或結果格式錯誤。
17. 身為開發者，我希望 Real-Model Smoke Check 使用真正 LLaMA checkpoint、所有層與固定輸入並在一分鐘內完成，以驗證 MPS 整合。
18. 身為研究者，我希望效能聲明來自 warmed、paired、repeated measurements 與 95% 信賴區間，而不是最快一次或任意 10% 門檻。
19. 身為研究者，我希望 Performance Qualification 涵蓋 WikiText-2、LAMBADA 及三個 budgets，以避免只對單一方便案例最佳化。
20. 身為研究者，我希望縮短版 workload 明確禁止產生模型品質結論，以維持正式證據邊界。
21. 身為研究者，我希望完整 Formal Evidence Path 在 M4 Pro 上不超過兩小時，以提升後續實驗迭代效率。
22. 身為維護者，我希望 MLX／Metal 是 CPU-first 未達標後的受控升級，而不是以近似浮點捷徑取代精確計算。
23. 身為研究者，我只允許離散 exact-match task 合併 model batch，且 1,000 筆輸出必須與 Accepted Research Reference 逐值相同；任何浮點研究欄位都維持原本的單樣本 forward。
24. 身為研究者，我希望正式執行中斷續跑後的 wall time 累加所有執行片段，以免 resume 讓效能成本看起來比實際更低。

## Implementation Decisions

- 研究結果身分與執行身分分離：workers、硬體、runtime、memory 與 evaluator mode 屬於 Formal Run Identity，不改變研究實驗身分。
- Accepted Research Reference manifest 只記錄昨天既有結果的明確版本與完整性資訊；正式 evaluator 沒有自動重錄或更新 reference 的操作。
- Formal Invariance Gate 對正規化後的研究欄位做精確比較；正規化僅排除 Execution Cost Data、record/artifact 衍生 hashes 及儲存位置資訊。
- 比較器以穩定路徑報告第一個 mismatch，並在正式結果發布前回傳失敗。
- 正式模式要求 `workers=8`、完整 manifest、三個 budgets、accepted-reference manifest 與全新 candidate output；development 模式可使用其他 worker 數與受限樣本。
- Witness Evaluation Record 保持目前完整輸出；Model Activation Value 使用同一 C++ `__int128` quotient，但只配置 FP32 output。
- 精確核心採固定連續分片；worker 排程不得改變每個元素的輸出或錯誤定位語意。
- diagnostics 的 FP64 sums 使用既有單執行緒順序；只有 histogram、count、maximum 與其他整數型聚合可平行處理。
- Tiny Integration Check 沿用本地 miniature LLaMA fixture，從評估 CLI 驗證所有 layers、三個 budgets、resume 與結果 bundle。
- Real-Model Smoke Check 使用 canonical checkpoint、一筆固定 64-token sample、所有 layers、三個 budgets 及正式 worker 設定，但標示為非研究證據。
- Performance Qualification 使用凍結 sample IDs；每個 paired trial 先暖機，再交錯 reference/candidate 順序，保存各次時間、加速比與 95% 信賴區間。
- LAMBADA task 可在一個 batch 的四列分別執行 native、budget 512、8,192、32,768；此路徑只產生 exact-match 布林值，且必須以完整 1,000 筆 accepted reference 驗證。共享 batch runtime 平均分配至四個 Execution Cost Data 欄位，使其加總仍為實際 task wall time。
- LAMBADA 以外的 model forward，以及 LAMBADA 的 loss、KL、boundary 與 layer diagnostics，保持原本單樣本、單 arm 執行；batch 與逐筆 logits 即使只有極小浮點差異也不得視為相同。
- 每個執行片段以 `formal_run_sha256` 綁定的 execution checkpoint 累加 wall time、setup/warm-up 與 peak RSS；每筆 record 完成後及正常／中斷離開時更新。resume identity 不同即拒絕載入，正式 summary 不得只報告最後一次 resume 的時間。
- 完整 Candidate Formal Result 每個正式 corpus 執行一次；只有通過 exact invariance 且總 wall time 不超過 7,200 秒才算效能任務完成。
- 不採用固定 10% 的單項門檻；小幅效果依重複測量的不確定性與維護成本如實報告。

## Testing Decisions

- 第一個 public seam 是 circuit-faithful evaluator：同一組已知輸入在 512、8,192、32,768 budgets 下，Witness Evaluation Record 必須與 scalar witness literals 相同，Model Activation Value 必須與 witness FP32 output bit-exact，且不同 worker 數結果相同。
- 第二個 public seam 是模型評估 CLI：正式模式的 worker/reference/output/resume 契約、完整 tiny-model bundle，以及 fail-closed invariance 行為皆從 CLI 觀察。
- Accepted Research Reference 是 invariance tests 的獨立來源；測試不得用 candidate implementation 重算 expected values。
- 效能測試不以固定秒數作單元測試 assertion；單元測試驗證配對統計、manifest coverage 與報告格式，實機 qualification 才量測 wall time。
- LAMBADA task batching 測試必須證明四個 sequential forwards 可縮為一個 forward，並比較相同 target metadata 與各 arm exact-match；正式採納仍以完整 1,000 筆 Formal Invariance Gate 為準。
- 既有 Hermite batch evaluator tests、LLaMA/SwiGLU command integration tests、resume corruption tests 與 layer-metric blob validation 是優先沿用的 prior art。
- 每個 tracer-bullet ticket 採一個 failing public-behavior test、最小 production change、局部測試通過的 TDD cycle；完成全部 tickets 後才跑完整 Python test suite。

## Out of Scope

- 不改變模型 checkpoint、tokenizer、corpus、sample order、64-token 上限、三個 LUT budgets、32-layer intervention 或 diagnostic definitions。
- 不降低 FP32 model precision，不以 tolerance-based equality、近似 Hermite、普通浮點 cubic 或 exact-SiLU fallback 換取速度。
- 不變更 Standalone SiLU Proof Boundary、witness schema、Halo2 constraints 或既有 proof artifacts。
- 初始實作不包含 MLX、custom Metal、多精度 GPU arithmetic、模型量化、浮點研究指標的 batch-size 研究或多台機器分散式執行。唯一例外是上列受完整 exact gate 約束的 LAMBADA 離散 task batching。
- Performance Qualification Workload 不得被用於 perplexity、stability gate 或模型品質結論。
- 不自動升級或覆寫 Accepted Research Reference。

## Further Notes

- 昨天的完整 wall time 約為 17,708 秒：WikiText-2 約 10,028 秒，LAMBADA 約 7,693 秒；達成 7,200 秒目標需要整體約 59% 的時間降低。
- 先前 M4 Pro 原型顯示八 worker Hermite kernel 約 6.55×、patched forward 約 3.62×，且 logits bit-exact，因此 CPU-first 有合理機會達標。
- MLX 目前沒有直接的 128-bit integer dtype；若 CPU-first 未達標，Metal 路徑必須自行實作並驗證相同多精度整數語意。
- 本規格受 ADR-0019、ADR-0023 至 ADR-0035，以及 ADR-0037 約束。
