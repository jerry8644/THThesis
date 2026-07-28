# 01 — 保護 Accepted Research Reference 與 Candidate Formal Result

**What to build:** 研究者可用一個 fail-closed 的正式評估契約，比對唯讀 Accepted Research Reference、將新結果隔離到 Candidate Formal Result，並在第一個研究欄位漂移時得到精確位置。

**Blocked by:** None — can start immediately.

**Status:** completed

- [x] Accepted Research Reference manifest 明確指向昨天完成的 WikiText-2 與 LAMBADA 結果，且沒有自動更新操作。
- [x] 比較器只排除 Execution Cost Data、衍生 hashes 與儲存位置，其他 Research Result Data 逐值比較。
- [x] mismatch 報告包含 corpus、sample、budget、layer、boundary 與欄位路徑中可取得的最細位置。
- [x] 正式 evaluator 拒絕把 candidate 寫入 accepted reference 目錄。
- [x] 正式 evaluator 完成後未通過比較時以非零狀態結束。
