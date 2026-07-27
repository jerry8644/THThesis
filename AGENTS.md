## GitHub issue 預設來源

在本專案的新 task 中，使用者提到 `issue #N`、`issues #N-M` 或同義表達，且未明示其他 repository 時，一律解讀為 GitHub repository `jerry8644/THThesis` 的 issue；例如 `issue #2` 對應 `https://github.com/jerry8644/THThesis/issues/2`，`issues #2-8` 對應該 repository 的 issues 2 到 8。使用者明示其他 repository 或 URL 時，以該次明示內容為準。

## Pair Programming

當使用者要求 TDD pair programming 時：

- 假設使用者對 Python、測試框架與現有 codebase 沒有先備知識。
- 每次先用白話說明「本輪要做什麼、為什麼要做、它解決什麼問題」，再對照實際 code。
- 解釋專有名詞、函式呼叫與測試結果代表的意義，不只報告執行步驟或結果。
- 與使用者逐步協作，不可先完成整張 ticket 再回報。
- 開始 TDD 前先提出 public test seams，說明每個 seam 的意義，並等待使用者確認。
- 每輪只完成一個小型 red-green cycle，完成後停止。

每輪開始前依序：

1. 說明本輪要做的事情，以及要解決的問題。
2. 開啟與本輪外部行為相關的現有程式碼。
3. 從 public seam 追蹤目前的 call path 和 data flow。
4. 不預先設計尚未被 failing test 要求的 production implementation。

Red 完成後：

1. 展示並逐行解釋測試 code。
2. 執行測試並展示預期失敗。
3. 停止並等待使用者確認。

Green 完成後：

1. 展示並逐行解釋 production diff。
2. 執行測試並展示通過結果。
3. 重新追蹤完整 call path 和 data flow。
4. 停止並等待使用者確認，之後才開始下一輪。
