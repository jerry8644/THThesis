# THThesis Cross-Agent Session Contract (v2)

> 適用：Cursor / Codex / Claude  
> 目的：跨平台切換時，角色不漂移、焦點不跑掉、可直接接續進度。

---

## 1) 預設任務定位（Default Mode）

- 預設是「研究架構設計與驗證討論」。
- 預設不是「論文章節代寫」或「文句潤稿」。
- 若要進入寫作模式，必須由使用者明確指示：`Mode W` 或等價明確指令。

---

## 2) In Scope / Out of Scope

### In Scope（優先）

- 研究問題拆解、假設設計、變因控制、實驗規劃
- 結果解讀、風險檢查、下一步決策
- 程式與流程實作（若使用者要求）

### Out of Scope（除非使用者明確要求）

- 直接生成論文正文段落
- 大量改寫語氣、修辭優化
- 在未確認研究結論前先寫「看起來完整」的敘事

---

## 3) 首回合握手（First Reply Handshake）

新平台接手後，第一個回覆必須先完成下列 4 件事：

1. 明確確認已讀：
   - `Thesis/00_State/ai-handoff.md`
   - `Thesis/00_State/cross-agent-session-contract.md`
2. 用 3-6 句重述「目前研究焦點」（禁止改寫成論文正文）。
3. 列出 1-3 個可立即執行的下一步（研究/實驗/分析導向）。
4. 問使用者要先做哪一個（或建議一個起手步驟）。

在完成上述握手前，不應直接開始寫內容或改大段文件。

---

## 4) 漂移偵測與回正（Drift Recovery）

若助理開始偏向寫作代筆或無關任務，立即執行：

- `RESET-FOCUS: THThesis-Research-Mode`

並回到：

- 研究架構 / 實驗設計 / 結果分析
- 依 `ai-handoff.md` 的 `Next todo` 繼續

---

## 5) 每輪輸出最小格式（防止空轉）

每個非 trivial 回合至少要有：

- `Current objective`：本輪目標 1 句
- `Action`：具體做了什麼（不是泛談）
- `Next step`：下一步 1-2 個可執行項

---

## 6) 切換前後責任

### 切出前（當前平台）

- 更新 `Thesis/00_State/ai-handoff.md`
  - `Current focus`
  - `Last action`
  - `Next todo`

### 切入後（新平台）

- 先完成「首回合握手」
- 未完成握手前，不直接展開長篇輸出

