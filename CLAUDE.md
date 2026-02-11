# THThesis — Claude Code 使用指南

## 工作區

這個 repo 的根目錄是 `/Users/jerry/Desktop/THThesis`。

## 主要讀取範圍

| 資料夾 | 用途 |
|--------|------|
| `code/` | 程式碼（src, scripts, configs） |
| `cowork/state/` | 專案目前狀態、決策、handoff |
| `cowork/specs/` | 實驗規格（新任務從這裡開始） |
| `data/` | 原始資料（跑實驗時用） |
| `results/` | 實驗輸出（看結果時用） |

## 不需要主動讀取

- `cowork/phases/` — 研究紀錄，除非明確討論研究設計
- `cowork/writing/` — 論文草稿
- `cowork/reports/` — 綜整報告
- `cowork/notes/` — 個人日記
- `papers/` — 文獻 PDF
- `archive/` — 歸檔，不需要看

## 開始新任務的流程

1. 讀 `cowork/state/ai-handoff.md` — 了解目前進度
2. 讀 `cowork/specs/` 中對應的 spec — 了解要做什麼
3. 看 `code/` 裡的相關程式碼
4. 做完後更新 `cowork/state/ai-handoff.md`
