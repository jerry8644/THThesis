# THThesis 專案導航

## 你自己先看哪裡

如果是你自己要回來看筆記，先不要進 `cowork/`，直接看：

- [notes/README.md](notes/README.md)
- [notes/00_入口.md](00_入口.md)
- [notes/01_現在做到哪裡.md](01_現在做到哪裡.md)
- [notes/03_下一步.md](03_下一步.md)

AI quick start:
- 預設先讀 `README.md`
- 再讀 `cowork/state/current-experiment-context.md`
- 只有 resume work 時才補讀 `cowork/state/ai-handoff.md`

按內容性質分類，讓 Code / Cowork / Codex 都能快速找到需要的東西。

---

## 研究知識庫 `cowork/`

這區主要保留給 AI / 系統 / 詳細研究紀錄使用，你平常不用從這裡開始看。

| 連結 | 說明 |
|------|------|
| [state.md](cowork/state/state.md) | 目前做到哪、下一步 |
| [decisions.md](cowork/state/decisions.md) | 已定案決策 |
| [ai-handoff.md](cowork/state/ai-handoff.md) | 跨工具接力狀態 |
| [backlog.md](cowork/state/backlog.md) | 想做但還沒做 |
| [kanban.md](kanban.md) | 各 AI 工具進行中任務 |
| [daily-notes.md](cowork/notes/daily-notes.md) | 整體脈絡與即時想法 |

### 研究階段 `cowork/phases/`

| 連結 | 說明 |
|------|------|
| [phase2/](cowork/phases/phase2/) | 只保留 Phase2D 核心檔 |
| [phase3/](cowork/phases/phase3/) | 只保留主線結果檔 |
| [related-work/](cowork/phases/related-work/) | 相關工作比較 |
| [problem/](cowork/phases/problem/) | 研究問題定義 |

### 其他研究資料

| 連結 | 說明 |
|------|------|
| [specs/](cowork/specs/) | 只保留目前還需要的規格 |

---

## 程式碼 `code/`

| 位置 | 內容 |
|------|------|
| `code/src/` | 核心 pipeline 模組 |
| `code/scripts/` | 可執行腳本，見 [scripts/README.md](code/scripts/README.md) |
| `code/configs/` | 實驗設定檔 |

---

## 資料 & 結果

| 位置 | 內容 |
|------|------|
| `data/` | 原始資料（Phyphox、Route A、公開資料集） |
| `results/phase1/` `phase2/` `phase3/` | 實驗輸出 |
| `results/dataset_cache/` | 處理後資料快取 |
| `papers/` | 文獻 PDF |

---

## 工具 & 基礎設施

| 位置 | 內容 |
|------|------|
| `tools/` | Telegram bridge 等輔助工具 |
| `requirements.txt` | Python 依賴 |

---

## 歸檔 `archive/`

舊東西保留但不礙事，平常不必看。

---

## 常用指令

- Research Supervisor：`python3 code/scripts/thesis_research_supervisor.py --hours 6`
- Workflow Optimizer：`python3 code/scripts/workflow_optimizer.py --daemon`
- 論文搜尋：使用 Firefox + Computer Use，流程見 `$ththesis-paper-search`

---

## 目錄樹

```
THThesis/
├── cowork/             # 研究知識庫（.md 為主）
│   ├── state/            # 專案狀態、決策、handoff
│   ├── phases/           # 各階段研究紀錄
│   ├── notes/            # 日記、GPT 對話、個人筆記
│   └── specs/            # 少量保留的實驗規格
├── code/                 # 程式碼
│   ├── src/              # 核心模組
│   ├── scripts/          # 執行腳本
│   └── configs/          # 設定檔
├── data/                 # 原始資料
├── results/              # 實驗輸出
├── papers/               # 文獻 PDF
├── tools/                # 輔助工具
└── archive/              # 歸檔
```
