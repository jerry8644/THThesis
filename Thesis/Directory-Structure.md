This workspace has **two roots**:

- `Thesis/` (this folder): thesis notes, writing, and research state.
- `THThesis/` (sibling project folder): code, data, scripts, and experiment artifacts.

## Thesis/ (notes & writing)

```
Thesis/                                  
├── 00_State/                            # 研究的「當前狀態與決策中樞」
│   ├── state.md                         # 記錄目前研究做到哪、下一步是什麼
│   ├── decisions.md                     # 已經做過且不打算輕易推翻的重要決策
│   ├── backlog.md                       # 想做但還沒做、暫時不處理的事情清單
│   ├── workflow.md                      # MCP-first research workflow
│   └── constraints.md                   # 研究受到的現實限制與假設前提
├── 10_Writing/                          # 論文實際撰寫用的草稿與章節內容
├── 20_Research_Phase/                   # 各研究階段的實作與紀錄
├── 30_Research_Papers/                  # 相關研究整理
├── 90_MCPLogs/                          # MCP相關的操作與對話紀錄
├── Index.md                             # 整個 Thesis 專案入口
├── DailyNotes.md                        # 每次研究工作的日常紀錄與即時想法
├── Directory-Structure.md               # 專案結構
```

### Meaning of key folders
- **00_State**: single source of truth (ground truth). Only update via approved patches.
- **10_Writing**: thesis chapters (final writing).
- **20_Research_Phase**: completed, formal research notes (what was done + why).
- **30_Research_Papers**: paper PDFs and paper notes (academic sources).
- **90_MCPLogs**: assistant session logs (non-authoritative).
- **DailyNotes.md**: personal draft thinking space.

## THThesis/ (code & experiments)
### Overview
[THThesis](file:///Users/jerry/Desktop/THThesis) 
```
THThesis/
├── src/           # 正式使用的 Python 程式碼（可重用模組
├── scripts/
├── data/          # 與感測器相關的所有資料
│  ├─ raw/         # 原始 IMU 資料（CSV，唯讀）
│  └─ processed/   # 前處理後資料（濾波、切段、正規化）
├── results/       # 程式輸出結果（圖表、event CSV，可刪可重跑）
├── configs/
└── requirements.txt
```

### Rules
- Any new ideas go to `Thesis/DailyNotes.md`.
- Any *confirmed* research status goes to `Thesis/00_State/`.
- Any completed research work should be written up in `Thesis/20_Research_Phase/`.
- Code lives in `THThesis/`. Experiment outputs go to `THThesis/results/`.
### Dataset
```
├── iphone_walk_fast_60_sec/     # walking, fast speed, 60 seconds
├── iphone_walk_slow_60_sec/     # walking, slow speed, 60 seconds
├── iphone_walk_normal_60_sec/   # walking, normal speed, 60 seconds
└── iphone_walk_static_10_sec/   # standing still, 10 seconds
```
