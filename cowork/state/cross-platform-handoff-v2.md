# Cross-Platform Handoff v2（Cursor / Codex / Claude）

## 目標

解決兩個痛點：

1. 切平台後進度不同步
2. 助理角色定位漂移（例如過度聚焦論文寫作，而不是研究架構設計）

---

## 核心設計

### Layer 1：狀態單一真相來源

- `Thesis/00_State/ai-handoff.md`
- 只放「可接手」資訊：Current focus / Last action / Next todo

### Layer 2：角色與邊界鎖

- `Thesis/00_State/cross-agent-session-contract.md`
- 固定規則：
  - 預設是研究架構/實驗/分析討論
  - 非明確 `Mode W` 不寫論文正文
  - 漂移時用 `RESET-FOCUS: THThesis-Research-Mode` 回正

### Layer 3：平台專屬接手規範

- Codex: `Thesis/00_State/ai-handoff-codex-instructions.md`
- Claude: `Thesis/00_State/ai-handoff-claude-instructions.md`
- 回 Cursor: `Thesis/00_State/ai-handoff-from-external-instructions.md`

三份規範已統一要求：
- 先讀 `ai-handoff.md` + `cross-agent-session-contract.md`
- 第一回合先握手（摘要 + 下一步），再開始做事

### Layer 4：動態 prompt 產生器

- `scripts/generate_handoff_prompt.py`
- 由 `ai-handoff.md` 自動抓：
  - Current focus
  - Last action
  - Next todo
- 自動產生可貼上的跨平台 prompt，避免每次手打。

---

## 操作方式（最短流程）

### Cursor -> Codex

```bash
bash scripts/handoff_codex_prompt.sh
```

### Cursor -> Claude

```bash
bash scripts/handoff_claude_prompt.sh
```

### 外部 AI -> Cursor

```bash
bash scripts/handoff_cursor_prompt.sh
```

把輸出整段貼到目標平台即可。

---

## 首回合驗收標準（是否接手成功）

目標平台第一個回覆必須同時滿足：

1. 明確說已讀必讀檔案
2. 用 3-6 句重述研究焦點（不是論文正文）
3. 列出 1-3 個研究/實驗/分析導向下一步
4. 回問你先做哪個

任一缺失都視為接手失敗，直接貼：

- `RESET-FOCUS: THThesis-Research-Mode`

並要求重做首回合握手。

---

## 維運規則

每次完成 non-trivial 工作後，更新：

- `Thesis/00_State/ai-handoff.md`
- （必要時）`Thesis/DailyNotes.md`

原則：不追求長文，追求「下一位助理 30 秒內可接手」。

