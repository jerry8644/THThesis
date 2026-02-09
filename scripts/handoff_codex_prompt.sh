#!/usr/bin/env bash

# Print a minimal prompt for using THThesis in OpenAI Codex / VSCode / terminal AI.
# Usage:
#   bash scripts/handoff_codex_prompt.sh
# Then copy-paste the output into Codex.

cat <<'EOF'
這個 repo 是 THThesis。

請先讀這個說明檔，之後完全依照裡面的規則行動：
- Thesis/00_State/ai-handoff-codex-instructions.md

那個檔案會告訴你：
- 要先讀哪些狀態檔（ai-handoff/state/DailyNotes）
- 第一次回應要先做怎樣的總結與 todo
- 之後每次完成一個實質步驟，要怎麼更新 ai-handoff.md 和 DailyNotes.md
EOF

