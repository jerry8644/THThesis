# Codex Telegram Bridge

把本機 Codex/MCP 的進度推送到 Telegram，並把 Telegram 訊息寫入 repo 的 inbox（預設 `results/inbox/`）讓 MCP watcher 建立 job。

## 安裝 / 移植到其他 repo

把整個資料夾 `tools/codex_telegram_bridge/` 複製到目標 repo 的任意位置即可。

此 bridge 的「狀態與設定」預設放在目標 repo 的 `.codex/`（不在本資料夾內），所以移動 folder 不會帶走 token/state。

建議在目標 repo 的 `.gitignore` 加上：
- `.codex/telegram_bridge.json`
- `.codex/telegram_bridge.state.json`
- `.codex/telegram_bridge.token`
- `.codex/telegram_bridge.pid`
- `.codex/telegram_bridge.log`

## 使用（一次設定）

1) 用 Telegram 的 @BotFather 建立 bot，拿到 token。

2) 一次完成（推薦：會提示你輸入 token、建立 config、然後前景啟動；用完 Ctrl-C 結束）：

`./tools/codex_telegram_bridge/once.sh`

3) 在 Telegram 對 bot 發：

- `/bind`
  - 你也可以在群組裡對 bot 發 `/bind`，這樣 bot 就會允許從該群組收指令。

## 手機端常用

- 直接送一段純文字＝丟給 Codex（接續目前選到的 session）並回你回答
- 送出後會先回 `Received. Processing…`（含 `req`），代表已成功送到 bridge 並排隊處理
- `/sessions`：列出這個 repo 的本地對話（精簡主題），用 `/session <n>` 切換
- `/active`：看目前選到哪個 session
- `/history 8`：把目前 session 的最後幾輪對話貼出來（手機用來 follow 進度）
- `/new <prompt>`：用 Telegram 開一個全新的 Codex 對話，並自動切換過去
- `/model gpt-5.2-codex`：切換之後的對話用哪個模型（不填只顯示目前設定）
- `mode=inbox`：直接送一段純文字＝預設等同 `/job <intent>`（寫入 `inbox_dir`）
- `/toggle off`：暫停推送（仍可收指令）
- `/cat results/xxx.md`、`/tail .codex/mcp_server.log 200`：遠端讀檔

## 設定

預設設定檔：`<repo>/.codex/telegram_bridge.json`

你也可以用 `CODEX_TG_CONFIG` 指定設定檔路徑，或用 `CODEX_TG_REPO` 強制指定 repo root。

範例：`tools/codex_telegram_bridge/telegram_bridge.example.json`

如果 Telegram 回覆「找不到 codex CLI」，請用其中一種方式：
- 在 shell 設定：`export CODEX_BIN='/abs/path/to/codex'`
- 或在 `<repo>/.codex/telegram_bridge.json` 增加：`"codex_bin": "/abs/path/to/codex"`

## Remote 模式

（已移除）
