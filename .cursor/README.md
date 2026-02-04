# Cursor IDE

This repo is set up for **Cursor** as the primary IDE. Shared config (tasks, launch, settings) lives in **`.vscode/`** and is used by both Cursor and VS Code.

- **Open project**: `cursor .`
- **MCP & tasks**: See [.vscode/mcp-setup.md](../.vscode/mcp-setup.md)
- **Extensions**: Cursor uses the same extension IDs where applicable; recommendations are in `.vscode/extensions.json`.

Codex CLI is resolved from Cursor’s extension install path when not on `PATH` (see `start-thesis-mcp.sh` and `tools/codex_telegram_bridge/`).
