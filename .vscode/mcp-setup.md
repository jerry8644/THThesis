# VS Code Thesis MCP Setup Guide

## Overview

This workspace is configured to use a custom **Thesis MCP Server** that integrates with your research workflow, providing tools for state management, code editing, and task execution directly within VS Code.

## Quick Start

### 1. Open Workspace

```bash
cd /Users/jerry/Desktop/THThesis
code .
```

### 2. Initialize Virtual Environment (Automatic)

When you open the workspace, the `thesis-check-venv` task runs automatically via `runOptions.runOn: folderOpen`. This creates and activates the `.venv/` virtual environment.

If it doesn't run automatically:

- Press `⌘+Shift+B` (or `Ctrl+Shift+B` on Linux/Windows)
- Select "thesis-check-venv" from the dropdown
- Select "Run Task"

### 3. Start Thesis MCP Server

#### Option A: Via Tasks (Recommended)

1. Press `⌘+Shift+B` (Command Palette: "Run Task")
2. Select "Start Thesis MCP"

This runs `./start-thesis-mcp.sh`, which:

- Sets up environment variables (`MCP_THESIS_DIR`, `MCP_THTHESIS_DIR`, etc.)
- Launches the MCP server via stdio
- Exposes MCP tools to Copilot Chat

#### Option B: Via Debug Configuration

1. Go to the Debug panel (left sidebar)
2. Select "Thesis MCP Server" from the dropdown
3. Click the green play button or press `F5`

### 4. Test the Setup

To verify the MCP server is working:

1. Press `⌘+Shift+B` → Select "Start Thesis MCP (selftest)"
2. Watch for `[selftest]` output indicating successful tool registration

## Available Tasks

| Task                          | Purpose                           | Shortcut          |
| ----------------------------- | --------------------------------- | ----------------- |
| `thesis-check-venv`           | Create/verify virtual environment | Auto-runs on open |
| `Start Thesis MCP`            | Launch MCP server                 | `⌘+Shift+B`       |
| `Start Thesis MCP (selftest)` | Launch with built-in tests        | `⌘+Shift+B`       |
| `Run Pipeline`                | Execute baseline gait detection   | `⌘+Shift+B`       |
| `Summarize Results`           | Display latest results summary    | `⌘+Shift+B`       |

## File Structure

```
.vscode/
├── settings.json       # Python environment & editor settings
├── extensions.json     # Recommended VS Code extensions
├── launch.json         # Debug configurations
├── tasks.json          # Build/run tasks
└── mcp-setup.md        # This file
```

## Python Environment

- **Path**: `.venv/bin/python`
- **Auto-detection**: Configured in `settings.json` as `python.defaultInterpreterPath`
- **Activation**: Tasks automatically source `.venv/bin/activate`

To manually activate:

```bash
source .venv/bin/activate
```

## MCP Server Configuration

The MCP server is launched with the following environment variables (set in `start-thesis-mcp.sh`):

| Variable                         | Default     | Purpose                   |
| -------------------------------- | ----------- | ------------------------- |
| `MCP_THESIS_DIR`                 | `./Thesis/` | Research state root       |
| `MCP_THTHESIS_DIR`               | `.`         | Code/scripts root         |
| `MCP_CODEX_ENV_ID`               | `THThesis`  | Environment identifier    |
| `MCP_CLOUD_RESULT_MODE`          | `local`     | Local mode (no tunneling) |
| `MCP_CALLBACK_PORT`              | `3334`      | Callback server port      |
| `MCP_WATCHDOG_HEARTBEAT_SECONDS` | `60`        | Status poll interval      |

To override any setting, prefix the task with environment variables:

```bash
MCP_CLOUD_RESULT_MODE=callback bash start-thesis-mcp.sh
```

## Copilot Chat Integration

Once the MCP server is running, Copilot Chat automatically discovers all available tools. Use them directly in chat:

```
@workspace Help me update the research state about Phase 2D findings.
```

Common MCP commands exposed to Copilot:

- `load_workspace_state` — Fetch current research status
- `propose_state_update` — Commit findings to canonical state
- `append_daily_notes` — Record tentative thinking
- `run_task` — Execute scripts/run_pipeline.py with arguments
- `summarize_results` — Generate result summaries
- `code_read`, `code_edit_propose`, `code_edit_commit` — Manage code changes

## Troubleshooting

### MCP Server Won't Start

1. Check that `mcp-proxy`, `ngrok`, and `python3` are installed:
   ```bash
   which mcp-proxy ngrok python3
   ```
2. Verify venv is active:
   ```bash
   python --version
   ```
3. Check for port conflicts:
   ```bash
   lsof -i :3333 :3334
   ```

### Venv Not Activating

- Force recreation: `rm -rf .venv/` then run `thesis-check-venv` task
- Verify Python 3.9+: `python3 --version`

### Copilot Chat Not Seeing Tools

1. Restart VS Code: `⌘+Shift+P` → "Developer: Reload Window"
2. Ensure MCP server is running (check Output panel for server logs)
3. Check browser console for Copilot Chat errors

## Environment Variables in start-thesis-mcp.sh

Edit these paths if your setup differs:

```bash
THESIS_ROOT="/Users/jerry/Desktop/THThesis"
SERVER_PY="$THESIS_ROOT/thesis_mcp_server.py"
VENV_PY="$THESIS_ROOT/.venv/bin/python"
```

## Related Documentation

- [Thesis Workflow](../Thesis/00_State/workflow.md) — MCP-first research process
- [Shorthand Reference](../shorthand.md) — Quick MCP command reference
- [Thesis MCP Server](../thesis_mcp_server.py) — Full server implementation

---

**Last Updated**: 2026-01-22
