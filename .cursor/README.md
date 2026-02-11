# Cursor IDE Configuration

This repo uses **Cursor** as the primary IDE. Shared config (tasks, launch, settings) lives in `.vscode/`.

## Organization

| Type | Location | Purpose | When loaded |
|------|----------|---------|-------------|
| **Rules** | `.cursor/rules/*.mdc` | Universal behavioral constraints | Always (every conversation) |
| **Skills** | `.cursor/skills/*/SKILL.md` | Domain knowledge & workflows | On demand (when task matches) |
| **Subagents** | `.cursor/agents/*.md` | Specialized isolated agents | Delegated to when triggered |
| **Commands** | `.cursor/commands/*.md` | User-triggered shortcuts (`/name`) | When user types `/` in chat |

## Rules (always active)

| Rule | What it enforces |
|------|-----------------|
| `research-mindset.mdc` | Research thinking > engineering shortcuts. Auto progress tracking. Auto risk checking. Plain language. |

Key behaviors enforced by the rule:
- **Auto-record**: Agent 自動把進度寫進 daily-notes 和 ground truth，不需要使用者提醒
- **Auto-risk-check**: Agent 在使用者承諾做法、解讀結果、準備推進時自動跑 risk check

## Skills (loaded on demand)

| Skill | When to use |
|-------|-------------|
| `ththesis-research-modes` | Entering a research phase: Mode I (idea), E (experiment), A (analysis), W (writing) |
| `ththesis-mcp-workflow` | Using MCP commands, managing ground truth state, navigating the research workflow |

## Subagents (isolated context)

| Agent | When delegated | What to pass |
|-------|---------------|--------------|
| `research-critic` | User commits to approach / interprets results / wants to proceed | The specific proposal + current state excerpt + phase |
| `state-sync` | User says "Mode S" | Summary of confirmed facts, decisions, and next steps from conversation |

## Commands (user-triggered)

| Command | Usage | Purpose |
|---------|-------|---------|
| `/new-session` | Type in chat | Load all state + daily-notes + recent results, summarize where we left off |

## Design Rationale

- **Rule**: Short, universal constraint. Applied to EVERY conversation. Includes forced auto-behaviors.
- **Skill**: Domain knowledge loaded only when relevant. Saves context window.
- **Subagent**: Isolated specialist with strict behavioral boundary. Gets its own context.
- **Command**: User-initiated shortcut for common workflows.
- **MCP**: State management system with approval gate (see project root `README.md`).

## Related Config

- MCP & tasks: [.vscode/mcp-setup.md](../.vscode/mcp-setup.md)
- Extensions: `.vscode/extensions.json`
- Codex skills: `~/.codex/skills/ththesis-*` (idea-discussion, mcp orchestration)
