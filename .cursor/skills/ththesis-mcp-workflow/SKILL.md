---
name: ththesis-mcp-workflow
description: MCP command reference and research workflow for THThesis. Use when executing MCP commands (psu, adn, aml, atk, rt, etc.), managing ground truth state, or navigating the research workflow. Trigger on MCP shorthand commands or state update requests.
---

# THThesis MCP Workflow

## Core Principle

> All ground truth updates (state / decisions / backlog) MUST be via MCP commands, never by manual file editing.

## Ground Truth Files (Single Source of Truth)

| File            | Role                                      | Auto-write? |
| --------------- | ----------------------------------------- | ----------- |
| `state.md`      | Current accepted research state           | via psu     |
| `decisions.md`  | Irreversible or hard-to-reverse decisions | via psu     |
| `backlog.md`    | Approved but not yet executed work         | via psu     |
| `research/notes/daily-notes.md` | Free thinking (non-authoritative)         | 直接寫入    |

## Auto-Recording Policy

Agent 必須主動記錄，不需要使用者同意或要求：

- **DailyNotes**：討論中出現想法、疑慮、觀察 → 直接 append 到 `Thesis/research/notes/daily-notes.md`（非權威，多記無害）
- **Ground truth (psu)**：出現結論、決策、下一步 → 立刻產出並執行 psu（MCP 系統本身有 approval gate，Agent 不需要額外問使用者）
- **Session log (aml)**：實驗跑完、任務完成 → 立刻執行 aml

不要問「要不要記錄」。直接做。

## Workflow Cycle

`A → B → B1 → B2 → C → (D | E) → F → G → A`

| Step    | What happens                 | MCP                           |
| ------- | ---------------------------- | ----------------------------- |
| A→B     | Discussion (thinking zone)   | adn（自動記錄想法）          |
| B→B1    | Conclusion reached           | psu → state.md（自動執行）   |
| B1→B2   | Record tentative next step   | psu → state.md Next State    |
| B2→C    | Codex Cloud RA review        | None                          |
| C→D     | STOP (not worth pursuing)    | psu + adn                    |
| C→E     | PROCEED (worth pursuing)     | psu → backlog.md + aml       |
| E→F     | Experiment outsourcing       | None                          |
| F→G→A   | Results return → new cycle   | aml + psu → state.md         |

## Trigger Phrases (Hard Behavioral Triggers)

| Phrase                    | Action                           |
| ------------------------- | -------------------------------- |
| 「This can be locked」     | Stop discussion, output MCP only |
| 「Update state」           | psu → state.md                   |
| 「Move to backlog」        | psu → backlog.md                 |
| 「Record this as action」  | aml                              |
| 「Mode S」                 | Delegate to state-sync subagent  |

## MCP Command Reference

### State & Record Commands

| Command | Purpose | Target |
|---------|---------|--------|
| `psu` | Propose state update | state.md / decisions.md / backlog.md |
| `adn` | Add to Daily Notes (tentative ideas) | research/notes/daily-notes.md |
| `aml` | Add to MCP Logs (session facts) | 90_MCPLogs/ |
| `atk` | Add to Thesis Kanban | Thesis Kanban.md |

### psu format

```
psu
file: <state.md | decisions.md | backlog.md>
append: <確定的結論>
rationale: <為什麼這樣做>
confidence: 0.xx
```

Section replacement variant:
```
psu
file: state.md
section_title: Next State (Tentative)
replace_content: |
...
```

### Research & Code Commands

| Command | Purpose |
|---------|---------|
| `prpn`  | Check if idea is mature enough for thesis paragraph (read-only) |
| `prpnc` | Write research paragraph to research/phases/ |
| `lws`   | Load workspace state |
| `gns`   | Get Next State (Tentative) |
| `as`    | Academic search |
| `af`    | Academic fetch |
| `cr`    | Code read |
| `cep`   | Code edit proposal (no write) |
| `cec`   | Code edit commit |
| `rt`    | Run task/experiment |
| `sr`    | Show results |
| `gcs`   | Generate Codex Cloud status check prompt |
| `gcb`   | Generate Codex Cloud backlog execution prompt |

## Agent Roles

| Role | Responsibility |
|------|---------------|
| Cursor (local) | Write code, run scripts, read/write repo, auto-execute MCP commands |
| Codex Cloud | Non-blocking tasks, external review, long experiments |
| MCP | State management system (psu approval gate) |
| Research Supervisor | Auto-iteration: critic → action tasks |

## Constraints (from constraints.md)

- Academic sources only (IEEE, ACM, Springer, arXiv, Nature, Science)
- Cross-paper claims MUST use academic_compare
- Literature requests MUST call academic_search (no hallucinated citations)
- Research phases are strictly sequential (later phases must not influence earlier)
