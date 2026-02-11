# Research Workflow (MCP-first, Ground-Truth Controlled)

This workflow defines how research thinking, decisions, and records are managed.
Its core principle is:

> **All ground truth updates (state / decisions / backlog) MUST be executed via MCP commands, never by manual editing.**

ChatGPT acts as a research assistant for reasoning and validation.
MCP acts as the only mechanism for committing facts.

---

## Core Roles

- **ChatGPT**: Thinking, questioning, sanity checking, MCP command generator
- **Human (Author)**: Final acceptance / rejection of commits
- **MCP**: Ground truth commit system
- **Codex Cloud RA**: External reviewer / baseline experiment executor

---

## Canonical Files (Single Source of Truth)

- `state.md` – Current accepted research state
- `decisions.md` – Irreversible or hard-to-reverse decisions
- `backlog.md` – Approved but not yet executed work
- `daily-notes.md` – Free thinking only (non-authoritative, not part of workflow)

---

## Global Rules (Hard Constraints)

1. **ChatGPT MUST NOT directly modify any ground truth file.**
2. **Any update to state.md / decisions.md / backlog.md MUST be done via MCP (psu).**
3. **ChatGPT MUST proactively output MCP commands when a state change is implied.**
4. **Human approval is required to execute MCP commands.**
5. **Thinking ≠ Commitment. Only MCP commits facts.**

---

## Workflow Overview
A → B → B1 → B2 → C → (D | E) → F → G → A
---

## A → B: Discussion (Human Thinking Zone)

**Purpose**
- Explore ideas, interpret results, identify risks
- No facts are committed

**Rules**
- ❌ No MCP
- ❌ No ground truth updates
- ✅ Free discussion, doubts allowed

---

## B → B1: Acceptable State Identified

**Trigger**
- Human explicitly indicates acceptance  
  Examples:
  - “This conclusion is acceptable”
  - “This can be the current state”
  - “This is ready to be locked”

**ChatGPT Responsibility**
- Immediately generate:
  - `psu → state.md`

**MCP**
- ✅ psu (state.md)

---

## B1 → B2: Next State (Tentative)

**Purpose**
- Record possible next steps without commitment

**Rules**
- Must be explicitly marked as *Tentative*
- Does NOT imply execution

**Trigger**
- Human: “This can be noted as a possible next step”

**ChatGPT Responsibility**
- Generate:
  - `psu → state.md` (replace or append `Next State (Tentative)` section)

**MCP**
- ✅ psu (state.md)

---

## B2 → C: State Sanity Check (Codex Cloud RA)

**Purpose**
- Independent expert-style review
- No execution or coding

**Actions**
- Upload current `state.md` to Codex Cloud
- Request senior-researcher review

**MCP**
- ❌ None (no facts committed yet)

---

## C → D: STOP (Not Worth Proceeding)

**Trigger**
- Decision: Not worth pursuing

**ChatGPT Responsibility**
- Generate:
  - `psu → state.md` (record rejection)
  - `adn` (log rejected idea + reason)

**MCP**
- ✅ psu
- ✅ adn

---

## C → E: PROCEED (Worth Pursuing)

**Trigger**
- Decision: Worth further investigation

**ChatGPT Responsibility**
- Generate:
  - `psu → backlog.md` (add or update item)
  - `aml` (record “RA suggestion → backlog”)

**MCP**
- ✅ psu (backlog.md)
- ✅ aml

---

## E → F: Experiment Outsourcing (Codex Cloud RA)

**Purpose**
- Run baseline / sanity experiments externally
- No local execution

**Rules**
- ❌ No MCP
- ❌ No state updates

---

## F → G → A: Results Return → New Discussion Cycle

**Trigger**
- Experimental results are reviewed and accepted as factual

**ChatGPT Responsibility**
- Generate:
  - `aml` (record experiments executed)
  - `psu → state.md` (update research state)

**MCP**
- ✅ aml
- ✅ psu (state.md)

---

## Standard Trigger Phrases (Recommended)

The following phrases act as **hard behavioral triggers**:

- **“This can be locked.”**
  → ChatGPT must stop discussion and output MCP commands only.

- **“Update state.”**
  → ChatGPT outputs `psu → state.md`.

- **“Move to backlog.”**
  → ChatGPT outputs `psu → backlog.md`.

- **“Record this as action.”**
  → ChatGPT outputs `aml`.

---

## Key Design Philosophy

- Ideas are cheap; commits are expensive.
- Facts are written once, via MCP.
- Phase transitions are explicit.
- Pausing is allowed; ambiguity is not silently promoted.

---

## One-Line Summary

> **Think freely, commit sparingly, and let MCP be the only source of truth.**
