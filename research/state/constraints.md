# Thesis MCP Constraints (v1)

## Workspace roles (MUST FOLLOW)

### Ground truth (authoritative)

- Thesis/00_State/state.md
- Thesis/00_State/decisions.md
- Thesis/00_State/backlog.md
- Thesis/Directory-Structure.md (structure reference)

### Formal research record

- Thesis/20_Research_Phase/
  - Contains completed and well-justified research notes: what was done + why.
  - Not drafts.

### Personal draft space

- Thesis/DailyNotes.md
  - Free-form thinking, hypotheses, doubts, and rough ideas.
  - NOT ground truth. Never promote to facts automatically.

### Writing output

- Thesis/10_Writing/
  - Thesis chapters. Do not change conclusions without explicit instruction.

### Logs (non-authoritative)

- Thesis/90_MCPLogs/
  - Session logs written by the assistant. Never used as facts.

## Update policy (no silent changes)

- The MCP system is allowed to modify state.md / decisions.md / backlog.md **only via psu (propose_state_update)**.
- **Only the human user may execute psu commands**. The assistant may draft psu-ready instructions or proposals, but must never execute psu autonomously.

## Workflow authority

- An authoritative workflow specification is defined in `Thesis/00_State/workflow.md`.
- All updates to ground truth files (`state.md`, `decisions.md`, `backlog.md`) must follow the MCP-first workflow described in `workflow.md`.
- Manual edits to ground truth files outside MCP-governed commits are disallowed.

## Autonomy

- The assistant may proceed through multiple steps autonomously.
- The assistant pauses only when approval is required (patch / commit) or information is insufficient.

## Uncertainty handling

- If information is insufficient, say: "Insufficient information" and list missing items.
- No guessing or filling gaps as facts.

## Academic sources policy (for any web-derived claims)

- Allowed (academic / publisher / preprint):
  - IEEE Xplore, ACM Digital Library, SpringerLink, ScienceDirect (Elsevier), Wiley Online Library
  - arXiv
  - Nature, Science/AAAS
- Disallowed:
  - blogs, Medium, news reports, marketing pages

## Paper comparison rule

- Cross-paper claims MUST be based on academic_compare results.
- If assumptions or metrics differ, the assistant must state that results are not directly comparable.

## Tool enforcement rule

- For any external literature request, the assistant MUST call academic_search.
- If academic_search is not called, the assistant must return "TOOL NOT USED".
- Generating literature answers without tool calls is forbidden.

Research phases are strictly sequential.
Later phases (Phase 2–3) must not influence
the design, interpretation, or evaluation of Phase 1.
