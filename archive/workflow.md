## Phase 2 Governance: Minimal-Assumption Evaluation

Phase 2 is defined as a structured evaluation of which minimal, defensible assumptions are necessary for stabilizing candidate generation, following Phase 1 results.

Phase 2 MUST adhere to the following constraints:
- No use of ground truth alignment, precision/recall, or event accuracy metrics.
- No predefined event definitions.
- Each assumption must be evaluated independently against a fixed baseline.
- Improvements must be assessed using label-free, quantitative stability criteria only.

Allowed evaluation criteria include:
- Temporal regularity measured via inter-peak interval variability.
- Within-record consistency measured via cross-segment structural similarity.
- Cross-condition (e.g., walking speed) consistency measured via relative variability.

Any Phase 2 investigation that violates these constraints is considered out of scope.

---

## Repo automation (MCP server): auto git commit & push

When you start the MCP server via `./start-thesis-mcp.sh`, the server can automatically run:
`git add` → `git commit` → `git push` **after each job completes**.

- Default: enabled (`MCP_AUTO_GIT_PUSH=1`)
- Disable for a session: `export MCP_AUTO_GIT_PUSH=0`

Notes:
- It stages a thesis-focused allowlist (e.g., `Thesis/`, `scripts/`, `src/`, `configs/`, and Markdown summaries) and avoids huge `results/jobs/`.
- If `git push` fails (auth/network), the job still completes; check the server log for `auto-git:` messages.
