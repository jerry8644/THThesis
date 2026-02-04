# AI Agent Instructions for THThesis

## Project Overview

**THThesis** is a gait event detection research project combining heuristic signal processing with pseudo-label filtering and learning-based refinement for IMU data from iPhone accelerometer/gyroscope sensors.

**Key constraint**: Research state is controlled via MCP (Model Context Protocol) commands—AI agents NEVER directly edit ground truth files.

## Architecture

### Two-Root Workspace Structure

- **`Thesis/`**: Research thinking, documentation, and state (single source of truth)
  - `00_State/`: Canonical files (`state.md`, `decisions.md`, `backlog.md`) — update ONLY via MCP
  - `20_Research_Phase/`: Completed formal research notes
  - `DailyNotes.md`: Scratch thinking (non-authoritative)
- **`THThesis/`**: Code, data, scripts, and experimental outputs
  - `src/`: Reusable Python modules (heuristic pipeline, phase analyses)
  - `scripts/`: Entry points (run_pipeline.py is the primary orchestrator)
  - `data/raw/`: Original CSV sensor data (read-only)
  - `results/`: Output artifacts (CSVs, PNGs, JSONL logs)

### Research Pipeline Phases

1. **Phase 1**: Heuristic baseline (peak detection + noise rejection)
2. **Phase 2**: Pseudo-label filtering (walking-bout segmentation, temporal sanity checks)
3. **Phase 2A–C**: Variant experiments (axis stability, local extrema, completeness)
4. **Phase 3+**: Learning-based refinement (planned)

Output per dataset: `*_phase1_events.csv`, `*_pseudo_labels.csv`, overlay PNGs, Δt analysis PNGs.

## Critical Developer Workflows

### Running Experiments

Entry point: `scripts/run_pipeline.py` with key=value CLI arguments:

```bash
# Phase 1 heuristic baseline
python scripts/run_pipeline.py mode=baseline

# Phase 2 filtering variants
python scripts/run_pipeline.py mode=phase2 axis=xyz weight=0.25

# Phase 2B local extrema variant
python scripts/run_pipeline.py mode=phase2b_extrema dataset=iphone_walk_normal_60_sec
```

All arguments are parsed into a dict; see `_parse_args()` and `_get()` helpers. Supports lists: `datasets=walk_slow,walk_fast`.

### Result Summaries

After running experiments, check results:

```bash
# List recent outputs in results/
sr -> summarize_results {"path": "results"}
```

Results organize by dataset folder and phase: `results/{dataset}/{phase}/`.

### Code Organization Rules

- **Keep scripts thin**: `run_pipeline.py` is intentionally minimal; actual logic lives in `src/`.
- **venv re-execution**: Scripts auto-detect and re-exec under venv if available (lines 17–19 in run_pipeline.py).
- **Signal processing conventions**: Absolute acceleration magnitude is primary (computed from XYZ components); static 10s walkway is the noise reference.

## Project-Specific Patterns & Conventions

### MCP-First State Management

**Never manually edit** `state.md`, `decisions.md`, or `backlog.md`. Instead, generate MCP commands:

- `psu` (propose_state_update): Commit confirmed conclusions to state
- `prpnc` (propose_research_phase_note): Formalize completed research into `20_Research_Phase/`
- `aml` (append_mcp_log): Log actions taken (facts only, no reasoning)
- `adn` (append_daily_notes): Record uncertain ideas before they mature
- `atk` (append_thesis_kanban_conversation): Link AI tool conversations to task board

**Workflow principle**: Discussion → Conclusion → MCP commit → Ground truth update.

### Dataset Naming & Modes

Four walking conditions:

- `iphone_walk_static_10_sec` — Reference noise (peaks only, no gait events)
- `iphone_walk_slow_60_sec` — Slow walking
- `iphone_walk_normal_60_sec` — Normal pace
- `iphone_walk_fast_60_sec` — Fast walking

Each dataset in `data/raw/{dataset_name}/` contains CSV with columns: `Time (s)`, `Absolute acceleration (m/s^2)`.

### Key Data Structures

**Signal representation**:

```python
t = df["Time (s)"].to_numpy()  # seconds, normalized to start at 0
signal = df["Absolute acceleration (m/s^2)"].to_numpy()  # magnitude
```

**Event/label CSVs** (output):

- Columns: `time_s`, `confidence`, (optional) `axis`, `reasoning`
- Phase 1: Peak-based events with amplitude + consistency scores
- Phase 2: Filtered events with walking-bout context, temporal Δt validation

### Configuration & Parameterization

Experiments are parameterized via CLI and optionally `configs/*.json`:

- Example: `phase2_axis_stability_example.json` defines sweep ranges for axis weighting
- Parse via `_float_tag()` for directory-safe names: `0.25` → `w0p25`

## Integration Points & Dependencies

### External Dependencies

- `numpy`, `pandas`: Array/dataframe operations
- `scipy.signal`: Peak detection (`find_peaks`)
- `matplotlib`: Plotting overlays and Δt analysis
- `mcp`: MCP server protocol for Thesis management
- `requests`: HTTP calls (Codex Cloud integration)

### MCP Server (`thesis_mcp_server.py`)

This project implements a custom MCP server supporting:

- Workspace state loading (`load_workspace_state`)
- Logging & daily notes appends
- Research phase note proposals
- Academic paper search/fetch
- Code read/edit/commit workflows
- Task execution via `run_task` (subprocess with timeout)
- Result summarization

**Key pattern**: Long-running tasks are executed speculatively with result delivery via callback or polling.

## Red Flags & Constraints

- ❌ **Do NOT manually edit state.md / decisions.md / backlog.md** — Always use MCP
- ❌ **Do NOT assume OS paths** — Use pathlib and relative references where possible
- ✅ **Do use venv Python** — Scripts auto-detect and re-exec under `venv/bin/python`
- ✅ **Do organize code in src/** — Keep scripts as thin entry points
- ✅ **Do log via aml** — Track what actually ran, not hypothetical plans

## Shorthand for Common Commands

When working with research state:

- `lws` → Load full workspace state
- `psu` → Propose state update (commit finding)
- `prpnc` → Finalize research phase note
- `aml` → Log session actions (MCP log)
- `gns` → Get next tentative state
- `rt` → Run task via MCP (scripts/run_pipeline.py or custom)

See `shorthand.md` for full reference.

## Example: Adding a New Analysis Phase

1. Create `src/phase_X_analysis.py` with `def run_phase_X_analysis(...):`
2. Import and wire in `scripts/run_pipeline.py` main()
3. Add CLI parsing for new mode (e.g., `mode=phaseX`)
4. Output results to `results/{dataset}/phaseX/`
5. Log progress via `aml` → Record facts in MCP log
6. When mature, formalize via `prpnc` → Add to `20_Research_Phase/`

## References

- [INDEX.md](INDEX.md) — 專案導航（給人看的 vs 收好的）
- [Thesis Workflow](Thesis/00_State/workflow.md) — MCP-first process documentation
- [Phase Protocols](Thesis/20_Research_Phase/) — Formal research records
- [Daily Notes](Thesis/DailyNotes.md) — Current thinking (non-authoritative)
