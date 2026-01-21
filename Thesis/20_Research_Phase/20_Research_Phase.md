# Phase 2-A Experiment Protocol: Directional Information vs Magnitude

## Purpose
Phase 2-A evaluates whether preserving directional information (single-axis acceleration) yields more stable, label-free temporal structure than acceleration magnitude, under the same minimal assumptions as Phase 1. No ground-truth alignment or event definition is used. The only new assumption is to avoid collapsing axes into magnitude.

## Alignment with Phase 1 Assumptions (Required)
All Phase 2-A runs **must** remain consistent with Phase 1 constraints and Phase 2 governance:
- No ground-truth labels, no accuracy metrics, no event definition.
- Full walking recordings are used (including turning, starts/stops, etc.).
- No steady-segment filtering or manual segment selection.
- Preprocessing identical across representations and consistent with Phase 1 (no additional band-pass filters unless explicitly documented as a sensitivity check).
- Fixed, minimal peak/structure definition applied uniformly across representations.

## Data Scope
- Datasets: slow, normal, fast walking recordings; static reference for noise floor comparison.
- Sampling rate and axes follow the raw data schema already used in Phase 1.

## Signal Representations (Representation Rules)
All representations use the **same preprocessing** and **identical downstream metrics**.

### R-MAG (Baseline)
- Compute acceleration magnitude: `|a| = sqrt(ax^2 + ay^2 + az^2)`.
- Use magnitude as the baseline representation for all metrics.

### R-AX (Single-Axis)
- Use each raw axis independently: `ax`, `ay`, `az`.
- Each axis is treated as a separate representation with no mixing or rotation.
- No axis renaming or alignment to global coordinates is performed.

## Axis Selection Policy
Axis selection is **not** permitted for analysis; all axes are evaluated in parallel.
- Report metrics for **each axis separately**.
- If an aggregate summary is required, use a **pre-registered, axis-agnostic rule**:
  - Default summary: median across axes (ax/ay/az).
  - No per-record or per-condition “best axis” selection is allowed.
- Any alternative summary rule must be defined before analysis and applied uniformly across all conditions.

## Controls
- **Static reference control**: Apply the same representation and metrics to static data to confirm that observed regularity is not present in noise.
- **Magnitude baseline control**: All comparisons are against R-MAG; no claims are made without a direct comparison to magnitude.
- **Parameter sensitivity control**: If a parameter (e.g., peak separation) is varied, the **exact same parameter grid** must be used for R-MAG and all R-AX representations.

## Metrics (Label-Free, Quantitative)
Metrics are identical to those defined in Phase 1 framing and Phase 2 governance.
- **Temporal regularity**: variability of inter-peak intervals (Δt) via CV or IQR/median.
- **Within-record consistency**: divergence of Δt distributions or autocorrelation across equal-length segments.
- **Cross-speed consistency**: compare between-speed variability relative to within-speed variability.

## Decision Criteria
- **Success (go)**: Single-axis representations show consistent, parameter-insensitive improvements over magnitude across all three criteria and across walking speeds.
- **Failure (kill)**: No systematic improvement, improvement only at one speed, or improvement dependent on parameter tuning/segment selection.

## Reporting Requirements
- Report all axes and magnitude side-by-side.
- Explicitly state preprocessing and any sensitivity checks.
- Any deviation from this protocol must be documented and justified as a separate exploratory analysis.
