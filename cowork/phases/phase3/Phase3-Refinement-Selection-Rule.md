# Phase3 Refinement Parameter Selection Rule (Pre-Registered) -- 2026-02-09

## Purpose
Lock down the refinement hyperparameter selection logic to avoid post-hoc tuning against external (public) evaluation.

This rule is used to choose a single `(smooth, min_sep, ...)` refinement configuration from a sweep, **before** looking at the gold-standard HS/TO evaluation results.

## Scope
- Applies to Phase3 refinement parameter sweeps that output per-config internal diagnostics (e.g., IPI monotonicity + template correlation).
- External validation (Clinical Gait HS/TO Hungarian matching) is **evaluation only**, not a selection signal.

## Selection Rule (Decision Complete)
Given a sweep table with per-config fields:
- `ipi_monotonic_ok` (bool)
- `corr_mean` (float)
- `ipi_cv_mean` (float; lower is better)

Choose the final refinement config by:
1. **Feasibility gate**: Keep only configs where `ipi_monotonic_ok == True`.
2. **Primary objective**: Among remaining configs, **maximize** `corr_mean`.
3. **Tie-breaker**: If multiple configs tie on `corr_mean` within numeric tolerance, choose the one with **minimum** `ipi_cv_mean`.
4. **Second tie-breaker** (if still tied): choose the config with the **smallest smoothing strength** (prefer less distortion), then smallest `min_sep`.

If the feasibility gate yields no configs:
- Declare the sweep invalid for selection.
- Open a new sweep version (do not overwrite the old sweep output) with explicitly stated changes.

## Reporting Requirements
- Any sweep report must state:
  - the exact rule above (or link to this file),
  - the chosen config,
  - and the set size after the feasibility gate.
- Any change to this rule must be recorded as a **new version** (e.g., `v2`, `v3`) and must not retroactively rewrite prior conclusions.

## Version Lock
- Date: `2026-02-09`
- Git commit (repo state when locking this rule): `b2a32572fad33c1d4863a00134abe34c49c93cd5`

