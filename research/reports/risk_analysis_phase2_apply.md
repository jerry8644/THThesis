# Risk analysis: Phase 2-A / Phase 2-C apply results

## Summary
No apply-result artifacts for the requested Phase 2-A job (`ad3d28d0a214458984943d7b1035de1e`) or Phase 2-C job (`d441ab1d58994db6ab74d019709c857e`) were found in the repository. The repository search log (below) shows no matches for either job ID or Phase 2-A/2-C labels, so skipped-file lists cannot be derived from existing apply outputs. Re-run is recommended from the apply step with explicit output capture to record skipped files and reasons.

## Evidence
* Repository-wide search for job IDs and labels: `results/risk_analysis_phase2_apply_search.log`.

## Recommendations (minimal rerun scope)
1. Re-run the apply step for Phase 2-A with logging that captures skipped files and reasons; scope can be limited to the apply/merge stage if preprocessing and generation already completed.
2. Re-run the apply step for Phase 2-C with the same skipped-file logging enabled; avoid recomputing upstream data unless the apply stage depends on regenerated artifacts.

