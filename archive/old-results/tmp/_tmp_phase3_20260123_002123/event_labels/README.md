# Phase3 Prep: Event Label Export

- output_dir: `results/tmp/_tmp_phase3_20260123_002123/event_labels`
- proxies: emd_zero_crossing_magnitude (min_sep=0.20, bandpass=0.6–3.0), derivative_phase_magnitude (min_sep=0.30, bandpass=0.6–3.0)
- include_random_like_emd: True (seed=0)

## Files
- `results/tmp/_tmp_phase3_20260123_002123/event_labels/events_summary.csv`
- `results/tmp/_tmp_phase3_20260123_002123/event_labels/events_by_speed.csv`

## Notes
- This script only exports timestamps; Phase3 training/evaluation will read these and build learning targets with a tolerance window.
