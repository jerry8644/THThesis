# Phase 1: Abstraction Map + Negative Results Atlas + Failure Mode Taxonomy

This file is the single authoritative Phase 1 synthesis. All future Phase 1 sweep results should be referenced here by artifact paths under THThesis/results/.

## Phase 1 Sweep Ledger (Execution Record)

This section records *what was executed* in Phase 1.
It replaces any external sweep index files.
No interpretation is made here.

### Sweep root
- THThesis/results/phase1/phase1/

### Datasets covered
- iphone_walk_slow_60_sec
- iphone_walk_normal_60_sec
- iphone_walk_fast_60_sec
- iphone_walk_static_10_sec

### Representations executed
- R1: phase1_exploration (windowed recurrence distances)
- R2: phase1_event_proxy (local extrema, ordered + shuffle_intervals)
- R3: phase1_frequency (power spectrum, baseline + 0.5–3 Hz band-pass)

### Parameter coverage (factual)
- Window length: 0.1–2.0 s
- Window step: multiple values within 0.05–0.5 s
- Event proxy min separation: 0.05–0.80 s
- Frequency view: 0–5 Hz (with optional 0.5–3 Hz band-pass)

### Artifact expectations (per run)
- R1: distance_distribution.png, recurrence_plot.png, distance_matrix.npy
- R2: interval_distribution.png, interval_time_series.png, event_times.npy
- R3: power_spectrum.png

Missing artifacts indicate incomplete runs,
not negative evidence.

## Abstraction Map
(Place aggregated tables/figures here; reference artifact paths.)

## Negative Results Atlas
(Categorize and link representative artifacts here.)

## Failure Mode Taxonomy
(Define each failure mode, cite 2–5 artifact paths, add recognition rule and stop condition.)

## Representative Artifact Paths (Phase 1)

The following paths provide concrete references to representative Phase 1 outputs.
They are examples; all referenced artifacts reside under the same semantic structure.

### R1: Local shape recurrence (windowed distances)
- Slow walking:
  - Distance distribution:
    THThesis/results/phase1/phase1/recurrence/slow/w*/distance_distribution.png
  - Recurrence heatmap:
    THThesis/results/phase1/phase1/recurrence/slow/w*/recurrence_plot.png
- Normal walking:
  - THThesis/results/phase1/phase1/recurrence/normal/w*/distance_distribution.png
- Fast walking:
  - THThesis/results/phase1/phase1/recurrence/fast/w*/distance_distribution.png
- Static reference:
  - THThesis/results/phase1/phase1/recurrence/static/w*/distance_distribution.png

### R2: Event-proxy temporal structure (local extrema, Δt)
- Ordered condition:
  - Interval distribution:
    THThesis/results/phase1/phase1/event_proxy/slow/sep*_ordered/interval_distribution.png
  - Interval-over-time:
    THThesis/results/phase1/phase1/event_proxy/slow/sep*_ordered/interval_time_series.png
- Null model (shuffle_intervals):
  - Interval-over-time:
    THThesis/results/phase1/phase1/event_proxy/slow/sep*_shuffle/interval_time_series.png

Corresponding examples exist for normal, fast, and static datasets under the same structure.

### R3: Frequency-domain structure (power spectrum)
- Baseline (0–5 Hz):
  - THThesis/results/phase1/phase1/frequency/slow/power_spectrum.png
  - THThesis/results/phase1/phase1/frequency/normal/power_spectrum.png
  - THThesis/results/phase1/phase1/frequency/fast/power_spectrum.png
- Band-pass sensitivity (0.5–3 Hz):
  - THThesis/results/phase1/phase1/frequency_bandpass/slow/power_spectrum.png
  - THThesis/results/phase1/phase1/frequency_bandpass/normal/power_spectrum.png
  - THThesis/results/phase1/phase1/frequency_bandpass/fast/power_spectrum.png

These paths are intended for traceability and reviewer inspection.
All structural claims in Phase 1 must reference artifacts conforming to this layout.
