This folder name follows: results/<dataset>/<phase>/<assumption_tag>/<run_id>__timestamp=<YYYYMMDD-HHMMSS>/

dataset: source dataset folder name (e.g., iphone_walk_slow_60_sec).
phase: pipeline stage (e.g., phase1_exploration / phase1_event_proxy / phase1_frequency).
assumption_tag: short label for the minimal assumption used (e.g., bandpass, magnitude, steady-only).
run_id: short identifier for configuration variant (e.g., sep0p15, w1p0_s0p25).
timestamp: wall-clock start time of the run in YYYYMMDD-HHMMSS.

Required files: config/meta JSON (e.g., phase1_event_proxy_meta.json), command.txt, git_hash.txt.

Example path: results/dataset_cache/iphone_walk_normal_60_sec/phase1_event_proxy/bandpass/sep0p15__timestamp=20250101-123000/
