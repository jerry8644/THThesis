# Phase3 Gold Evaluation (Hungarian matching) -- 2026-02-09

## Setup

- script: `scripts/phase3_gold_standard_eval.py`
- refined run: `results/phase3/phase3_refined_public`
- ground-truth directory: `data/public_datasets/clinical_gait/converted`
- max match tolerance: `0.15 sec`
- trials: `211`

## Aggregate metrics

HS:
- precision `0.5771`, recall `0.7089`, F1 `0.6343`, MAE `0.0764 sec`

TO:
- precision `0.6070`, recall `0.7700`, F1 `0.7367`, MAE `0.0605 sec`

Best-fit (HS or TO):
- precision `0.6460`, recall `0.3956`, F1 `0.4895`, MAE `0.0494 sec`

## Takeaway

Event timing alignment is reasonably tight (about 50-80 ms MAE), but class-specific matching (HS vs TO) is asymmetric, consistent with a proxy that is timing-accurate but not explicitly event-type-labeled.
