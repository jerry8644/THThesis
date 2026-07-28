#!/usr/bin/env bash
set -euo pipefail

smoke_script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
smoke_project_root="$(cd "$smoke_script_dir/.." && pwd)"
smoke_device="${1:-mps}"
smoke_output="${2:-results/llama_silu_swiglu_eval_optimized_v1/smoke/wikitext2}"
smoke_family_root="canonical_experiments/llama2_7b_silu_evaluation_family"

cd "$smoke_project_root"
source scripts/activate_project_cache.sh

.venv/bin/python python_pipeline/formal/evaluate_llama_swiglu.py \
  --manifest data/evaluation/wikitext2_test_manifest.json \
  --model meta-llama/Llama-2-7b-hf \
  --device "$smoke_device" \
  --config "$smoke_family_root/budget512_packed4/config.macos.json" \
  --config "$smoke_family_root/budget8192_packed4/config.macos.json" \
  --config "$smoke_family_root/budget32768_packed4/config.macos.json" \
  --output-dir "$smoke_output" \
  --max-samples 1 \
  --workers 8 \
  --activation-path model \
  --progress-every 0

.venv/bin/python - "$smoke_output/summary.json" <<'PY'
import json
from pathlib import Path
import sys

summary = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
seconds = float(summary["execution"]["wall_time_seconds"])
print(f"[Smoke] wall_time_seconds={seconds:.3f}; target_seconds=60")
if seconds > 60.0:
    raise SystemExit("Real-Model Smoke Check exceeded 60 seconds")
PY

unset smoke_device
unset smoke_family_root
unset smoke_output
unset smoke_project_root
unset smoke_script_dir
