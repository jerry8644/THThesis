#!/usr/bin/env bash
set -euo pipefail

qualification_script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
qualification_project_root="$(cd "$qualification_script_dir/.." && pwd)"
qualification_device="${1:-mps}"
qualification_trials="${2:-5}"
qualification_output="${3:-results/llama_silu_swiglu_eval_optimized_v1/performance_qualification}"
qualification_family_root="canonical_experiments/llama2_7b_silu_evaluation_family"

cd "$qualification_project_root"
source scripts/activate_project_cache.sh

.venv/bin/python \
  python_pipeline/formal/qualify_llama_swiglu_performance.py \
  --manifest data/evaluation/wikitext2_test_manifest.json \
  --manifest data/evaluation/lambada_validation_1000_manifest.json \
  --model meta-llama/Llama-2-7b-hf \
  --device "$qualification_device" \
  --config "$qualification_family_root/budget512_packed4/config.macos.json" \
  --config "$qualification_family_root/budget8192_packed4/config.macos.json" \
  --config "$qualification_family_root/budget32768_packed4/config.macos.json" \
  --max-samples 1 \
  --trials "$qualification_trials" \
  --output-dir "$qualification_output"

unset qualification_device
unset qualification_family_root
unset qualification_output
unset qualification_project_root
unset qualification_script_dir
unset qualification_trials
