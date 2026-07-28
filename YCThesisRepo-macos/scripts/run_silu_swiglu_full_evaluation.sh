#!/usr/bin/env bash
set -euo pipefail

evaluation_script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
evaluation_project_root="$(cd "$evaluation_script_dir/.." && pwd)"
evaluation_device="${1:-mps}"

cd "$evaluation_project_root"
source scripts/activate_project_cache.sh

evaluation_result_root="results/llama_silu_swiglu_eval"
evaluation_family_root="canonical_experiments/llama2_7b_silu_evaluation_family"
evaluation_source_experiment="canonical_experiments/llama2_7b_wikitext2_silu_budget32768_packed4"

.venv/bin/python python_pipeline/formal/scan_llama_silu_evaluation_domain.py \
  --manifest data/evaluation/wikitext2_test_manifest.json \
  --manifest data/evaluation/lambada_validation_1000_manifest.json \
  --model meta-llama/Llama-2-7b-hf \
  --device "$evaluation_device" \
  --existing-domain -128 128 \
  --output "$evaluation_result_root/domain_scan.json"

.venv/bin/python python_pipeline/formal/prepare_silu_evaluation_family.py \
  --domain-scan "$evaluation_result_root/domain_scan.json" \
  --proof-input "$evaluation_source_experiment/input.npy" \
  --proof-input-metadata "$evaluation_source_experiment/input.metadata.json" \
  --output-root "$evaluation_family_root"

.venv/bin/python python_pipeline/formal/run_silu_proof_matrix.py \
  --family "$evaluation_family_root/evaluation_family.json" \
  --output "$evaluation_result_root/proof_matrix.json"

.venv/bin/python python_pipeline/formal/evaluate_llama_swiglu.py \
  --manifest data/evaluation/wikitext2_test_manifest.json \
  --model meta-llama/Llama-2-7b-hf \
  --device "$evaluation_device" \
  --config "$evaluation_family_root/budget512_packed4/config.macos.json" \
  --config "$evaluation_family_root/budget8192_packed4/config.macos.json" \
  --config "$evaluation_family_root/budget32768_packed4/config.macos.json" \
  --output-dir "$evaluation_result_root/wikitext2"

.venv/bin/python python_pipeline/formal/evaluate_llama_swiglu.py \
  --manifest data/evaluation/lambada_validation_1000_manifest.json \
  --model meta-llama/Llama-2-7b-hf \
  --device "$evaluation_device" \
  --config "$evaluation_family_root/budget512_packed4/config.macos.json" \
  --config "$evaluation_family_root/budget8192_packed4/config.macos.json" \
  --config "$evaluation_family_root/budget32768_packed4/config.macos.json" \
  --output-dir "$evaluation_result_root/lambada1000"

.venv/bin/python \
  python_pipeline/formal/assemble_silu_swiglu_result_bundle.py \
  --output-root "$evaluation_result_root" \
  --wikitext-dir "$evaluation_result_root/wikitext2" \
  --lambada-dir "$evaluation_result_root/lambada1000" \
  --domain-scan "$evaluation_result_root/domain_scan.json" \
  --family "$evaluation_family_root/evaluation_family.json" \
  --proof-matrix "$evaluation_result_root/proof_matrix.json"

unset evaluation_device
unset evaluation_family_root
unset evaluation_project_root
unset evaluation_result_root
unset evaluation_script_dir
unset evaluation_source_experiment
