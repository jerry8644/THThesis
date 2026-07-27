#!/usr/bin/env bash
# Keep model and dataset artifacts inside this repository while leaving
# Hugging Face authentication credentials in the user's secure default store.

if [ -n "${ZSH_VERSION:-}" ]; then
    eval 'project_cache_script_path=${(%):-%x}'
else
    project_cache_script_path="${BASH_SOURCE[0]}"
fi

project_cache_script_dir="$(cd "$(dirname "$project_cache_script_path")" && pwd)"
project_cache_root="$(cd "$project_cache_script_dir/.." && pwd)"

export HF_HUB_CACHE="$project_cache_root/.cache/huggingface/hub"
export HF_DATASETS_CACHE="$project_cache_root/.cache/huggingface/datasets"

unset project_cache_script_dir
unset project_cache_script_path
unset project_cache_root
