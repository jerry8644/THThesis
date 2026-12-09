#!/usr/bin/env bash
set -euo pipefail

src="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
project_root="$(cd "$src/../.." && pwd)"
python="$project_root/.venv/bin/python"
scheme="$src/scheme"
config_dir="$scheme/config"
experiment_dir="$src/experiments"

if [[ ! -x "$python" ]]; then
  printf '找不到專案的 Python 環境 %s\n' "$python" >&2
  exit 1
fi

if [[ $# -gt 0 && "$1" != -* ]]; then
  set -- --config "$@"
else
  has_config_or_help=false
  for argument in "$@"; do
    if [[ "$argument" == --config || "$argument" == --config=* || "$argument" == -h || "$argument" == --help ]]; then
      has_config_or_help=true
      break
    fi
  done
  if [[ "$has_config_or_help" == false ]]; then
    printf '請指定 %s 底下的至少一份設定檔。\n用法：%s CONFIG.jsonc [CONFIG.jsonc ...] [選項]\n' "$config_dir" "$0" >&2
    printf '可用的 JSONC 檔案\n' >&2
    (cd "$config_dir" && find . -type f -name '*.jsonc' | sort) >&2
    exit 2
  fi
fi

export PYTHONPATH="$scheme${PYTHONPATH:+:$PYTHONPATH}"
exec "$python" -B "$experiment_dir/experiment_entry.py" "$@" --config-root "$config_dir" --text-summary
