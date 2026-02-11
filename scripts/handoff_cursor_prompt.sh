#!/usr/bin/env bash

# Backward-compatible wrapper. Prefer: bash code/scripts/handoff_cursor_prompt.sh
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
bash "$REPO_ROOT/code/scripts/handoff_cursor_prompt.sh"
