#!/usr/bin/env bash

# Print a dynamic handoff prompt for Codex.
# Usage:
#   bash code/scripts/handoff_codex_prompt.sh
# Then copy-paste the output into Codex.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
python3 "$REPO_ROOT/code/scripts/generate_handoff_prompt.py" --target codex
