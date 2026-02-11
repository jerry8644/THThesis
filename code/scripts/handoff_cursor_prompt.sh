#!/usr/bin/env bash

# Print a dynamic handoff prompt for returning to Cursor from external AI.
# Usage:
#   bash code/scripts/handoff_cursor_prompt.sh
# Then paste the output into Cursor chat.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
python3 "$REPO_ROOT/code/scripts/generate_handoff_prompt.py" --target cursor
