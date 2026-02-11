#!/usr/bin/env bash

# Print a dynamic handoff prompt for Claude.
# Usage:
#   bash code/scripts/handoff_claude_prompt.sh
# Then copy-paste the output into Claude.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
python3 "$REPO_ROOT/code/scripts/generate_handoff_prompt.py" --target claude
