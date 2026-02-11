#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="$REPO_ROOT/.venv/bin/python"
if [[ ! -x "$PY" ]]; then
  PY="$REPO_ROOT/venv/bin/python"
fi

TAG="$(date +%Y%m%d_%H%M%S)"
SEG_DIR="$REPO_ROOT/results/phase3/phase3_hsto_sparse_gold_$TAG"
PKT_DIR="$REPO_ROOT/results/phase3/phase3_hsto_label_packets_$TAG"

echo "[1/3] Build segments -> $SEG_DIR/segments.csv"
"$PY" "$REPO_ROOT/scripts/phase3_hsto_build_sparse_gold_segments.py" --out "$SEG_DIR/segments.csv"

echo "[2/3] Build labeling packets -> $PKT_DIR"
"$PY" "$REPO_ROOT/scripts/phase3_hsto_make_labeling_packets.py" \
  --segments "$SEG_DIR/segments.csv" \
  --out-dir "$PKT_DIR"

cat <<EOF
[3/3] Next:
- Fill labels.csv under: $PKT_DIR/packets/<segment_id>/labels.csv
- Then run evaluation:
  $PY $REPO_ROOT/scripts/phase3_hsto_eval_sparse_gold.py --packets-dir $PKT_DIR --tol-sec 0.08 --use-teacher --use-student
EOF
