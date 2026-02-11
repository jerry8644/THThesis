#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

TAG="$(date +%Y%m%d_%H%M%S)"
OUT="results/phase3/phase3_refine_logreg_${TAG}"
mkdir -p "$OUT"
export OUT

echo "[phase3-refine] out=$OUT"

echo "[1/3] export proxy event timestamps"
./.venv/bin/python scripts/phase3_prepare_event_labels.py \
  --output-dir "$OUT/event_labels" \
  --include-random \
  --seed 0 \
  > "$OUT/01_prepare.log" 2>&1

echo "[2/3] train student (logreg) on derivative_phase teacher"
STUDENT="$OUT/student_derivative_phase"
mkdir -p "$STUDENT"
./.venv/bin/python scripts/phase3_learnability_logreg.py \
  --events-dir "$OUT/event_labels" \
  --proxy "derivative_phase_magnitude" \
  --signal "magnitude" \
  --label-tol-sec 0.05 \
  --half-window-sec 0.30 \
  --epochs 200 \
  --seed 0 \
  --output-dir "$STUDENT" \
  > "$OUT/02_train.log" 2>&1

echo "[3/3] apply student to produce refined events"
./.venv/bin/python scripts/phase3_refine_logreg_events.py \
  --model-dir "$STUDENT" \
  --signal "magnitude" \
  --half-window-sec 0.30 \
  --min-sep-sec 0.30 \
  --template-window-sec 0.30 \
  --output-dir "$OUT/refined" \
  > "$OUT/03_apply.log" 2>&1

echo "[phase3-refine] done"
echo "$OUT"
