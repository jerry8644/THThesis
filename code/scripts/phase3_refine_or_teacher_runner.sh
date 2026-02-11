#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

TAG="$(date +%Y%m%d_%H%M%S)"
OUT="results/phase3/phase3_refine_or_teacher_${TAG}"
mkdir -p "$OUT"
export OUT

echo "[phase3-refine-or] out=$OUT"

echo "[1/4] export base event labels"
./.venv/bin/python scripts/phase3_prepare_event_labels.py \
  --output-dir "$OUT/event_labels" \
  --include-random \
  --seed 0 \
  > "$OUT/01_prepare.log" 2>&1

echo "[2/4] combine EMD/DER OR label"
./.venv/bin/python scripts/phase3_combine_event_labels.py \
  --events-dir "$OUT/event_labels" \
  --proxy-a "emd_zero_crossing_magnitude" \
  --proxy-b "derivative_phase_magnitude" \
  --out-proxy-union "emd_or_der_magnitude" \
  --out-proxy-intersection "emd_and_der_magnitude" \
  --match-tol-sec 0.05 \
  --merge-tol-sec 0.10 \
  > "$OUT/02_combine.log" 2>&1

echo "[3/4] train student on OR-teacher"
mkdir -p "$OUT/student_or"
./.venv/bin/python scripts/phase3_learnability_logreg.py \
  --events-dir "$OUT/event_labels" \
  --proxy "emd_or_der_magnitude" \
  --signal "magnitude" \
  --label-tol-sec 0.05 \
  --half-window-sec 0.30 \
  --epochs 200 \
  --seed 0 \
  --output-dir "$OUT/student_or" \
  > "$OUT/03_train.log" 2>&1

echo "[4/4] apply + eval (min_sep=0.40)"
./.venv/bin/python scripts/phase3_refine_logreg_events.py \
  --model-dir "$OUT/student_or" \
  --signal "magnitude" \
  --half-window-sec 0.30 \
  --min-sep-sec 0.40 \
  --template-window-sec 0.30 \
  --output-dir "$OUT/refined_or_minsep0.40" \
  > "$OUT/04_apply.log" 2>&1

./.venv/bin/python scripts/phase3_refine_eval.py \
  --events-dir "$OUT/event_labels" \
  --teacher-proxy "emd_or_der_magnitude" \
  --refined-dir "$OUT/refined_or_minsep0.40" \
  --signal "magnitude" \
  --window-sec 0.30 \
  --rng-seed 0 \
  --output-dir "$OUT/eval_or_minsep0.40" \
  > "$OUT/04_eval.log" 2>&1

echo "[phase3-refine-or] done"
echo "$OUT"
