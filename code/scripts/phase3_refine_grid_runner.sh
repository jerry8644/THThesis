#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

TAG="$(date +%Y%m%d_%H%M%S)"
OUT="results/phase3/phase3_refine_grid_${TAG}"
mkdir -p "$OUT"
export OUT

echo "[phase3-refine-grid] out=$OUT"

echo "[1/4] export proxy event timestamps"
./.venv/bin/python scripts/phase3_prepare_event_labels.py \
  --output-dir "$OUT/event_labels" \
  --include-random \
  --seed 0 \
  > "$OUT/01_prepare.log" 2>&1

echo "[2/4] train students (logreg)"
mkdir -p "$OUT/student_der" "$OUT/student_emd"
./.venv/bin/python scripts/phase3_learnability_logreg.py \
  --events-dir "$OUT/event_labels" \
  --proxy "derivative_phase_magnitude" \
  --signal "magnitude" \
  --label-tol-sec 0.05 \
  --half-window-sec 0.30 \
  --epochs 200 \
  --seed 0 \
  --output-dir "$OUT/student_der" \
  > "$OUT/02_train_der.log" 2>&1

./.venv/bin/python scripts/phase3_learnability_logreg.py \
  --events-dir "$OUT/event_labels" \
  --proxy "emd_zero_crossing_magnitude" \
  --signal "magnitude" \
  --label-tol-sec 0.05 \
  --half-window-sec 0.30 \
  --epochs 200 \
  --seed 0 \
  --output-dir "$OUT/student_emd" \
  > "$OUT/02_train_emd.log" 2>&1

echo "[3/4] apply students with min_sep grid"
MIN_SEPS=("0.20" "0.30" "0.40")
for ms in "${MIN_SEPS[@]}"; do
  # derivative-student
  out_dir="$OUT/refined_der_minsep${ms}"
  ./.venv/bin/python scripts/phase3_refine_logreg_events.py \
    --model-dir "$OUT/student_der" \
    --signal "magnitude" \
    --half-window-sec 0.30 \
    --min-sep-sec "$ms" \
    --template-window-sec 0.30 \
    --output-dir "$out_dir" \
    > "$OUT/03_apply_der_${ms}.log" 2>&1

  # emd-student
  out_dir="$OUT/refined_emd_minsep${ms}"
  ./.venv/bin/python scripts/phase3_refine_logreg_events.py \
    --model-dir "$OUT/student_emd" \
    --signal "magnitude" \
    --half-window-sec 0.30 \
    --min-sep-sec "$ms" \
    --template-window-sec 0.30 \
    --output-dir "$out_dir" \
    > "$OUT/03_apply_emd_${ms}.log" 2>&1
done

echo "[4/4] evaluate teacher vs student (per grid)"
mkdir -p "$OUT/eval"
for ms in "${MIN_SEPS[@]}"; do
  ./.venv/bin/python scripts/phase3_refine_eval.py \
    --events-dir "$OUT/event_labels" \
    --teacher-proxy "derivative_phase_magnitude" \
    --refined-dir "$OUT/refined_der_minsep${ms}" \
    --signal "magnitude" \
    --window-sec 0.30 \
    --rng-seed 0 \
    --output-dir "$OUT/eval/der_minsep${ms}" \
    > "$OUT/04_eval_der_${ms}.log" 2>&1

  ./.venv/bin/python scripts/phase3_refine_eval.py \
    --events-dir "$OUT/event_labels" \
    --teacher-proxy "emd_zero_crossing_magnitude" \
    --refined-dir "$OUT/refined_emd_minsep${ms}" \
    --signal "magnitude" \
    --window-sec 0.30 \
    --rng-seed 0 \
    --output-dir "$OUT/eval/emd_minsep${ms}" \
    > "$OUT/04_eval_emd_${ms}.log" 2>&1
done

echo "[phase3-refine-grid] done"
echo "$OUT"
