#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

TAG="$(date +%Y%m%d_%H%M%S)"
OUT="results/phase3/phase3_overnight_${TAG}"
mkdir -p "$OUT"
export OUT

echo "[phase3-overnight] out=$OUT"

echo "[1/3] export proxy event timestamps"
./.venv/bin/python scripts/phase3_prepare_event_labels.py --output-dir "$OUT/event_labels" --include-random --seed 0 > "$OUT/01_prepare.log" 2>&1

echo "[2/3] learnability sweep (logreg)"
declare -a PROXIES=("emd_zero_crossing_magnitude" "derivative_phase_magnitude" "random_events_like_emd")
declare -a TOLS=("0.03" "0.05" "0.07")
declare -a WINS=("0.20" "0.30" "0.40")
declare -a SEEDS=("0" "1" "2" "3" "4")

mkdir -p "$OUT/learnability"
for proxy in "${PROXIES[@]}"; do
  for tol in "${TOLS[@]}"; do
    for win in "${WINS[@]}"; do
      for seed in "${SEEDS[@]}"; do
        run_dir="$OUT/learnability/${proxy}__tol${tol}__win${win}__seed${seed}"
        mkdir -p "$run_dir"
        ./.venv/bin/python scripts/phase3_learnability_logreg.py \
          --events-dir "$OUT/event_labels" \
          --proxy "$proxy" \
          --signal magnitude \
          --label-tol-sec "$tol" \
          --half-window-sec "$win" \
          --epochs 200 \
          --seed "$seed" \
          --output-dir "$run_dir" \
          > "$run_dir/run.log" 2>&1 || true
      done
    done
  done
done

echo "[3/3] aggregate sweep table"
./.venv/bin/python - <<'PY' > "$OUT/summary.md"
import json
import os
from pathlib import Path

root = Path(os.environ["OUT"])
rows = []
for d in sorted((root/"learnability").glob("*")):
    p = d/"result.json"
    if not p.exists():
        continue
    r = json.loads(p.read_text(encoding="utf-8"))
    rows.append({
        "proxy": r["proxy"],
        "tol": r["label_tol_sec"],
        "win": r["half_window_sec"],
        "auc": r["auc"],
        "f1": r["f1@0.5"],
        "pos": r["test_positive_rate"],
        "path": str(d),
    })

rows = sorted(rows, key=lambda x: (x["proxy"], x["tol"], x["win"]))
lines = [
    "# Phase3 Overnight Summary",
    "",
    f"- out: `{root}`",
    f"- event labels: `{root/'event_labels'}`",
    "",
    "## Learnability sweep (AUC/F1)",
    "| proxy | tol_sec | win_half_sec | auc | f1@0.5 | test_pos_rate | results |",
    "| --- | --- | --- | --- | --- | --- | --- |",
]
for r in rows:
    lines.append(
        f"| {r['proxy']} | {r['tol']:.2f} | {r['win']:.2f} | {r['auc']:.3f} | {r['f1']:.3f} | {r['pos']:.3f} | `{r['path']}` |"
    )

print("\n".join(lines))
PY

echo "[phase3-overnight] done"
