#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

TAG="$(date +%Y%m%d_%H%M%S)"
OUT="results/phase3/phase3_mvp_combo_${TAG}"
mkdir -p "$OUT"
export OUT

echo "[phase3-mvp-combo] out=$OUT"

echo "[1/3] export proxy event timestamps"
./.venv/bin/python scripts/phase3_prepare_event_labels.py --output-dir "$OUT/event_labels" --include-random --seed 0 > "$OUT/01_prepare.log" 2>&1

echo "[1.5/3] combine labels (OR/AND)"
./.venv/bin/python scripts/phase3_combine_event_labels.py \
  --events-dir "$OUT/event_labels" \
  --proxy-a "emd_zero_crossing_magnitude" \
  --proxy-b "derivative_phase_magnitude" \
  --out-proxy-union "emd_or_der_magnitude" \
  --out-proxy-intersection "emd_and_der_magnitude" \
  --match-tol-sec 0.05 \
  --merge-tol-sec 0.10 \
  > "$OUT/01b_combine.log" 2>&1

echo "[2/3] learnability (5 seeds)"
declare -a PROXIES=("emd_zero_crossing_magnitude" "derivative_phase_magnitude" "emd_or_der_magnitude" "emd_and_der_magnitude" "random_events_like_emd")
declare -a SEEDS=("0" "1" "2" "3" "4")
TOL="${TOL:-0.05}"
WIN="${WIN:-0.30}"

mkdir -p "$OUT/learnability"
for proxy in "${PROXIES[@]}"; do
  for seed in "${SEEDS[@]}"; do
    run_dir="$OUT/learnability/${proxy}__tol${TOL}__win${WIN}__seed${seed}"
    mkdir -p "$run_dir"
    ./.venv/bin/python scripts/phase3_learnability_logreg.py \
      --events-dir "$OUT/event_labels" \
      --proxy "$proxy" \
      --signal magnitude \
      --label-tol-sec "$TOL" \
      --half-window-sec "$WIN" \
      --epochs 200 \
      --seed "$seed" \
      --output-dir "$run_dir" \
      > "$run_dir/run.log" 2>&1 || true
  done
done

echo "[3/3] aggregate report"
./.venv/bin/python - <<'PY' > "$OUT/summary.md"
import json
import os
from collections import defaultdict
from math import sqrt
from pathlib import Path

root = Path(os.environ["OUT"])
rows = []
for d in sorted((root / "learnability").glob("*")):
    p = d / "result.json"
    if not p.exists():
        continue
    r = json.loads(p.read_text(encoding="utf-8"))
    rows.append(
        {
            "proxy": r["proxy"],
            "auc": float(r["auc"]),
            "aucm": float(r.get("auc_macro_dataset", float("nan"))),
            "f1": float(r["f1@0.5"]),
            "f1m": float(r.get("f1_macro_dataset", float("nan"))),
            "pos": float(r["test_positive_rate"]),
            "path": str(d),
        }
    )

by_proxy = defaultdict(list)
for r in rows:
    by_proxy[r["proxy"]].append(r)

def mean(xs):
    return sum(xs) / len(xs) if xs else float("nan")

def std(xs):
    if len(xs) < 2:
        return 0.0
    m = mean(xs)
    return sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))

lines = [
    "# Phase3 MVP Combo Learnability (magnitude)",
    "",
    f"- out: `{root}`",
    f"- event labels: `{root/'event_labels'}`",
    "- config: tol_sec=0.05, win_half_sec=0.30, seeds=0..4, signal=magnitude",
    "- combo: OR=dedup merge_tol_sec=0.10; AND=match_tol_sec=0.05",
    "",
    "## Summary (mean ± std across seeds)",
    "| proxy | auc_pooled_mean | auc_pooled_std | auc_macro_mean | f1_pooled_mean | f1_macro_mean | pos_rate_mean | n |",
    "| --- | --- | --- | --- | --- | --- | --- | --- |",
]
for proxy in sorted(by_proxy.keys()):
    aucs = [r["auc"] for r in by_proxy[proxy]]
    aucm = [r["aucm"] for r in by_proxy[proxy]]
    f1s = [r["f1"] for r in by_proxy[proxy]]
    f1m = [r["f1m"] for r in by_proxy[proxy]]
    poss = [r["pos"] for r in by_proxy[proxy]]
    lines.append(
        f"| {proxy} | {mean(aucs):.3f} | {std(aucs):.3f} | {mean(aucm):.3f} | {mean(f1s):.3f} | {mean(f1m):.3f} | {mean(poss):.3f} | {len(aucs)} |"
    )

print("\n".join(lines))
PY

echo "[phase3-mvp-combo] done"
