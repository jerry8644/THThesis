#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

TAG="$(date +%Y%m%d_%H%M%S)"
OUT="results/phase3/phase3_ablation_bpzc_${TAG}"
mkdir -p "$OUT"
export OUT

echo "[phase3-ablation] out=$OUT"

echo "[1/3] export proxy event timestamps"
./.venv/bin/python scripts/phase3_prepare_event_labels.py --output-dir "$OUT/event_labels" --include-random --seed 0 > "$OUT/01_prepare.log" 2>&1

echo "[2/3] learnability (fixed config, multi-seed)"
declare -a PROXIES=("emd_zero_crossing_magnitude" "bandpass_zero_crossing_magnitude" "random_events_like_emd" "random_events_like_bpzc")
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
for d in sorted((root/"learnability").glob("*")):
    p = d/"result.json"
    if not p.exists():
        continue
    r = json.loads(p.read_text(encoding="utf-8"))
    rows.append({
        "proxy": r["proxy"],
        "auc": float(r["auc"]),
        "f1": float(r["f1@0.5"]),
        "pos": float(r["test_positive_rate"]),
        "path": str(d),
    })

by_proxy = defaultdict(list)
for r in rows:
    by_proxy[r["proxy"]].append(r)

def mean(xs):
    return sum(xs)/len(xs) if xs else float("nan")

def std(xs):
    if len(xs) < 2:
        return 0.0
    m = mean(xs)
    return sqrt(sum((x-m)**2 for x in xs)/(len(xs)-1))

lines = [
    "# Phase3 Ablation: EMD vs Bandpass Zero-Crossing",
    "",
    f"- out: `{root}`",
    f"- event labels: `{root/'event_labels'}`",
    "",
    "## Summary (mean ± std across seeds)",
    "| proxy | auc_mean | auc_std | f1_mean | pos_rate_mean | n |",
    "| --- | --- | --- | --- | --- | --- |",
]
for proxy in sorted(by_proxy.keys()):
    aucs = [r["auc"] for r in by_proxy[proxy]]
    f1s = [r["f1"] for r in by_proxy[proxy]]
    poss = [r["pos"] for r in by_proxy[proxy]]
    lines.append(f"| {proxy} | {mean(aucs):.3f} | {std(aucs):.3f} | {mean(f1s):.3f} | {mean(poss):.3f} | {len(aucs)} |")

lines += [
    "",
    "## Per-run paths",
    "| proxy | auc | f1 | results |",
    "| --- | --- | --- | --- |",
]
for r in sorted(rows, key=lambda x: (x["proxy"], x["path"])):
    lines.append(f"| {r['proxy']} | {r['auc']:.3f} | {r['f1']:.3f} | `{r['path']}` |")

print("\n".join(lines))
PY

echo "[phase3-ablation] done"
